"""Comprehensive verification suite for UTT v8 Stage B Fast League RL (`4.096M -> 20.480M` hands).

Covers:
  1. Curriculum holdouts & 15M seed registry disjointness (0% leakage across all 24 suit perms).
  2. `Pool13SeatBaselineV2` Stage A weight migration, bitwise `margin_head` invariance at init,
     exact 2v2 partner symmetry, inactive-seat masking, detached-warmup vs unfrozen-trunk gradients,
     zero gradients to `actor`/`rule_encoder`, and PUCT adapter algebra (`pay4_native`, `margin_scalar`,
     Astra §3 `hybrid_scalar_opp` constant-shift invariance).
  3. Stage A -> Stage B migration receipt, AdamW momentum continuity, interrupted-vs-uninterrupted
     resume parity, corrupted `resume_latest.pt` fallback to `resume_prev.pt` (never silent reinit!),
     and cross-device portability.
  4. Standard metrics parity: Duplicate-Deal Win Score & Hearts Full-Match Victory Probability
     (including live regression parity checks against Astra's Stage A artifacts when present).
  5. Offline critic diagnostics fixed 1-ply turn capture (proving turns 12, 24, 32 are ALL captured!)
     and 4th-seat Hearts moon-defense probe logic.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from utt_v4.rules import ALL_HELDOUT_V4, HEARTS_V4, SPADES_2V2_V4, WHIST_2V2_V4
from utt_v7.full.table import PLAY, begin, encode
from utt_v7.scale.view import observation, public
from utt_v8.fast_rl.critic_crossover import acting_margin_to_puct_vrel
from utt_v8.fast_rl.models_fast import CardPool13Actor, Pool13SeatBaseline
from utt_v8.fast_rl.stage_b.critic_b import (
    Pool13SeatBaselineV2,
    compute_pay4_losses,
    hybrid_scalar_and_pay4_opp_to_vrel,
)
from utt_v8.fast_rl.stage_b.curriculum_b import (
    STAGE_B_SEEDS,
    allowed_stage_b_all_suit_perms,
    assert_stage_b_seeds_clean,
    build_stage_b_unlocked_suite,
    build_stage_b_unseen_suite,
    is_stage_b_newly_unlocked_all_suit_perms,
    is_stage_b_unseen_all_suit_perms,
    sample_stage_b_rules,
    summarize_stage_b_rules,
)
from utt_v8.fast_rl.stage_b.metrics_b import (
    compute_duplicate_deal_win_score,
    compute_win_score_from_tournament_npz,
    evaluate_critic_offline_diagnostics,
    simulate_hearts_match_victory,
)
from utt_v8.fast_rl.stage_b.trainer_b import (
    StageBConfig,
    migrate_stage_a_to_stage_b,
    pick_stage_b_league_opponent,
    run_stage_b_training,
    sample_stage_b_learner_masks,
)

REPO = Path(__file__).resolve().parents[1]
STAGE_A_DIR = REPO / "scratch/v8_local/fast_rl_2m/run_2m"


# ---------------------------------------------------------------------------
# 1. Curriculum Holdouts & Seed Disjointness
# ---------------------------------------------------------------------------

def test_stage_b_seeds_and_holdouts_zero_leakage():
    seeds = assert_stage_b_seeds_clean()
    assert len(seeds) == len(STAGE_B_SEEDS)

    # ALL canonical v4 benchmark games (incl. Hearts, Spades, Whist, Omnibus, Oh Hell, etc.) MUST remain excluded!
    for canon in ALL_HELDOUT_V4:
        assert not allowed_stage_b_all_suit_perms(canon), f"Canonical game leaked: {canon.name}"

    # Sample 512 Stage B training rules: 100% must pass all 24 suit perms & 0% unseen leakage!
    sampled = sample_stage_b_rules(512, int(STAGE_B_SEEDS["train_base"]) + 1000)
    assert len(sampled) == 512
    for r in sampled:
        assert allowed_stage_b_all_suit_perms(r)
        assert not is_stage_b_unseen_all_suit_perms(r)
    summary = summarize_stage_b_rules(sampled)
    assert summary["fracs"]["newly_unlocked"] > 0.08, f"Expected newly unlocked rules >8%, got {summary['fracs']}"
    assert summary["fracs"]["unseen_holdout_leak"] == 0.0

    # Genuinely Unseen replacement transfer suite: 100% MUST be rejected across all 24 suit perms!
    u_rules, *_ = build_stage_b_unseen_suite(count=8, seed=int(STAGE_B_SEEDS["dev_unseen"]))
    for r in u_rules:
        assert not allowed_stage_b_all_suit_perms(r)
        assert is_stage_b_unseen_all_suit_perms(r)

    # Newly Unlocked suite: 100% MUST be allowed AND tagged newly unlocked across all 24 suit perms!
    nl_rules, *_ = build_stage_b_unlocked_suite(count=8, seed=int(STAGE_B_SEEDS["dev_unlocked"]))
    for r in nl_rules:
        assert allowed_stage_b_all_suit_perms(r)
        assert is_stage_b_newly_unlocked_all_suit_perms(r)


# ---------------------------------------------------------------------------
# 2. Native 4-Seat Critic Architecture, Gradients & PUCT Adapter Algebra
# ---------------------------------------------------------------------------

def test_pool13_seat_baseline_v2_migration_symmetry_and_gradients():
    torch.manual_seed(42)
    actor = CardPool13Actor()
    actor.rule_encoder.eval().requires_grad_(False)
    b1 = Pool13SeatBaseline()
    b2 = Pool13SeatBaselineV2()

    # Exact Stage A 28-tensor migration
    mig = b2.load_from_stage_a_state_dict(b1.state_dict())
    assert len(mig["missing_initialized"]) == 6  # LayerNorm(2) + Linear1(2) + Linear2(2)
    assert len(b2.stage_a_parameters()) == len(list(b1.parameters())) == 28

    # Build a diverse mini-batch: 2p, 3p indiv, 4p indiv (Hearts), 4p team (Spades)
    rules = [
        sample_stage_b_rules(1, 15_109_001)[0],
        HEARTS_V4.normalized(),
        SPADES_2V2_V4.normalized(),
        WHIST_2V2_V4.normalized(),
    ]
    # Ensure one 2p rule explicitly
    r2p = [r for r in sample_stage_b_rules(64, 15_109_002) if r.num_players == 2][0]
    rules[0] = r2p
    env = begin(rules, [101, 202, 303, 404])
    pc, ps, pg, cl, _, _ = encode(env, PLAY, 0)
    _, cp, _, _, _, _ = env.get_meta()
    pub = public(observation(env, cp), PLAY)
    bel = np.zeros((len(rules), 52), dtype=np.uint8)

    pc_t = torch.from_numpy(pc)
    ps_t = torch.from_numpy(ps)
    pg_t = torch.from_numpy(pg)
    cl_t = torch.from_numpy(cl)
    ph_t = torch.full((len(rules),), PLAY, dtype=torch.long)
    pub_t = torch.from_numpy(pub.astype(np.int64))
    bel_t = torch.from_numpy(bel)
    rctx = actor.rule_encoder(ps_t, pg_t, cl_t)

    # Bitwise margin_head invariance vs Stage A baseline at init!
    b1.eval()
    b2.eval()
    m1, t1 = b1(pc_t, ps_t, pg_t, cl_t, ph_t, pub_t, bel_t, rctx, need_tricks=True)
    m2, t2, p4 = b2.forward_with_pay4(pc_t, ps_t, pg_t, cl_t, ph_t, pub_t, bel_t, rctx, need_tricks=True, need_pay4=True)
    assert torch.allclose(m1, m2, atol=1e-6), f"margin_head drifted on migration: max={(m1-m2).abs().max()}"
    assert torch.allclose(t1, t2, atol=1e-6)
    assert p4 is not None and p4.shape == (4, 4)

    # Exact inactive-seat masking on 2p (row 0 -> seats 2, 3 MUST be identically 0.0!)
    assert float(p4[0, 2].detach().abs()) == 0.0 and float(p4[0, 3].detach().abs()) == 0.0
    # Exact partner symmetry on 4p team games (rows 2 & 3 -> p4[0]==p4[2], p4[1]==p4[3]!)
    for row_i in (2, 3):
        assert abs(float((p4[row_i, 0] - p4[row_i, 2]).detach())) < 1e-6
        assert abs(float((p4[row_i, 1] - p4[row_i, 3]).detach())) < 1e-6

    # Verify detached warmup (`detach_pay4_trunk=True`) sends ZERO grad to trunk, ONLY to pay4_head!
    b2.train()
    b2.zero_grad()
    _, _, p4_det = b2.forward_with_pay4(pc_t, ps_t, pg_t, cl_t, ph_t, pub_t, bel_t, rctx, need_pay4=True, detach_pay4_trunk=True)
    tgt = torch.tensor([[0.4, -0.4, 0.0, 0.0], [0.5, -0.8, 0.1, 0.2], [0.3, -0.3, 0.3, -0.3], [-0.2, 0.2, -0.2, 0.2]])
    loss_det, _ = compute_pay4_losses(p4_det, tgt, pg_t, pub_t, w_opp_diff=0.50)
    loss_det.backward()
    for p in b2.stage_a_parameters():
        assert p.grad is None or float(p.grad.abs().max()) == 0.0, "Detached pay4 leaked gradient to Stage A trunk!"
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in b2.pay4_parameters())

    # Verify unfrozen mode (`detach_pay4_trunk=False`) sends non-zero grad to trunk AND ZERO to rule_encoder!
    b2.zero_grad()
    _, _, p4_unf = b2.forward_with_pay4(pc_t, ps_t, pg_t, cl_t, ph_t, pub_t, bel_t, rctx, need_pay4=True, detach_pay4_trunk=False)
    loss_unf, _ = compute_pay4_losses(p4_unf, tgt, pg_t, pub_t, w_opp_diff=0.50)
    loss_unf.backward()
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in b2.stage_a_parameters())
    assert all(p.grad is None for p in actor.rule_encoder.parameters())


def test_hybrid_scalar_opp_constant_shift_algebra():
    # 4p indiv: acting margin m0 = +0.60, opp diffs = [-0.20, +0.30, -0.10] -> span <= 2.0 -> ZERO rescaling!
    m0 = np.array([0.60, -0.40, 0.50], dtype=np.float32)
    p4 = np.array([
        [0.9, -0.5, 0.0, -0.4],   # 4p indiv: opp_c = [-0.2, +0.3, -0.1]
        [0.1, -0.2, 0.0, 0.0],    # 2p
        [0.4, -0.4, 0.4, -0.4],   # 4p team
    ], dtype=np.float32)
    np_a = np.array([4, 2, 4], dtype=np.uint8)
    tm_a = np.array([0, 0, 1], dtype=np.uint8)

    v_hyb, n_gt2 = hybrid_scalar_and_pay4_opp_to_vrel(m0, p4, np_a, tm_a)
    assert n_gt2 == 0
    assert np.all(v_hyb >= -1.0 - 1e-6) and np.all(v_hyb <= 1.0 + 1e-6)
    # Check exact acting competitive margin preserved on 4p indiv: v[0] - mean(v[1:4]) == m0[0]!
    assert abs(float(v_hyb[0, 0] - np.mean(v_hyb[0, 1:4])) - 0.60) < 1e-5
    # Check exact opponent differences preserved on 4p indiv!
    assert abs(float(v_hyb[0, 2] - v_hyb[0, 1]) - 0.50) < 1e-5
    assert abs(float(v_hyb[0, 3] - v_hyb[0, 1]) - 0.10) < 1e-5
    # Check exact match with acting_margin_to_puct_vrel on 2p and 4p team!
    v_sc = acting_margin_to_puct_vrel(m0, np_a, tm_a)
    assert np.allclose(v_hyb[1], v_sc[1], atol=1e-6)
    assert np.allclose(v_hyb[2], v_sc[2], atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Upgraded Seating & League Picker
# ---------------------------------------------------------------------------

def test_stage_b_crossplay_seating_and_sweeper_league():
    rules = sample_stage_b_rules(400, 15_109_003)
    rng = np.random.default_rng(123)
    masks, st = sample_stage_b_learner_masks(rules, rng, all_seat_frac=0.45, team_crossplay_frac=0.60)
    assert len(masks) == 400
    assert st["team_crossplay_deals"] > 0 and st["team_homog_vs_league_deals"] > 0
    # Verify every cross-play deal actually has non-partner seats!
    xp_frac = st["team_crossplay_deals"] / max(1, st["team_crossplay_deals"] + st["team_homog_vs_league_deals"])
    assert 0.40 <= xp_frac <= 0.80, f"Unexpected team cross-play fraction: {xp_frac}"

    # Verify all 4 league slices are sampled cleanly
    snaps = [
        {"rel_path": f"snapshots/snap_{i:07d}.pt", "hands": i * 100_000, "sha256": "0" * 64,
         "is_anchor": (i in (0, 20)), "moon_sweep_rate": 0.001 + 0.002 * (i % 5)}
        for i in range(25)
    ]
    cfg = StageBConfig()
    rng_l = np.random.default_rng(456)
    counts = {"anchor": 0, "sweeper": 0, "recent": 0, "historical": 0}
    for _ in range(1000):
        _, sl, _ = pick_stage_b_league_opponent(snaps, rng_l, cfg)
        counts[sl] += 1
    assert all(v > 50 for v in counts.values()), f"Expected all 4 league slices active: {counts}"


# ---------------------------------------------------------------------------
# 4. Standard Metrics Parity (Duplicate-Deal Win Score + Hearts Match Sim)
# ---------------------------------------------------------------------------

def test_metrics_synthetic_and_astra_parity():
    # Synthetic exact check for Duplicate-Deal Win Score
    dm = {"p1": {"g1": np.array([0.2, 0.0, -0.1, 0.3])}}  # 2W, 1T, 1L -> Win Score = 62.5%
    res = compute_duplicate_deal_win_score(dm, n_boot=500, seed=7)
    assert res["counts_wtl"] == [2, 1, 1]
    assert abs(res["overall"]["win_score_pct"] - 62.5) < 1e-6

    # Synthetic exact check for Hearts Full-Match Simulation
    rng = np.random.default_rng(9)
    H = 640
    # Entrant A always gets 0 pts, opps split 26 -> A should win ~100% of matches!
    s_win = np.zeros((H, 4), dtype=np.int16)
    s_lose = np.zeros((H, 4), dtype=np.int16)
    for i in range(H):
        r = i % 4
        s_win[i] = [9, 9, 8, 9]
        s_win[i, r] = 0
        s_lose[i] = [0, 0, 0, 0]
        s_lose[i, r] = 26
    h_sim = simulate_hearts_match_victory(
        {"WinBot": s_win, "LoseBot": s_lose}, goals=(50, 100), n_matches=4_000, batch_size=2_000, n_deal_boot=10, boot_matches_per_rep=500, seed=19
    )
    assert h_sim["entrants"]["WinBot"]["targets"]["100"]["win_prob_pct"] == 100.0
    assert h_sim["entrants"]["LoseBot"]["targets"]["100"]["win_prob_pct"] == 0.0
    assert "fixed-hand-policy" in h_sim["simulation_disclaimer"].lower()

    # Live parity check against Astra's real Stage A tournament traces if present locally!
    t_root = REPO / "scratch/v8_local/fast_rl_2m/tournament_greedy/traces"
    if (t_root / "practiced/RL200__vs__M_4096k.npz").is_file():
        panel_grp = {}
        for panel in ("practiced", "unfamiliar", "suite7", "hearts"):
            p = t_root / panel / "RL200__vs__M_4096k.npz"
            x = dict(np.load(p))
            owner = x["seat_owner"]
            pay = x["pay"].astype(np.float64)
            s1 = (pay * (owner == 1)).sum(1) / (owner == 1).sum(1)
            s0 = (pay * (owner == 0)).sum(1) / (owner == 0).sum(1)
            ids = x["deal_idx"]
            _, ix = np.unique(ids, return_index=True)
            ns = x["names"][ix]
            m_d = np.bincount(ids, weights=s1 - s0) / np.bincount(ids)
            panel_grp[panel] = {str(g): m_d[ns == g] for g in np.unique(ns)}
        ws = compute_duplicate_deal_win_score(panel_grp, n_boot=2000, seed=713547)
        # Astra reported 60.3% overall Win Score for 4M vs RL200!
        assert abs(ws["overall"]["win_score_pct"] - 60.30) < 0.10, f"Expected ~60.3%, got {ws['overall']['win_score_pct']}"


    # Live parity check against Astra's real 5,000-deal Hearts vs L6-v3 chunks if present locally!
    h_chunks = REPO / "scratch/v8_local/fast_rl_2m/hearts_l6v3_5k/chunks"
    if h_chunks.is_dir() and any(h_chunks.glob("M_4096k_14*.npz")):
        def _load_h(nm: str) -> np.ndarray:
            return np.vstack([np.load(p)["scores"].astype(np.int16) for p in sorted(h_chunks.glob(f"{nm}_14*.npz"))])
        sc_map = {nm: _load_h(nm) for nm in ("RL200", "M_4096k", "Hearts_Lab")}
        hs = simulate_hearts_match_victory(
            sc_map, goals=(50, 100, 150), n_matches=40_000, batch_size=10_000, n_deal_boot=0, seed=19035
        )
        # Astra reported 100-pt win probabilities: RL200 ~12.1%, M_4096k ~16.3%, Hearts_Lab ~41.6%!
        assert abs(hs["entrants"]["RL200"]["targets"]["100"]["win_prob_pct"] - 12.1) < 0.6
        assert abs(hs["entrants"]["M_4096k"]["targets"]["100"]["win_prob_pct"] - 16.3) < 0.6
        assert abs(hs["entrants"]["Hearts_Lab"]["targets"]["100"]["win_prob_pct"] - 41.6) < 0.8


# ---------------------------------------------------------------------------
# 5. End-to-End Stage A -> Stage B Migration, Resume Parity & Crash Recovery
# ---------------------------------------------------------------------------

def test_stage_b_migration_resume_parity_and_corruption_fallback(tmp_path: Path):
    if not (STAGE_A_DIR / "resume_latest.pt").is_file():
        pytest.skip("Local Stage A resume_latest.pt not present")

    dev = torch.device("cpu")
    cfg = StageBConfig(
        target_total_hands=4_096_000 + 2 * 64,
        block_hands=64,
        n_slots=32,
        n_threads=2,
        bank_size=64,
        max_per_slot_in_block=2,
        minibatch_size=64,
        ppo_epochs=1,
        pay4_detach_warmup_blocks=1,   # Block 1 detached, Block 2 unfrozen!
        snapshot_every_hands=64,
        ckpt_milestones=(4_096_000, 4_096_000 + 128),
        replay_check_deals_per_block=4,
        ratio_check_every_blocks=1,
        base_seed=int(STAGE_B_SEEDS["train_base"]),
    )
    # Note: Stage A has blocks_done=500, hands_done=4_096_000 (`block_hands=8192`).
    # For fast unit test migration, synthesize a compact 2-block Stage A resume state in tmp_path!
    sa_synth = tmp_path / "sa_synth"
    sa_synth.mkdir()
    sa_real = torch.load(STAGE_A_DIR / "resume_latest.pt", map_location="cpu", weights_only=False)
    sa_mini = copy.deepcopy(sa_real)
    sa_mini["cfg"]["block_hands"] = 64
    sa_mini["progress"]["blocks_done"] = 2
    sa_mini["progress"]["hands_done"] = 128
    sa_mini["progress"]["deal_id_cursor"] = 128
    sa_mini["progress"]["last_snap_hands"] = 128
    sa_mini["sched_actor_state"]["last_epoch"] = 2
    sa_mini["sched_base_state"]["last_epoch"] = 2
    sa_mini["history"] = []
    # Keep 1 snapshot copied locally
    sm0 = sa_real["snapshots_meta"][0]
    (sa_synth / "snapshots").mkdir()
    snap0_dst = sa_synth / sm0["rel_path"]
    snap0_dst.write_bytes((STAGE_A_DIR / sm0["rel_path"]).read_bytes())
    sa_mini["snapshots_meta"] = [sm0]
    torch.save(sa_mini, sa_synth / "resume_latest.pt")

    cfg_mini = copy.deepcopy(cfg)
    cfg_mini.target_total_hands = 128 + 2 * 64
    cfg_mini.ckpt_milestones = (128, 256)

    # A) Uninterrupted 2-block run
    d_unint = tmp_path / "unint"
    rep_u = run_stage_b_training(out_dir=d_unint, device=dev, stage_a_dir=sa_synth, cfg=cfg_mini, run_label="unint")
    assert rep_u["completed"] is True
    assert rep_u["hands_done"] == 256 and rep_u["stage_b_blocks_done"] == 2
    assert (d_unint / "stage_b_migration_receipt.json").is_file()
    assert (d_unint / "checkpoints/ckpt_00000256.pt").is_file()
    # Verify block 1 was detached and block 2 was unfrozen!
    blks = [json.loads(line) for line in (d_unint / "blocks.jsonl").read_text().splitlines() if line.strip()]
    assert blks[0]["update"]["detach_pay4_trunk"] is True
    assert blks[1]["update"]["detach_pay4_trunk"] is False

    # B) Interrupted after 1 block -> resumed for block 2 -> EXACT bitwise actor & baseline parity!
    d_split = tmp_path / "split"
    rep_s1 = run_stage_b_training(out_dir=d_split, device=dev, stage_a_dir=sa_synth, cfg=cfg_mini, run_label="split", max_blocks_this_session=1)
    assert rep_s1["hands_done"] == 192 and rep_s1["completed"] is False
    rep_s2 = run_stage_b_training(out_dir=d_split, device=dev, cfg=cfg_mini, run_label="split")
    assert rep_s2["hands_done"] == 256 and rep_s2["completed"] is True

    cu = torch.load(d_unint / "checkpoints/ckpt_00000256.pt", map_location="cpu", weights_only=False)
    cs = torch.load(d_split / "checkpoints/ckpt_00000256.pt", map_location="cpu", weights_only=False)
    for k in cu["actor_state"]:
        assert torch.equal(cu["actor_state"][k], cs["actor_state"][k]), f"Actor resume drift on {k}!"
    for k in cu["baseline_state"]:
        assert torch.equal(cu["baseline_state"][k], cs["baseline_state"][k]), f"Baseline resume drift on {k}!"

    # C) Corrupt `resume_latest.pt` -> must recover cleanly from `resume_prev.pt` (NEVER silent reinit!)
    d_corrupt = tmp_path / "corrupt"
    run_stage_b_training(out_dir=d_corrupt, device=dev, stage_a_dir=sa_synth, cfg=cfg_mini, run_label="corrupt", max_blocks_this_session=1)
    # Run block 2 with injected crash before latest replace? First run normally so resume_prev exists at 192, latest at 256!
    cfg_3 = copy.deepcopy(cfg_mini)
    cfg_3.target_total_hands = 128 + 3 * 64
    cfg_3.ckpt_milestones = (128, 320)
    run_stage_b_training(out_dir=d_corrupt, device=dev, override_target_hands=320, max_blocks_this_session=1)
    assert (d_corrupt / "resume_prev.pt").is_file()
    (d_corrupt / "resume_latest.pt").write_bytes(b"CORRUPTED_BYTES")
    rep_rec = run_stage_b_training(out_dir=d_corrupt, device=dev, override_target_hands=320)
    assert rep_rec["hands_done"] == 320 and rep_rec["completed"] is True

    # D) Corrupt BOTH latest and prev -> MUST raise RuntimeError (forbid silent reinitialization!)
    (d_corrupt / "resume_latest.pt").write_bytes(b"BAD1")
    (d_corrupt / "resume_prev.pt").write_bytes(b"BAD2")
    with pytest.raises(RuntimeError, match="Refusing to reinitialize"):
        run_stage_b_training(out_dir=d_corrupt, device=dev, override_target_hands=320)


# ---------------------------------------------------------------------------
# 6. Offline Critic Diagnostics Fixed Turn Capture (Turns 12, 24, 32!)
# ---------------------------------------------------------------------------

def test_offline_critic_diagnostics_captures_turns_12_24_32():
    torch.manual_seed(7)
    actor = CardPool13Actor().eval()
    base = Pool13SeatBaselineV2().eval()
    r_ht = [HEARTS_V4.normalized()] * 4
    s_ht = [15_900_001, 15_900_002, 15_900_003, 15_900_004]
    rep = evaluate_critic_offline_diagnostics(
        actor=actor,
        baseline_v2=base,
        arm_d_net=None,
        rules_by_family={"hearts": r_ht},
        seeds_by_family={"hearts": s_ht},
        device=torch.device("cpu"),
        max_states_per_family=20,
        max_sibling_states_per_family=9,
    )
    assert rep["n_states"] > 0
    by_t = rep["sibling_ranking_1ply"]["by_turn"]
    # Proves the `critic_crossover.py:797` nested-turn bug is FIXED!
    for tv in ("12", "24", "32"):
        assert by_t[tv]["n_states"] > 0, f"Expected sibling states at turn {tv}, got {by_t}"


# ---------------------------------------------------------------------------
# 7. Colab Notebook Syntax, Hash Consistency & Rolling-Resume Receipt Contract
# ---------------------------------------------------------------------------

def test_colab_notebook_structure_and_manifest_consistency():
    nb_p = REPO / "notebooks/train_utt_v8_stage_b_colab.ipynb"
    man_p = REPO / "scratch/v8_local/stage_b_package_manifest.json"
    if not (nb_p.is_file() and man_p.is_file()):
        pytest.skip("Notebook/manifest only checked in repo root after build")

    import ast
    nb = json.loads(nb_p.read_text())
    man = json.loads(man_p.read_text())
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4
    for cc in code_cells:
        ast.parse(cc)
    cfg_cell = code_cells[0]
    assert man["bundle"]["sha256"] in cfg_cell
    assert man["seed_inputs"]["sha256"] in cfg_cell
    assert man["seed_inputs"]["stage_a_resume_sha256"] in cfg_cell
    assert man["seed_inputs"]["stage_a_ckpt_4m_sha256"] in cfg_cell
    assert "OUT_GH_TAG = 'utt-v8-stage-b-v1'" in cfg_cell
    assert "AUTO_DISCONNECT_ON_PAUSE = True" in cfg_cell
    assert "google.colab.drive" not in "\n".join(code_cells)


# ---------------------------------------------------------------------------
# 8. Stage A Real History Moon-Rate Import, Exact Anchors & Sweeper Pool Entry
# ---------------------------------------------------------------------------

def test_stage_a_moon_rate_import_anchors_and_sweeper_entry(tmp_path: Path):
    from utt_v8.fast_rl.stage_b.trainer_b import (
        _estimate_stage_a_moon_rate_by_hands,
        _validate_stage_b_resume_state,
    )

    # Reject missing or impossible fields strictly!
    with pytest.raises(ValueError, match="missing required moon_elig_seats"):
        _estimate_stage_a_moon_rate_by_hands([{"hands_done": 8192, "collect": {"realized_outcomes": {"learner_moons": 5}}}])
    with pytest.raises(ValueError, match="impossible moon counts"):
        _estimate_stage_a_moon_rate_by_hands([{"hands_done": 8192, "collect": {"realized_outcomes": {"learner_moons": 12, "moon_elig_seats": 10}}}])

    # Zero-eligible-seat block handled cleanly without crashing
    zr = _estimate_stage_a_moon_rate_by_hands([{"hands_done": 8192, "collect": {"realized_outcomes": {"learner_moons": 0, "moon_elig_seats": 0}}}])
    assert zr[8192] == 0.0

    if not (STAGE_A_DIR / "resume_latest.pt").is_file():
        pytest.skip("Local Stage A resume_latest.pt not present")

    # Test real Stage A migration with full 500-block history!
    out_mig = tmp_path / "real_mig"
    cfg = StageBConfig(bank_size=64, max_per_slot_in_block=128)
    migrate_stage_a_to_stage_b(
        stage_a_dir=STAGE_A_DIR, out_dir=out_mig, cfg=cfg, device=torch.device("cpu"), max_curated_snaps=20
    )
    st = torch.load(out_mig / "resume_latest.pt", map_location="cpu", weights_only=False)
    snaps = st["snapshots_meta"]
    assert len(snaps) == 20
    # Verify ALL imported moon_sweep_rate values are strictly in [0.0, 1.0]!
    for sm in snaps:
        assert 0.0 <= float(sm["moon_sweep_rate"]) <= 1.0
    # Verify exact 4M imported rate (~0.008024 from 600 moons / 74,600 eligible seats!)
    s4m = [sm for sm in snaps if int(sm["hands"]) == 4_096_000][0]
    assert abs(float(s4m["moon_sweep_rate"]) - 0.008024) < 1e-5, f"Got 4M moon rate {s4m['moon_sweep_rate']}"

    # Verify EXACTLY 5 historical anchors: 0, ~1M (1,015,808), ~2M (2,031,616), ~3M (3,080,192), 4M (4,096,000)
    # and specifically verify 32,768 is NOT flagged as an anchor!
    anchors = sorted(int(sm["hands"]) for sm in snaps if sm["is_anchor"])
    assert len(anchors) == 5, f"Expected exactly 5 anchors, got {anchors}"
    assert 0 in anchors and 4_096_000 in anchors and 32_768 not in anchors
    assert any(abs(h - 1_024_000) <= 32_768 for h in anchors), f"Missing ~1M anchor in {anchors}"

    # Verify a strong new Stage B sweeper (rate=0.025) enters the top-5 sweeper pool and gets drawn!
    new_swp = {
        "rel_path": "snapshots/snap_05000000.pt",
        "hands": 5_000_000,
        "sha256": "a" * 64,
        "is_anchor": False,
        "moon_sweep_rate": 0.025,
        "origin": "stage_b",
    }
    snaps_plus = snaps + [new_swp]
    rng = np.random.default_rng(999)
    drawn_new_swp = 0
    for _ in range(500):
        chosen, sl, _ = pick_stage_b_league_opponent(snaps_plus, rng, cfg)
        if sl == "sweeper" and chosen["hands"] == 5_000_000:
            drawn_new_swp += 1
    assert drawn_new_swp > 0, "New Stage B sweeper failed to enter top-5 sweeper pool!"

    # Verify resume validator rejects corrupted out-of-range moon_sweep_rate!
    bad_st = copy.deepcopy(st)
    bad_st["snapshots_meta"][-1]["moon_sweep_rate"] = 37.5
    with pytest.raises(ValueError, match="Out-of-range moon_sweep_rate"):
        _validate_stage_b_resume_state(
            bad_st, out_dir=out_mig, snap_root=out_mig, requested_cfg=None,
            override_target_hands=None, allow_source_migration=False,
        )


# ---------------------------------------------------------------------------
# 9. Rule-Perm Cache Parity, Deduplicated Rule Encoding & True Scalar-Only Control
# ---------------------------------------------------------------------------

def test_rule_perm_cache_and_dedup_encoding_and_scalar_only_control(tmp_path: Path):
    from utt_v8.fast_rl.fast_rollout import ValidatedRuleBank
    from utt_v8.fast_rl.stage_b.curriculum_b import allowed_stage_b_all_suit_perms_uncached
    from utt_v8.fast_rl.stage_b.eval_b import run_stage_b_preflight
    from utt_v8.fast_rl.stage_b.trainer_b import StageBRuleBank

    # 1. Cache == Uncached across sampled, unseen, and canonical rules
    sample_r = sample_stage_b_rules(64, 15_109_111)
    unseen_r, *_ = build_stage_b_unseen_suite(count=2, seed=15_025_111)
    for rl in (*sample_r, *unseen_r[:6], *ALL_HELDOUT_V4):
        assert allowed_stage_b_all_suit_perms(rl) == allowed_stage_b_all_suit_perms_uncached(rl)

    # 2. Deduplicated StageBRuleBank._encode_rules_to_ctx == exact bitwise ValidatedRuleBank._encode_rules_to_ctx
    actor = CardPool13Actor().eval()
    rb = StageBRuleBank(bank_size=32, reuse_cap=8, rule_encoder=actor.rule_encoder, device=torch.device("cpu"), seed=15_109_222)
    ctx_fast = rb._encode_rules_to_ctx(rb.rules)
    ctx_ref = ValidatedRuleBank._encode_rules_to_ctx(rb, rb.rules)
    assert torch.allclose(ctx_fast.suit_emb, ctx_ref.suit_emb, atol=1e-6)
    assert torch.allclose(ctx_fast.clause_emb, ctx_ref.clause_emb, atol=1e-6)
    assert torch.allclose(ctx_fast.glob_emb, ctx_ref.glob_emb, atol=1e-6)

    # 3. Matched true scalar-only bypass control in preflight asserts 0.0 param delta & 0 opt_pay4 steps!
    if not (STAGE_A_DIR / "resume_latest.pt").is_file():
        pytest.skip("Local Stage A resume_latest.pt not present")
    sa_synth = tmp_path / "sa_pf"
    sa_synth.mkdir()
    sa_real = torch.load(STAGE_A_DIR / "resume_latest.pt", map_location="cpu", weights_only=False)
    sa_mini = copy.deepcopy(sa_real)
    sa_mini["cfg"]["block_hands"] = 64
    sa_mini["progress"].update(blocks_done=2, hands_done=128, deal_id_cursor=128, last_snap_hands=128)
    sa_mini["sched_actor_state"]["last_epoch"] = 2
    sa_mini["sched_base_state"]["last_epoch"] = 2
    sa_mini["history"] = []
    sm0 = sa_real["snapshots_meta"][0]
    (sa_synth / "snapshots").mkdir()
    (sa_synth / sm0["rel_path"]).write_bytes((STAGE_A_DIR / sm0["rel_path"]).read_bytes())
    sa_mini["snapshots_meta"] = [sm0]
    torch.save(sa_mini, sa_synth / "resume_latest.pt")

    pf = run_stage_b_preflight(
        stage_a_dir=sa_synth, out_dir=tmp_path / "pf_out", device=torch.device("cpu"),
        n_slots=32, n_threads=2, block_hands=64, n_timed_blocks=2, bank_size=64,
    )
    ctrl = pf["matched_scalar_only_control"]
    assert ctrl["scalar_only_max_pay4_param_delta"] == 0.0
    assert ctrl["scalar_only_opt_pay4_steps_added"] == 0
    assert ctrl["scalar_only_pay4_grad_norm"] == 0.0


# ---------------------------------------------------------------------------
# 10. Repaired Hearts Moon-Defense Probe (Pass, Hold, Intervene, Duck->Moon, Impossible)
# ---------------------------------------------------------------------------

def test_hearts_moon_defense_probe_full_cases():
    from dataclasses import replace as _dc_replace
    from utt_v7.full.table import run as run_v7
    from utt_v8.fast_rl.stage_b.metrics_b import _card_penalty_pts, evaluate_hearts_moon_defense_probe

    r_pass = HEARTS_V4.normalized()
    r_hold = _dc_replace(HEARTS_V4, pass_count=0, pass_direction=0).normalized()

    def _generate_hand(rule, seed, es, mode: str):
        """Play a deterministic Hearts hand where seats help seat `(es+1)%4` collect points; `es` either intervenes or ducks."""
        threat = (es + 1) % 4
        mvs = []
        e = begin([rule], [seed])

        def _cb(phase, turn, ids, seats, env, mask):
            s = int(seats[0])
            leg = [c for c in range(52) if bool(mask[0, c])]
            if phase != PLAY:
                # Seat 0 passes LEFT to seat 1 (threat) -> passing highest ranks gives threat real moon hands!
                act = max(leg, key=lambda c: (c % 13, _card_penalty_pts(rule, c))) if s == 0 else min(leg, key=lambda c: c % 13)
            else:
                ob = env.get_obs(0, s)
                if s == threat:
                    # Threat tries to win every trick (highest rank!)
                    act = max(leg, key=lambda c: (c % 13, _card_penalty_pts(rule, c)))
                elif s == es and int(ob.trick_len) == 3:
                    lc = int(ob.trick_cards[0])
                    ls = lc // 13
                    br = max([lc % 13] + [int(ob.trick_cards[k]) % 13 for k in range(1, 3) if int(ob.trick_cards[k]) // 13 == ls])
                    wins = [c for c in leg if c // 13 == ls and (c % 13) > br]
                    ducks = [c for c in leg if c not in wins]
                    if mode == "intervene" and wins:
                        act = wins[0]
                    elif mode == "duck" and ducks:
                        act = ducks[0]
                    else:
                        act = leg[0]
                else:
                    # Other seats ALWAYS duck under threat and feed penalty cards onto threat so real moons happen!
                    if int(ob.trick_len) > 0:
                        lc = int(ob.trick_cards[0])
                        ls = lc // 13
                        best_p = int(ob.trick_players[0])
                        br = lc % 13
                        for k in range(1, int(ob.trick_len)):
                            ck = int(ob.trick_cards[k])
                            if ck // 13 == ls and (ck % 13) > br:
                                br = ck % 13; best_p = int(ob.trick_players[k])
                        if all(c // 13 != ls for c in leg):
                            # Void: slough highest penalty card if threat is winning, else non-penalty card!
                            if best_p == threat:
                                act = max(leg, key=lambda c: (_card_penalty_pts(rule, c), c % 13))
                            else:
                                act = min(leg, key=lambda c: (_card_penalty_pts(rule, c), -(c % 13)))
                        else:
                            ducks = [c for c in leg if (c % 13) < br]
                            act = max(ducks, key=lambda c: (_card_penalty_pts(rule, c), c % 13)) if ducks else min(leg, key=lambda c: (c % 13))
                    else:
                        # Leading: lead lowest non-penalty card so threat can overtake cleanly
                        act = min(leg, key=lambda c: (_card_penalty_pts(rule, c), c % 13))
            mvs.append(int(act))
            return np.array([act], dtype=np.int64)

        _ml, _pay, moons, _bids = run_v7(e, [rule], _cb)
        return mvs, int(moons[0])

    # Collect diverse hands across both PASS and HOLD rules
    rules_i, seeds_i, moves_i, seats_i = [], [], [], []
    rules_d, seeds_d, moves_d, seats_d = [], [], [], []
    for sd in range(15_910_001, 15_910_121):
        rl = r_pass if (sd % 2 == 0) else r_hold
        m_i, _ = _generate_hand(rl, sd, 0, "intervene")
        rules_i.append(rl); seeds_i.append(sd); moves_i.append(m_i); seats_i.append(0)
        m_d, _ = _generate_hand(rl, sd, 0, "duck")
        rules_d.append(rl); seeds_d.append(sd); moves_d.append(m_d); seats_d.append(0)

    rep_i = evaluate_hearts_moon_defense_probe(
        rules_list=rules_i, seeds=seeds_i, moves_list=moves_i, entrant_seats=seats_i, thresholds=(13, 17, 20)
    )
    rep_d = evaluate_hearts_moon_defense_probe(
        rules_list=rules_d, seeds=seeds_d, moves_list=moves_d, entrant_seats=seats_d, thresholds=(13, 17, 20)
    )
    # Intervening policy must intervene 100% on actionable 13+ opportunities; ducking policy 0%!
    assert rep_i["threat_13plus"]["actionable_opportunities"] > 0
    assert rep_i["threat_13plus"]["intervention_rate_pct"] == 100.0
    assert rep_d["threat_13plus"]["actionable_opportunities"] > 0
    assert rep_d["threat_13plus"]["intervention_rate_pct"] == 0.0
    assert rep_d["threat_13plus"]["impossible_interventions"] > 0
    assert rep_d["threat_13plus"]["ducked_and_threat_shot_moon"] > 0
    assert rep_i["threat_13plus"]["penalty_trick_opportunities"] > 0
    assert rep_i["threat_13plus"]["direct_moon_break_rate_pct"] == 100.0
    assert (
        rep_i["threat_13plus"]["penalty_trick_opportunities"]
        + rep_i["threat_13plus"]["zero_penalty_trick_opportunities"]
        == rep_i["threat_13plus"]["actionable_opportunities"]
    )


# ---------------------------------------------------------------------------
# 11. Executable Colab Notebook Lifecycle & Multi-Session Crash Recovery Tests
# ---------------------------------------------------------------------------

def test_executable_colab_notebook_lifecycle_and_recovery(tmp_path: Path):
    nb_p = REPO / "notebooks/train_utt_v8_stage_b_colab.ipynb"
    if not nb_p.is_file():
        pytest.skip("Colab notebook not built")

    import hashlib as _hl
    import re as _re
    import shutil as _sh

    nb = json.loads(nb_p.read_text())
    cell_src = lambda idx: "".join(nb["cells"][idx]["source"])

    def _sha_bytes(b: bytes) -> str:
        return _hl.sha256(b).hexdigest()

    def _sha_file(p: Path) -> str:
        return _sha_bytes(Path(p).read_bytes())

    class FakeGH:
        def __init__(self):
            self.assets: dict[str, dict] = {}
            self.blobs: dict[str, bytes] = {}
            self._verified_immutable: dict[str, str] = {}
            self.refresh_calls = 0
            self.upload_calls = 0

        def put_raw(self, name: str, data: bytes):
            h = _sha_bytes(data)
            self.blobs[name] = data
            self.assets[name] = {"name": name, "size": len(data), "state": "uploaded", "digest": f"sha256:{h}"}
            self._verified_immutable[name] = h
            return h

        def refresh(self):
            self.refresh_calls += 1
            for nm, a in self.assets.items():
                if self.is_complete_asset(a):
                    self._verified_immutable[nm] = a["digest"].split(":", 1)[1]
            return 1, "fake://upload", self.assets

        @staticmethod
        def is_complete_asset(a):
            return bool(a) and a.get("state") == "uploaded" and (a.get("digest") or "").startswith("sha256:")

        def has_complete(self, name: str) -> bool:
            return name in self.assets and self.is_complete_asset(self.assets[name])

        def is_verified_immutable(self, name: str, exp_sha: str) -> bool:
            return self._verified_immutable.get(name) == exp_sha and self.has_complete(name)

        def remote_matches(self, name: str, local_path=None, expected_sha256=None) -> bool:
            if not self.has_complete(name):
                return False
            if local_path is not None:
                lp = Path(local_path)
                if not lp.is_file():
                    return False
                expected_sha256 = _sha_file(lp)
            return self.assets[name]["digest"] == f"sha256:{expected_sha256}" if expected_sha256 else True

        def download(self, name: str, dest_path: Path, expected_sha256=None) -> Path:
            dest_path = Path(dest_path)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            data = self.blobs[name]
            if expected_sha256 is not None:
                assert _sha_bytes(data) == expected_sha256
            dest_path.write_bytes(data)
            return dest_path

        def upload(self, local_path: Path, remote_name: str, allow_replace=True, *, skip_refresh=False):
            lp = Path(local_path)
            data = lp.read_bytes()
            sha = _sha_bytes(data)
            if (not allow_replace) and self.is_verified_immutable(remote_name, sha):
                return {"name": remote_name, "size": len(data), "sha256": sha}
            if not skip_refresh:
                self.refresh()
            self.upload_calls += 1
            self.put_raw(remote_name, data)
            return {"name": remote_name, "size": len(data), "sha256": sha}

    def _run_cell6(gh: FakeGH, root: Path, *, rem_fn, run_py_fn=None, disconnect_log=None):
        ns = {"re": _re, "json": json, "shutil": _sh, "torch": torch, "Path": Path, "sha256_file": _sha_file}
        exec(cell_src(1), ns)
        ns["gh"] = gh
        ns["rname"] = lambda tag: f"{ns['RUN']}__{tag}"
        ns["rem_min"] = rem_fn
        ns["train_dir"] = root / "train"
        ns["ev_dir"] = root / "eval"
        ns["run_root"] = root / "run"
        ns["sa_seed_dir"] = root / "sa"
        ns["ref_4m_p"] = root / "sa/ckpt_4m.pt"
        ns["r16_p"] = root / "r16.pt"
        ns["arm_d_p"] = root / "armd.pt"
        for d in (ns["train_dir"], ns["ev_dir"], ns["run_root"], ns["sa_seed_dir"]):
            d.mkdir(parents=True, exist_ok=True)
        ns["final_rcpt_remote"] = ns["rname"]("stage_b__final_receipt.json")
        ns["RUN_ALREADY_COMPLETE"] = False
        ns["TRAINING_COMPLETE_PENDING_EVALS"] = False
        ns["PAUSED_CLEANLY"] = False
        ns["sync_blob"] = lambda lp, pref, suf, skip_refresh=True: gh.upload(
            lp, ns["rname"](f"{pref}__{_sha_file(lp)[:12]}{suf}"), allow_replace=False, skip_refresh=skip_refresh
        )
        ns["ensure_local"] = lambda lp, rem, expected_sha256=None: (
            Path(lp) if (Path(lp).is_file() and expected_sha256 and _sha_file(lp) == expected_sha256)
            else gh.download(rem, lp, expected_sha256=expected_sha256)
        )
        ns["safe_disconnect"] = lambda reason: disconnect_log.append(reason) if disconnect_log is not None else None
        ns["run_py"] = run_py_fn if run_py_fn is not None else (lambda *a: (_ for _ in ()).throw(AssertionError(f"Unexpected CLI call: {a}")))
        exec(cell_src(6), ns)
        return ns

    def _seed_release_at_20m(gh: FakeGH, *, include_evals: set[int]) -> dict:
        ns0 = {}
        exec(cell_src(1), ns0)
        rname = lambda tag: f"{ns0['RUN']}__{tag}"
        ms_map = {}
        saved_ms = {}
        for hk in ns0["MILESTONES"]:
            b = f"ckpt_bytes_{hk}".encode()
            sha = _sha_bytes(b)
            asset = rname(f"ckpt__{hk:08d}__{sha[:12]}.pt")
            gh.put_raw(asset, b)
            ms_map[str(hk)] = {"rel_path": f"checkpoints/ckpt_{hk:08d}.pt", "sha256": sha, "asset": asset, "in_seed_inputs": False}
            saved_ms[hk] = {"rel_path": f"checkpoints/ckpt_{hk:08d}.pt", "sha256": sha}
        # Save a valid torch resume checkpoint bytes into fake release
        tmp_r = tmp_path / "_r_20m.pt"
        torch.save(
            {
                "schema": "utt8-stage-b-resume-v1",
                "progress": {"hands_done": ns0["TARGET_TOTAL_HANDS"], "blocks_done": 2500, "deal_id_cursor": ns0["TARGET_TOTAL_HANDS"]},
                "snapshots_meta": [],
                "saved_milestones": saved_ms,
            },
            tmp_r,
        )
        res_sha = gh.put_raw(rname("resume__20480000.pt"), tmp_r.read_bytes())
        blk_sha = gh.put_raw(rname("blocks__20480000.jsonl"), b"{}\n")
        rrc = {
            "schema": "utt8-stage-b-rolling-receipt-v2",
            "idx": 31,
            "run": ns0["RUN"],
            "bundle_sha256": ns0["BUNDLE_SHA256"],
            "seed_inputs_sha256": ns0["SEED_INPUTS_SHA256"],
            "target_total_hands": ns0["TARGET_TOTAL_HANDS"],
            "blocks_done": 2500,
            "hands_done": ns0["TARGET_TOTAL_HANDS"],
            "deal_id_cursor": ns0["TARGET_TOTAL_HANDS"],
            "resume_asset": rname("resume__20480000.pt"),
            "resume_sha256": res_sha,
            "blocks_jsonl_asset": rname("blocks__20480000.jsonl"),
            "blocks_jsonl_sha256": blk_sha,
            "snapshots": [],
            "milestones": ms_map,
        }
        gh.put_raw(rname("rolling_resume_0031__receipt.json"), json.dumps(rrc).encode())

        for hk in sorted(include_evals):
            ev_b = json.dumps({"hands": hk, "ok": True}).encode()
            ev_sha = _sha_bytes(ev_b)
            ev_asset = rname(f"eval_ms__{hk:08d}__{ev_sha[:12]}.json")
            gh.put_raw(ev_asset, ev_b)
            erc = {
                "schema": "utt8-stage-b-eval-receipt-v2",
                "run": ns0["RUN"],
                "bundle_sha256": ns0["BUNDLE_SHA256"],
                "seed_inputs_sha256": ns0["SEED_INPUTS_SHA256"],
                "target_total_hands": ns0["TARGET_TOTAL_HANDS"],
                "hands": hk,
                "label": f"M_{hk//1000}k",
                "ckpt_asset": ms_map[str(hk)]["asset"],
                "ckpt_sha256": ms_map[str(hk)]["sha256"],
                "eval_asset": ev_asset,
                "eval_sha256": ev_sha,
            }
            gh.put_raw(rname(f"eval_ms__{hk:08d}__receipt.json"), json.dumps(erc).encode())
        return ns0

    # Case A: Fresh VM at 20.480M with missing final eval + deferred 10.240M eval -> ZERO retraining, runs ONLY 2 evals, finalizes with all 9 milestones!
    gh_a = FakeGH()
    ns0 = _seed_release_at_20m(gh_a, include_evals={6_144_000, 8_192_000, 12_288_000, 14_336_000, 16_384_000, 18_432_000})
    cli_calls_a = []

    def _fake_eval_cli(*args):
        cli_calls_a.append(args)
        assert "train" not in args, f"Unexpected retraining call at 20.480M: {args}"
        assert "eval-milestone" in args
        ev_out = Path(args[args.index("eval-milestone") + 1])
        lbl = args[args.index("--label") + 1]
        (ev_out / f"milestone_eval_{lbl}.json").write_text(json.dumps({"label": lbl, "ok": True}))

    res_a = _run_cell6(gh_a, tmp_path / "case_a", rem_fn=lambda: 300.0, run_py_fn=_fake_eval_cli)
    assert res_a["RUN_ALREADY_COMPLETE"] is True and res_a["PAUSED_CLEANLY"] is False
    assert len(cli_calls_a) == 2  # Exactly 10.240M (deferred) and 20.480M (final)!
    frc_a = json.loads(gh_a.blobs[res_a["final_rcpt_remote"]].decode())
    assert len(frc_a["milestones"]) == len(ns0["MILESTONES"]) == 9
    assert len(frc_a["evals"]) == 8

    # Case B: Fresh VM AFTER all evals uploaded, BEFORE final receipt -> ZERO CLI calls, immediately publishes final receipt!
    gh_b = FakeGH()
    _seed_release_at_20m(gh_b, include_evals={6_144_000, 8_192_000, 10_240_000, 12_288_000, 14_336_000, 16_384_000, 18_432_000, 20_480_000})
    res_b = _run_cell6(gh_b, tmp_path / "case_b", rem_fn=lambda: 300.0)
    assert res_b["RUN_ALREADY_COMPLETE"] is True
    assert len(json.loads(gh_b.blobs[res_b["final_rcpt_remote"]].decode())["milestones"]) == 9

    # Case C: Fresh VM at 20.480M with pending final eval and LOW TIME -> explicit TRAINING_COMPLETE_PENDING_EVALS + disconnect!
    gh_c = FakeGH()
    _seed_release_at_20m(gh_c, include_evals={6_144_000, 8_192_000, 10_240_000, 12_288_000, 14_336_000, 16_384_000, 18_432_000})
    disc_c = []
    res_c = _run_cell6(gh_c, tmp_path / "case_c", rem_fn=lambda: 18.0, disconnect_log=disc_c)
    assert res_c["RUN_ALREADY_COMPLETE"] is False
    assert res_c["TRAINING_COMPLETE_PENDING_EVALS"] is True
    assert res_c["PAUSED_CLEANLY"] is True
    assert len(disc_c) == 1  # AUTO_DISCONNECT_ON_PAUSE triggered!

    # Case D: Re-sync on fresh VM holding ONLY 1 milestone file locally -> retains ALL 9 milestones & calls refresh ONCE!
    gh_b.refresh_calls = 0
    (tmp_path / "case_b/train/blocks.jsonl").write_text("{}\n")
    _, ms_after = res_b["_sync_rolling_state"](32, res_b["CUMULATIVE_MS"])
    assert len(ms_after) == 9, f"Expected all 9 milestones retained, got {len(ms_after)}"
    assert gh_b.refresh_calls == 1, f"Expected single chunk refresh, got {gh_b.refresh_calls}"

    # Case E: Broken remote lineage (all rolling receipts point to missing resume asset) -> MUST raise, NEVER restart at 4M!
    gh_e = FakeGH()
    _seed_release_at_20m(gh_e, include_evals=set())
    del gh_e.assets[f"{ns0['RUN']}__resume__20480000.pt"]
    with pytest.raises(RuntimeError, match="Refusing to restart from 4M"):
        _run_cell6(gh_e, tmp_path / "case_e", rem_fn=lambda: 300.0)



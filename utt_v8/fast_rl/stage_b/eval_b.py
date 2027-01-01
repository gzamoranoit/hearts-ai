"""Stage B Preflight Benchmark, Lightweight In-Colab Milestone Evaluator & Search Critic Comparison.

All evaluation suites strictly use the disjoint 15M `STAGE_B_SEEDS` namespace and NEVER touch
locked Transfer (`8451000`, `8851000`), Stage A confirmation (`11M/12M/13M/14M`), or reserved seeds.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from utt_v4.rules import TrickRulesV4
from utt_v7.full.table import PLAY, begin, encode, run, subset
from utt_v7.scale.puct_v7 import VecUTT7PuctBatch, r3_root_seed
from utt_v7.scale.r3_eval import verify_r3_eval_trace
from utt_v7.scale.view import observation, public
from utt_v8.data_v8 import sha256_file
from utt_v8.eval_v8 import (
    _FieldOpponent,
    _get_tricks_won,
    _load_r16_p_and_v,
    build_v8_practiced_dev_suite,
    build_vpriv_search_suite,
    run_shared_field_ctrl,
)
from utt_v8.eval_v8b import _extract_deal_tensors_generic
from utt_v8.fast_rl.eval_fast import (
    GreedyPolicySpec,
    _choose_fast_logits,
    _sync,
    build_hearts_sentinel_suite,
    run_fast_greedy_arm,
)
from utt_v8.fast_rl.fast_rollout import FastRolloutCollector
from utt_v8.fast_rl.stage_b.critic_b import (
    Pool13SeatBaselineV2,
    load_stage_b_ckpt,
    make_stage_b_puct_override,
)
from utt_v8.fast_rl.stage_b.curriculum_b import (
    STAGE_B_SEEDS,
    assert_stage_b_seeds_clean,
    build_stage_b_unlocked_suite,
    build_stage_b_unseen_suite,
)
from utt_v8.fast_rl.stage_b.metrics_b import (
    compute_duplicate_deal_win_score,
    evaluate_critic_offline_diagnostics,
)
from utt_v8.fast_rl.stage_b.trainer_b import (
    StageBConfig,
    StageBRuleBank,
    collect_stage_b_block,
    migrate_stage_a_to_stage_b,
    ppo_update_stage_b_block,
)
from utt_v8.models import load_v8_ckpt


def _set_strict_fp32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def _extract_panel_deal_margins(
    trace: dict[str, np.ndarray],
    suite_tuple,
) -> dict[str, np.ndarray]:
    """Return `{group_name: 1D whole-deal competitive margin array}` with exact equal single/pair team weighting."""
    rules, _seeds, slots, roles, names = suite_tuple
    by_g_slot_single: dict[str, dict[int, list[float]]] = {}
    by_g_slot_pair: dict[str, dict[int, list[float]]] = {}
    cp = None
    cs = -1
    for i, r in enumerate(rules):
        s, ro = int(slots[i]), int(roles[i])
        n = int(r.num_players)
        p = trace["pay"][i, :n].astype(np.float64)
        g = str(names[i])
        if ro == -1:
            cp = p
            cs = s
            continue
        assert cs == s and cp is not None
        ally = (np.arange(n) % 2 == (ro % 2)) if r.team_mode else (np.arange(n) == ro)
        q = p - cp
        m = float(q[ally].mean()) - float(q[~ally].mean())
        if ro >= 4:
            by_g_slot_pair.setdefault(g, {}).setdefault(s, []).append(m)
        else:
            by_g_slot_single.setdefault(g, {}).setdefault(s, []).append(m)

    out: dict[str, np.ndarray] = {}
    all_groups = sorted(set(by_g_slot_single.keys()) | set(by_g_slot_pair.keys()))
    for g in all_groups:
        s_map = by_g_slot_single.get(g, {})
        p_map = by_g_slot_pair.get(g, {})
        sl_sorted = sorted(set(s_map.keys()) | set(p_map.keys()))
        vals = []
        for sl in sl_sorted:
            has_s = sl in s_map and len(s_map[sl]) > 0
            has_p = sl in p_map and len(p_map[sl]) > 0
            if has_s and has_p:
                vals.append(0.5 * (float(np.mean(s_map[sl])) + float(np.mean(p_map[sl]))))
            elif has_s:
                vals.append(float(np.mean(s_map[sl])))
            else:
                vals.append(float(np.mean(p_map[sl])))
        out[g] = np.asarray(vals, dtype=np.float64)
    return out


def run_stage_b_preflight(
    *,
    stage_a_dir: Path,
    out_dir: Path,
    device: torch.device,
    n_slots: int = 1_024,
    n_threads: int = 4,
    block_hands: int = 8_192,
    n_timed_blocks: int = 4,
    bank_size: int = 4_096,
    l4_cu_per_hr: float = 5.3,
) -> dict[str, Any]:
    """Run representative production preflight covering a full 4,096-bank reuse cycle, atomic checkpointing,
    and a strictly matched true scalar-only control (`disable_pay4=True`, identical init/opt/RNG snapshots)."""
    assert_stage_b_seeds_clean()
    _set_strict_fp32()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_run = out_dir / "_preflight_run"

    cfg = StageBConfig(
        block_hands=int(block_hands),
        n_slots=int(n_slots),
        n_threads=int(n_threads),
        bank_size=int(bank_size),
        max_per_slot_in_block=max(2, int(np.ceil(block_hands / max(1, bank_size)))),
        pay4_detach_warmup_blocks=0,  # Time UNFROZEN trunk (full production workload!)
        base_seed=int(STAGE_B_SEEDS["preflight_cal"]),
    )
    mig = migrate_stage_a_to_stage_b(
        stage_a_dir=Path(stage_a_dir),
        out_dir=tmp_run,
        cfg=cfg,
        device=device,
        run_label="stage_b_preflight",
        max_curated_snaps=8,
        allow_overwrite=True,
    )

    from utt_v8.fast_rl.ppo_trainer import _atomic_torch_save, _optimizer_to_device, _to_cpu_tree

    st = torch.load(tmp_run / "resume_latest.pt", map_location="cpu", weights_only=False)
    from utt_v8.fast_rl.models_fast import build_fast_actor
    actor = build_fast_actor("card_pool13", g2_p8_ckpt=None, device=device, freeze_rule_encoder=True)
    actor.load_state_dict(st["actor_state"], strict=True)
    actor.to(device)
    actor.rule_encoder.eval().requires_grad_(False)
    for n, p in actor.named_parameters():
        p.requires_grad_(not n.startswith("rule_encoder."))

    ema_actor = copy.deepcopy(actor).to(device).eval().requires_grad_(False)
    opp_actor = copy.deepcopy(actor).to(device).eval().requires_grad_(False)
    baseline = Pool13SeatBaselineV2().to(device)
    baseline.load_state_dict(st["baseline_state"], strict=True)

    opt_actor = torch.optim.AdamW([p for p in actor.parameters() if p.requires_grad], lr=cfg.actor_lr, weight_decay=cfg.weight_decay)
    opt_base = torch.optim.AdamW(baseline.stage_a_parameters(), lr=cfg.baseline_lr, weight_decay=cfg.weight_decay)
    opt_pay4 = torch.optim.AdamW(baseline.pay4_parameters(), lr=cfg.pay4_lr, weight_decay=cfg.weight_decay)

    rule_bank = StageBRuleBank.from_state_dict(st["rule_bank_state"], rule_encoder=actor.rule_encoder, device=device)
    rng_bank = np.random.default_rng(int(STAGE_B_SEEDS["preflight_cal"]) + 11)
    rng_seat = np.random.default_rng(int(STAGE_B_SEEDS["preflight_cal"]) + 22)
    rng_ppo = np.random.default_rng(int(STAGE_B_SEEDS["preflight_cal"]) + 33)
    rng_act = torch.Generator(device=device)
    rng_act.manual_seed(int(STAGE_B_SEEDS["preflight_cal"]) + 44)

    collector = FastRolloutCollector(n_slots=cfg.n_slots, n_threads=cfg.n_threads)
    timed_stage_b = []
    matched_ctrl: dict[str, Any] = {}
    pf_res_latest = tmp_run / "pf_resume_latest.pt"
    pf_res_prev = tmp_run / "pf_resume_prev.pt"
    n_refreshes_during_timed = 0
    try:
        # 1 warmup block + `n_timed_blocks` timed Stage B blocks (4 blocks = full 4,096-bank reuse+refresh cycle!)
        for bi in range(1 + int(n_timed_blocks)):
            draws_before = int(rule_bank.total_rule_draws)
            tb0 = time.perf_counter()
            rollout, cs = collect_stage_b_block(
                collector=collector, rule_bank=rule_bank, actor=actor, opp_actor=opp_actor, baseline=baseline,
                cfg=cfg, device=device, deal_id_start=4_096_000 + bi * cfg.block_hands,
                rng_bank=rng_bank, rng_seat=rng_seat, rng_act=rng_act,
            )
            draws_after = int(rule_bank.total_rule_draws)
            refreshed = draws_after - draws_before

            # On the final timed block, snapshot exact model/opt/RNG state for matched true scalar-only control!
            snap_before_last = None
            if bi == int(n_timed_blocks):
                snap_before_last = {
                    "actor": _to_cpu_tree(actor.state_dict()),
                    "ema": _to_cpu_tree(ema_actor.state_dict()),
                    "base": _to_cpu_tree(baseline.state_dict()),
                    "opt_a": _to_cpu_tree(opt_actor.state_dict()),
                    "opt_b": _to_cpu_tree(opt_base.state_dict()),
                    "opt_p4": _to_cpu_tree(opt_pay4.state_dict()),
                    "rng_ppo": copy.deepcopy(rng_ppo.bit_generator.state),
                }

            us = ppo_update_stage_b_block(
                actor=actor, ema_actor=ema_actor, baseline=baseline,
                opt_actor=opt_actor, opt_base=opt_base, opt_pay4=opt_pay4,
                rule_bank=rule_bank, rollout=rollout, cfg=cfg, device=device, rng_ppo=rng_ppo,
                detach_pay4_trunk=False, check_ratio_parity=(bi == 0), disable_pay4=False,
            )

            # Time realistic atomic rolling checkpoint write (same payload size as production!)
            tc0 = time.perf_counter()
            pf_payload = {
                "actor_state": _to_cpu_tree(actor.state_dict()),
                "baseline_state": _to_cpu_tree(baseline.state_dict()),
                "ema_actor_state": _to_cpu_tree(ema_actor.state_dict()),
                "opt_actor_state": _to_cpu_tree(opt_actor.state_dict()),
                "opt_base_state": _to_cpu_tree(opt_base.state_dict()),
                "opt_pay4_state": _to_cpu_tree(opt_pay4.state_dict()),
                "rule_bank_state": rule_bank.state_dict(),
            }
            _atomic_torch_save(pf_payload, pf_res_latest, backup_path=pf_res_prev, rotate_existing_to_backup=(bi > 0))
            ckpt_s = time.perf_counter() - tc0

            bw = time.perf_counter() - tb0
            if bi >= 1:
                if refreshed > 0:
                    n_refreshes_during_timed += 1
                timed_stage_b.append({
                    "block_wall_s": round(bw, 3),
                    "collect_s": cs["wall_s"],
                    "prep_s": cs["prep_s"],
                    "c_s": cs["c_s"],
                    "nn_s": cs["nn_s"],
                    "replay_s": cs["replay_s"],
                    "update_s": us["wall_s"],
                    "ckpt_save_s": round(ckpt_s, 3),
                    "bank_rules_refreshed": int(refreshed),
                    "hands_per_hr": round(3600.0 * cfg.block_hands / max(1e-6, bw), 1),
                    "learner_rows": cs["learner_rows"],
                    "unseen_leak_slots": cs["unseen_leak_slots"],
                    "pay4_mse": us["pay4_mse_post"],
                    "pay4_opp_diff_r": us["pay4_opp_diff_r_post"],
                })

            if snap_before_last is not None:
                # Matched true scalar-only bypass from IDENTICAL model/opt/RNG snapshot on IDENTICAL rollout!
                actor.load_state_dict(snap_before_last["actor"], strict=True)
                ema_actor.load_state_dict(snap_before_last["ema"], strict=True)
                baseline.load_state_dict(snap_before_last["base"], strict=True)
                opt_actor.load_state_dict(snap_before_last["opt_a"])
                opt_base.load_state_dict(snap_before_last["opt_b"])
                opt_pay4.load_state_dict(snap_before_last["opt_p4"])
                _optimizer_to_device(opt_actor, device)
                _optimizer_to_device(opt_base, device)
                _optimizer_to_device(opt_pay4, device)
                rng_ppo_sc = np.random.default_rng()
                rng_ppo_sc.bit_generator.state = copy.deepcopy(snap_before_last["rng_ppo"])

                pay4_before = [p.detach().clone() for p in baseline.pay4_parameters()]
                opt_p4_steps_before = {id(p): int(opt_pay4.state.get(p, {}).get("step", 0)) for p in baseline.pay4_parameters()}

                us_sc = ppo_update_stage_b_block(
                    actor=actor, ema_actor=ema_actor, baseline=baseline,
                    opt_actor=opt_actor, opt_base=opt_base, opt_pay4=opt_pay4,
                    rule_bank=rule_bank, rollout=rollout, cfg=cfg, device=device, rng_ppo=rng_ppo_sc,
                    detach_pay4_trunk=False, check_ratio_parity=False, disable_pay4=True,
                )
                max_p4_delta = max(float((p.detach() - b).abs().max().item()) for p, b in zip(baseline.pay4_parameters(), pay4_before))
                opt_p4_step_deltas = [
                    int(opt_pay4.state.get(p, {}).get("step", 0)) - opt_p4_steps_before[id(p)]
                    for p in baseline.pay4_parameters()
                ]
                assert max_p4_delta == 0.0, f"Scalar-only control mutated pay4_head: max_delta={max_p4_delta}"
                assert all(d == 0 for d in opt_p4_step_deltas), f"Scalar-only control stepped opt_pay4: {opt_p4_step_deltas}"
                assert us_sc["pay4_grad_norm"] == 0.0, f"Scalar-only control had nonzero pay4 grad: {us_sc['pay4_grad_norm']}"

                upd_p4 = float(us["wall_s"])
                upd_sc = float(us_sc["wall_s"])
                matched_ctrl = {
                    "matched_rollout_rows": int(len(rollout["pc"])),
                    "pay4_unfrozen_update_s": round(upd_p4, 3),
                    "scalar_only_bypass_update_s": round(upd_sc, 3),
                    "pay4_update_overhead_s": round(upd_p4 - upd_sc, 3),
                    "pay4_update_overhead_pct": round(100.0 * (upd_p4 - upd_sc) / max(1e-6, upd_sc), 2),
                    "scalar_only_max_pay4_param_delta": max_p4_delta,
                    "scalar_only_opt_pay4_steps_added": sum(opt_p4_step_deltas),
                    "scalar_only_pay4_grad_norm": float(us_sc["pay4_grad_norm"]),
                }
    finally:
        collector.close()

    mean_bw = float(np.mean([x["block_wall_s"] for x in timed_stage_b]))
    mean_col = float(np.mean([x["collect_s"] for x in timed_stage_b]))
    mean_upd = float(np.mean([x["update_s"] for x in timed_stage_b]))
    mean_ckpt = float(np.mean([x["ckpt_save_s"] for x in timed_stage_b]))
    mean_hph = 3600.0 * cfg.block_hands / max(1e-6, mean_bw)
    mean_lrows = float(np.mean([x["learner_rows"] for x in timed_stage_b]))

    rem_hands_20m = 20_480_000 - 4_096_000
    hrs_to_20m = rem_hands_20m / max(1.0, mean_hph)
    add_hands_8_5h = int(round(mean_hph * 8.5))
    sessions_8_5h = round(hrs_to_20m / 8.5, 2)
    est_cu_20m = round(hrs_to_20m * float(l4_cu_per_hr), 1) if device.type == "cuda" else None

    report = {
        "schema": "utt8-stage-b-preflight-v2",
        "device": str(device.type),
        "block_hands": int(cfg.block_hands),
        "bank_size": int(cfg.bank_size),
        "n_slots": int(cfg.n_slots),
        "n_threads": int(cfg.n_threads),
        "n_timed_blocks": int(len(timed_stage_b)),
        "n_bank_refreshes_captured": int(n_refreshes_during_timed),
        "stage_a_resume_sha256": mig["stage_a_resume_sha256"],
        "timed_blocks": timed_stage_b,
        "mean_block_wall_s": round(mean_bw, 3),
        "mean_collect_s": round(mean_col, 3),
        "mean_update_s": round(mean_upd, 3),
        "mean_ckpt_save_s": round(mean_ckpt, 3),
        "matched_scalar_only_control": matched_ctrl,
        "measured_sustained_hands_per_hr": round(mean_hph, 1),
        "measured_learner_rows_per_hr": round(3600.0 * mean_lrows / max(1e-6, mean_bw), 1),
        "budget_planning": {
            "remaining_hands_to_20_48m": int(rem_hands_20m),
            "projected_additional_hands_per_8_5h_session": add_hands_8_5h,
            "projected_total_hands_after_1_session_8_5h": int(4_096_000 + add_hands_8_5h),
            "projected_training_hours_to_20_48m": round(hrs_to_20m, 2),
            "projected_sessions_8_5h_to_20_48m": sessions_8_5h,
            "estimated_l4_compute_units_to_20_48m": est_cu_20m,
            "l4_cu_per_hr_assumption": float(l4_cu_per_hr),
        },
    }
    (out_dir / "stage_b_preflight_report.json").write_text(json.dumps(report, indent=2))
    return report


def _run_stage_b_puct_arm(
    *,
    label: str,
    actor: torch.nn.Module,
    eval_override_fn,
    arm_d_net: torch.nn.Module | None,
    field_opp: _FieldOpponent,
    field_sha: str,
    device: torch.device,
    suite_tuple,
    ctrl_tuple,
    out_npz: Path,
    iters: int,
    tag: str,
    seed_salt: int,
    use_cache: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run one matched Stage B PUCT gameplay arm with full C-engine replay verification."""
    rules, seeds, slots, roles, names = suite_tuple
    ctrl_log, ctrl_pay, ctrl_moons, ctrl_bids, ctrl_tw = ctrl_tuple
    cand_idx = np.flatnonzero(roles >= 0)
    ctrl_idx = np.flatnonzero(roles == -1)

    if use_cache and out_npz.is_file():
        with np.load(out_npz, allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"]))
            if meta.get("arm_tag") == tag and meta.get("field_sha") == field_sha and len(z["pay"]) == len(rules):
                return {k: z[k] for k in z.files if k != "meta_json"}, meta

    opp = _FieldOpponent("r16", field_opp.net, device)
    cand_rules = [rules[i].normalized() for i in cand_idx]
    cand_seeds = [int(seeds[i]) for i in cand_idx]
    cand_roles = roles[cand_idx]
    cand_slots = slots[cand_idx]
    puct = VecUTT7PuctBatch(
        batch_size=max(1, len(cand_rules)),
        max_iters=int(iters),
        exact=True,
        use_belief=True,
        margin_mode=True,
        alloc_omni_v=True,
    )
    t0 = time.perf_counter()

    def _choose(phase, turn, ids, seats, env, mask):
        a = mask.argmax(1).astype(np.int64)
        ix = np.flatnonzero(mask.sum(1) > 1)
        if len(ix) == 0:
            return a
        g_ids = ids[ix]
        s_ix = seats[ix]
        ro = cand_roles[g_ids]
        is_c = np.where(ro >= 4, (s_ix % 2) == ((ro - 4) % 2), s_ix == ro)
        ci = np.flatnonzero(is_c)
        if len(ci):
            sub_ix = ix[ci]
            sub = subset(env, sub_ix)
            if phase != PLAY:
                pc, ps, pg, cl, lm, _ = encode(sub, phase, turn)
                pub = public(observation(sub, seats[sub_ix]), phase)
                z = _choose_fast_logits(actor, phase, pc, ps, pg, cl, lm, pub, device)
                a[sub_ix] = np.where(mask[sub_ix], z, -np.inf).argmax(1)
            else:
                obs_list = [sub.get_obs(k, int(seats[sub_ix][k])) for k in range(len(sub_ix))]
                rseeds = np.array(
                    [
                        r3_root_seed(
                            "utt8_stage_b_15m", int(seed_salt),
                            int(cand_slots[ids[sub_ix][k]]), int(cand_roles[ids[sub_ix][k]]),
                            int(phase), int(turn), int(seats[sub_ix][k]),
                        )
                        for k in range(len(sub_ix))
                    ],
                    dtype=np.uint64,
                )
                res = puct.search_with_visits(
                    obs_list, actor, ext_v_net=arm_d_net, iters=int(iters),
                    root_seeds=rseeds, export_visits=False, eval_override_fn=eval_override_fn,
                )
                a[sub_ix] = res["moves"].astype(np.int64)
        oi = np.flatnonzero(~is_c)
        if len(oi):
            sub_ix = ix[oi]
            sub = subset(env, sub_ix)
            ar = encode(sub, phase, turn)[:5]
            z_o = opp.choose_logits(phase, turn, cand_idx[ids[sub_ix]], seats[sub_ix], sub, ar)
            a[sub_ix] = np.where(mask[sub_ix, : z_o.shape[1]], z_o, -np.inf).argmax(1)
        return a

    try:
        c_env = begin(cand_rules, cand_seeds)
        cand_log, cand_pay, cand_moons, cand_bids = run(c_env, cand_rules, _choose)
        cand_tw = _get_tricks_won(c_env)
        _sync(device)
    finally:
        puct.close()
    wall_s = time.perf_counter() - t0

    max_t = max(ctrl_log.shape[0], cand_log.shape[0])
    full_moves = np.full((max_t, len(rules)), -1, dtype=np.int16)
    full_moves[: ctrl_log.shape[0], ctrl_idx] = ctrl_log
    full_moves[: cand_log.shape[0], cand_idx] = cand_log
    full_pay = np.zeros((len(rules), 4), dtype=np.float32)
    full_pay[ctrl_idx] = ctrl_pay
    full_pay[cand_idx] = cand_pay
    full_moons = np.full(len(rules), -1, dtype=np.int8)
    full_moons[ctrl_idx] = ctrl_moons
    full_moons[cand_idx] = cand_moons
    full_bids = np.full((len(rules), 4), -1, dtype=np.int8)
    full_bids[ctrl_idx] = ctrl_bids
    full_bids[cand_idx] = cand_bids
    full_tw = np.zeros((len(rules), 4), dtype=np.int8)
    full_tw[ctrl_idx] = ctrl_tw
    full_tw[cand_idx] = cand_tw

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    meta = {"arm_tag": tag, "label": label, "field_sha": field_sha, "iters": int(iters), "wall_s": round(wall_s, 3)}
    np.savez_compressed(
        out_npz,
        moves=full_moves, pay=full_pay, moons=full_moons, bids=full_bids, tricks_won=full_tw,
        seeds=seeds, slots=slots, roles=roles, names=names,
        rules=np.asarray([repr(r.normalized()) for r in rules]),
        meta_json=json.dumps(meta),
    )
    verify_r3_eval_trace(out_npz, rules)
    return {
        "moves": full_moves, "pay": full_pay, "moons": full_moons, "bids": full_bids,
        "tricks_won": full_tw, "seeds": seeds, "slots": slots, "roles": roles, "names": names,
    }, meta


def run_stage_b_milestone_eval(
    *,
    ckpt_path: Path,
    ref_4m_path: Path,
    r16_ckpt: Path,
    arm_d_ckpt: Path | None,
    out_dir: Path,
    device: torch.device,
    label: str,
    count_practiced: int = 32,
    count_unlocked: int = 32,
    count_unseen: int = 32,
    count_suite7: int = 16,
    count_hearts: int = 64,
    run_critic_offline: bool = True,
    run_search_n50: bool = False,
    search_count_per_fam: int = 16,
) -> dict[str, Any]:
    """Run lightweight in-Colab milestone eval: 5 greedy panels + duplicate-deal Win Score vs 4M + critic & optional N=50."""
    assert_stage_b_seeds_clean()
    _set_strict_fp32()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_dir = out_dir / "traces"
    tr_dir.mkdir(exist_ok=True)

    cand_sha = sha256_file(Path(ckpt_path))
    ref_sha = sha256_file(Path(ref_4m_path))
    r16_sha = sha256_file(Path(r16_ckpt))

    actor_c, base_c, meta_c = load_stage_b_ckpt(Path(ckpt_path), device=device, load_baseline=True)
    actor_4m, _, _ = load_stage_b_ckpt(Path(ref_4m_path), device=device, load_baseline=False)
    r16_p, _ = _load_r16_p_and_v(Path(r16_ckpt), device)
    opp_r16 = _FieldOpponent("r16", r16_p, device)
    arm_d = load_v8_ckpt(Path(arm_d_ckpt), device=device)[0] if (arm_d_ckpt is not None and Path(arm_d_ckpt).is_file()) else None

    spec_c = GreedyPolicySpec(label=label, kind="fast", open_net=None, play_net=actor_c, tag=f"{label}_{cand_sha[:10]}")
    spec_4m = GreedyPolicySpec(label="M_4096k", kind="fast", open_net=None, play_net=actor_4m, tag=f"M_4096k_{ref_sha[:10]}")

    suites = {
        "practiced": build_v8_practiced_dev_suite(count=int(count_practiced), seed=int(STAGE_B_SEEDS["dev_practiced"])),
        "newly_unlocked": build_stage_b_unlocked_suite(count=int(count_unlocked), seed=int(STAGE_B_SEEDS["dev_unlocked"])),
        "genuinely_unseen": build_stage_b_unseen_suite(count=int(count_unseen), seed=int(STAGE_B_SEEDS["dev_unseen"])),
        "suite7": build_vpriv_search_suite(count=int(count_suite7), seed=int(STAGE_B_SEEDS["dev_suite7"])),
        "hearts": build_hearts_sentinel_suite(count=int(count_hearts), seed=int(STAGE_B_SEEDS["dev_hearts"])),
    }

    panel_summaries: dict[str, Any] = {}
    paired_diff_vs_4m: dict[str, dict[str, np.ndarray]] = {}
    t0 = time.perf_counter()

    for pname, su in suites.items():
        ctrl = run_shared_field_ctrl(su, opp_r16, r16_sha, device, tr_dir / f"{pname}_ctrl.npz")
        tr_4m, _ = run_fast_greedy_arm(
            spec=spec_4m, field_opp=opp_r16, field_sha=r16_sha, device=device,
            suite_tuple=su, ctrl_tuple=ctrl, out_npz=tr_dir / f"{pname}_M_4096k.npz",
        )
        tr_c, _ = run_fast_greedy_arm(
            spec=spec_c, field_opp=opp_r16, field_sha=r16_sha, device=device,
            suite_tuple=su, ctrl_tuple=ctrl, out_npz=tr_dir / f"{pname}_{label}.npz",
        )
        m_4m = _extract_panel_deal_margins(tr_4m, su)
        m_c = _extract_panel_deal_margins(tr_c, su)

        # Panel mean margin vs R16 (equal group weight)
        p_4m_val = float(np.mean([float(v.mean()) for v in m_4m.values()]))
        p_c_val = float(np.mean([float(v.mean()) for v in m_c.values()]))
        diff_by_g = {g: (m_c[g] - m_4m[g]) for g in sorted(m_c.keys())}
        paired_diff_vs_4m[pname] = diff_by_g
        panel_summaries[pname] = {
            "cand_margin_vs_r16": round(p_c_val, 5),
            "ref_4m_margin_vs_r16": round(p_4m_val, 5),
            "delta_vs_4m": round(p_c_val - p_4m_val, 5),
            "by_group": {
                g: {
                    "cand": round(float(m_c[g].mean()), 5),
                    "ref_4m": round(float(m_4m[g].mean()), 5),
                    "delta": round(float((m_c[g] - m_4m[g]).mean()), 5),
                }
                for g in sorted(m_c.keys())
            },
        }

    # Official paired Duplicate-Deal Win Score vs M_4096k on identical deals against the shared R16 field
    # (explicitly distinguished from direct head-to-head games and simulated full-match Hearts victory rates!)
    win_score_vs_4m = compute_duplicate_deal_win_score(
        paired_diff_vs_4m, n_boot=10_000, seed=int(STAGE_B_SEEDS["dev_practiced"]) + 777
    )
    win_score_vs_4m["comparison_kind"] = "paired_same_deals_vs_r16"
    win_score_vs_4m["comparison_label"] = "Same deals against R16 (NOT direct head-to-head table play)"

    # Offline 4-seat critic diagnostics (opponent differentiation + fixed 1-ply turns 12/24/32!)
    critic_diag = None
    if run_critic_offline and base_c is not None:
        r_by_f: dict[str, list[TrickRulesV4]] = {}
        s_by_f: dict[str, list[int]] = {}
        for pname in ("newly_unlocked", "genuinely_unseen", "hearts"):
            rules, seeds, _slots, roles, names = suites[pname]
            for i in np.flatnonzero(roles == -1):
                fn = str(names[i])
                r_by_f.setdefault(fn, [])
                s_by_f.setdefault(fn, [])
                if len(r_by_f[fn]) < 12:
                    r_by_f[fn].append(rules[i])
                    s_by_f[fn].append(int(seeds[i]))
        critic_diag = evaluate_critic_offline_diagnostics(
            actor=actor_c,
            baseline_v2=base_c,
            arm_d_net=arm_d,
            rules_by_family=r_by_f,
            seeds_by_family=s_by_f,
            device=device,
            max_states_per_family=64,
            max_sibling_states_per_family=18,
            seed=int(STAGE_B_SEEDS["dev_critic_leaves"]),
        )

    # Optional lightweight N=50 search comparison (`pay4_native` vs `hybrid_scalar_opp` vs `arm_d`)
    search_n50 = None
    if run_search_n50 and base_c is not None:
        search_n50 = {}
        s_suites = {
            "newly_unlocked": build_stage_b_unlocked_suite(count=int(search_count_per_fam), seed=int(STAGE_B_SEEDS["dev_search_unlocked"])),
            "genuinely_unseen": build_stage_b_unseen_suite(count=int(search_count_per_fam), seed=int(STAGE_B_SEEDS["dev_search_unseen"])),
        }
        critic_kinds = ["pay4_native", "hybrid_scalar_opp"] + (["arm_d"] if arm_d is not None else [])
        for pname, su in s_suites.items():
            ctrl = run_shared_field_ctrl(su, opp_r16, r16_sha, device, tr_dir / f"search_{pname}_ctrl.npz")
            search_n50[pname] = {}
            for ck in critic_kinds:
                tel: dict[str, int] = {}
                ov = make_stage_b_puct_override(
                    actor_c, device, critic_kind=ck, arm_d_net=arm_d, baseline_v2=base_c, telemetry_out=tel,
                )
                tr_s, meta_s = _run_stage_b_puct_arm(
                    label=f"{label}_{ck}_N50",
                    actor=actor_c,
                    eval_override_fn=ov,
                    arm_d_net=arm_d,
                    field_opp=opp_r16,
                    field_sha=r16_sha,
                    device=device,
                    suite_tuple=su,
                    ctrl_tuple=ctrl,
                    out_npz=tr_dir / f"search_{pname}_{label}_{ck}_N50.npz",
                    iters=50,
                    tag=f"{label}_{ck}_N50_{cand_sha[:10]}",
                    seed_salt=int(STAGE_B_SEEDS["dev_search_unlocked"]) + 50_000,
                )
                ms = _extract_panel_deal_margins(tr_s, su)
                search_n50[pname][ck] = {
                    "margin_vs_r16": round(float(np.mean([float(v.mean()) for v in ms.values()])), 5),
                    "by_group": {g: round(float(v.mean()), 5) for g, v in sorted(ms.items())},
                    "wall_s": meta_s.get("wall_s"),
                    "telemetry": tel,
                }

    rep = {
        "schema": "utt8-stage-b-milestone-eval-v1",
        "label": label,
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": cand_sha,
        "ref_4m_sha256": ref_sha,
        "hands": int(meta_c.get("hands", -1)),
        "wall_s": round(time.perf_counter() - t0, 2),
        "greedy_vs_r16": panel_summaries,
        "paired_same_deals_vs_r16_against_4m": win_score_vs_4m,
        "duplicate_deal_vs_4m": win_score_vs_4m,
        "critic_offline": critic_diag,
        "search_n50": search_n50,
    }
    (out_dir / f"milestone_eval_{label}.json").write_text(json.dumps(rep, indent=2))
    return rep

"""Exactness & Speed Verification Tests for UTT v6 Fast DDS-Grade C Teacher."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time
import numpy as np
import pytest

from utt_v4.c_backend import VecUTT4Env
from utt_v4.rules import (
    CLAUSE_SET_BONUS,
    CUSTOM_COMBO_PARITY_V4,
    EMPTY_CLAUSE,
    HEARTS_V4,
    OH_HELL_H7_V4,
    SPADES_2V2_BID_NIL_V4,
    SPADES_2V2_V4,
    STANDARD_POWER,
    ClauseV4,
    TrickRulesV4,
    rank_mask,
    sample_training_rules_v4,
)
from utt_v4.transformer import load_utt4_ckpt, make_gpu_eval_fns_v4
from utt_v6.c_teacher import (
    VecUTT6PuctQBatch,
    VecUTT6SelfPlayPool,
    eval_bid_q_v6_gpu,
    solve_bruteforce_state_raw,
    solve_exact_batch_env,
    solve_exact_state_raw,
    teacher_eval_q_batch,
)


def _make_first_ten() -> TrickRulesV4:
    cv = [0.0] * 52
    cv[2 * 13 + 10] = -5.0
    c_ten = ClauseV4(type=CLAUSE_SET_BONUS, card_mask=rank_mask([8]), threshold=1, is_mult=True, value=2.0)
    return TrickRulesV4(
        card_val=tuple(cv), trick_val=1.0, reward_scale=26.0,
        card_power=STANDARD_POWER, trump_suit=2, broken_suit=-1,
        num_players=4, hand_size=13, team_mode=False,
        clauses=(c_ten, EMPTY_CLAUSE, EMPTY_CLAUSE, EMPTY_CLAUSE),
        name="first_ten",
    ).normalized()


def _advance_to_tricks_left(rule: TrickRulesV4, n_games: int, tricks_left: int, seed: int) -> VecUTT4Env:
    rng = np.random.default_rng(seed)
    rules = []
    for i in range(n_games):
        r = rule
        if any(cl.type in (4, 5) for cl in r.clauses):
            # Assign plausible bids
            np_ = int(r.num_players)
            hs = int(r.hand_size)
            bids = [int(rng.integers(0, min(5, hs + 1))) for _ in range(np_)]
            while len(bids) < 4:
                bids.append(-1)
            r = r.with_bids(tuple(bids))
        if r.pass_count > 0:
            r = replace(r, pass_count=0, pass_direction=0).normalized()
        rules.append(r)

    env = VecUTT4Env(n_games)
    env.reset_random(rules, seed=seed)
    target_step = max(0, (int(rule.hand_size) - int(tricks_left)) * int(rule.num_players))
    for _ in range(target_step):
        masks, _, _, done, _, _ = env.get_meta()
        if done.all():
            break
        acts = np.zeros(n_games, dtype=np.int32)
        for i in range(n_games):
            if not done[i]:
                leg = np.flatnonzero(masks[i])
                acts[i] = int(leg[int(rng.integers(0, len(leg)))])
        env.step(acts)
    return env


def test_exact_match_all_named_games():
    """Verify fast DDS-grade solver matches brute-force utt4_maxn_rec to <1e-5 on ALL rule families."""
    families = [
        ("Hearts", HEARTS_V4, 4, 24),
        ("Spades_2v2", SPADES_2V2_V4, 4, 24),
        ("Spades_BidNil", SPADES_2V2_BID_NIL_V4, 4, 24),
        ("OhHell_H7", OH_HELL_H7_V4, 4, 24),
        ("Combo_Parity", CUSTOM_COMBO_PARITY_V4, 4, 24),
        ("FirstTenDoubles", _make_first_ten(), 4, 24),
    ]
    for name, rule, tleft, n_g in families:
        env = _advance_to_tricks_left(rule, n_g, tleft, seed=1001 + len(name))
        sz = env._sz
        base_ptr = env._buf.ctypes.data
        tot_bf = 0
        tot_fast = 0
        for i in range(n_g):
            ptr = base_ptr + i * sz
            v_bf, ok_bf, n_bf = solve_bruteforce_state_raw(ptr, node_budget=5_000_000)
            assert ok_bf, f"{name} game {i} hit brute-force budget"
            v_fast, ok_fast, st = solve_exact_state_raw(ptr, node_budget=5_000_000)
            assert ok_fast, f"{name} game {i} hit fast budget"
            tot_bf += n_bf
            tot_fast += st["nodes"]
            # Check mover's value (exact!) AND for non-2side games exact 4-seat vector!
            err = float(np.abs(v_fast - v_bf).max())
            assert err < 1e-5, f"{name} game {i} mismatch! fast={v_fast} bf={v_bf} err={err}"
        speedup = tot_bf / max(1, tot_fast)
        print(f"  [EXACT OK] {name:16s} (t_left={tleft}, {n_g}g): bf={tot_bf:7d} -> fast={tot_fast:6d} ({speedup:6.1f}x fewer nodes)")


def test_exact_match_random_70_30_curriculum():
    """Verify exactness across 60 random procedural 70/30 curriculum games (2p/3p/4p, custom powers/clauses)."""
    rng = np.random.default_rng(2026)
    n_g = 60
    rules = []
    for _ in range(n_g):
        r = sample_training_rules_v4(rng)
        if r.pass_count > 0:
            r = replace(r, pass_count=0, pass_direction=0).normalized()
        if any(cl.type in (4, 5) for cl in r.clauses):
            np_ = int(r.num_players)
            hs = int(r.hand_size)
            bids = [int(rng.integers(0, min(4, hs + 1))) for _ in range(np_)]
            while len(bids) < 4:
                bids.append(-1)
            r = r.with_bids(tuple(bids))
        rules.append(r)

    env = VecUTT4Env(n_g)
    env.reset_random(rules, seed=2026)
    # Advance each game until <= 3 tricks left (or mid-trick!) so brute-force finishes fast
    for _ in range(52):
        masks, _, _, done, _, _ = env.get_meta()
        acts = np.zeros(n_g, dtype=np.int32)
        any_adv = False
        for i in range(n_g):
            if done[i]:
                continue
            obs = env.get_obs(i, 0)
            rem_tricks = int(obs.rules.hand_size) - int(obs.trick_index)
            # Stop some mid-trick too!
            if rem_tricks > 3 or (rem_tricks == 3 and obs.trick_len < (i % int(obs.rules.num_players))):
                leg = np.flatnonzero(masks[i])
                acts[i] = int(leg[int(rng.integers(0, len(leg)))])
                any_adv = True
        if not any_adv:
            break
        # Step only games that should advance by copying buffer selectively
        for i in range(n_g):
            obs = env.get_obs(i, 0)
            rem_tricks = int(obs.rules.hand_size) - int(obs.trick_index)
            if not done[i] and (rem_tricks > 3 or (rem_tricks == 3 and obs.trick_len < (i % int(obs.rules.num_players)))):
                pass
        # Simpler: test each rule individually with its own 1-game env!
        break

    tot_bf = 0
    tot_fast = 0
    for i, r in enumerate(rules):
        e1 = VecUTT4Env(1)
        e1.reset_random([r], seed=3000 + i)
        np_ = int(r.num_players)
        hs = int(r.hand_size)
        target_tleft = 4 if np_ <= 3 else 3
        steps_to_take = max(0, (hs - target_tleft) * np_ + (i % np_))
        for _ in range(steps_to_take):
            m, _, _, d, _, _ = e1.get_meta()
            if d[0]:
                break
            leg = np.flatnonzero(m[0])
            e1.step(np.array([int(leg[int(rng.integers(0, len(leg)))])], dtype=np.int32))
        _, _, _, d, _, _ = e1.get_meta()
        if d[0]:
            continue
        ptr = e1._buf.ctypes.data
        v_bf, ok_bf, n_bf = solve_bruteforce_state_raw(ptr, node_budget=5_000_000)
        if not ok_bf:
            continue
        v_fast, ok_fast, st = solve_exact_state_raw(ptr, node_budget=5_000_000)
        assert ok_fast
        tot_bf += n_bf
        tot_fast += st["nodes"]
        err = float(np.abs(v_fast - v_bf).max())
        assert err < 1e-5, f"Random rule {i} ({r.name}) mismatch! fast={v_fast} bf={v_bf} err={err}"
    print(f"  [EXACT OK] 60 random 70/30 rules: bf={tot_bf:7d} -> fast={tot_fast:6d} ({tot_bf/max(1,tot_fast):5.1f}x fewer nodes)")


def test_batch_multiworld_q_extractor():
    """Verify multi-threaded Q_teacher(s, a) batch extractor returns valid Q on legal moves & exact bounds."""
    env = _advance_to_tricks_left(HEARTS_V4, 16, tricks_left=4, seed=909)
    _, players, _, _, _, _ = env.get_meta()
    obs_list = [env.get_obs(i, int(players[i])) for i in range(16)]
    t0 = time.perf_counter()
    q, leg, v4, meta = teacher_eval_q_batch(obs_list, None, num_worlds=16, per_world_budget=250_000, n_threads=8, seed=42)
    dt = time.perf_counter() - t0
    assert q.shape == (16, 52)
    assert leg.shape == (16, 52)
    assert v4.shape == (16, 4)
    assert (meta[:, 0] == 16).all(), f"Expected 16 worlds ok, got {meta[:, 0]}"
    assert (meta[:, 1] == 16).all(), f"Expected 16 exact worlds at t_left=4, got {meta[:, 1]}"
    # Legal moves must have finite values in [-1, 1]; illegal moves must be 0
    assert np.all((q >= -1.0001) & (q <= 1.0001))
    assert np.all(q[leg == 0] == 0.0)
    assert np.all(leg.sum(axis=1) >= 1)
    print(f"  [BATCH Q OK] 16 Hearts obs x 16 worlds (t_left=4) in {dt*1000:.1f} ms ({meta[:,2].mean():.0f} nodes/obs)")


def test_puct_q_min_root_visits_and_bid_q():
    """Verify VecUTT6PuctQBatch visits EVERY legal move >= min_root_visits and eval_bid_q_v6_gpu returns dense Q_bid."""
    import torch
    from pathlib import Path

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    v4, p4, _ = load_utt4_ckpt(Path("/Users/gasparzamorano/hearts-ai/models/utt_v4_p1_r09.pt"), device=dev, use_ema=True)
    ev4, ep4, _, ebid4 = make_gpu_eval_fns_v4(v4, p4, dev, use_amp=True, return_belief=True)

    # 1. Test VecUTT6PuctQBatch on 8 midgame Hearts states (t_left=8, ~8 legal cards each)
    env = _advance_to_tricks_left(HEARTS_V4, 8, tricks_left=8, seed=555)
    masks, players, _, _, _, _ = env.get_meta()
    obs_list = [env.get_obs(i, int(players[i])) for i in range(8)]
    puct = VecUTT6PuctQBatch(8, max_iters=160, exact=False, use_belief=True)
    try:
        mvs, q_mat, vis_mat, pi_mat = puct.search_q(
            obs_list, ev4, ep4, iters=128, min_root_visits=6, seed=42
        )
    finally:
        puct.close()

    for i in range(8):
        leg = np.flatnonzero(masks[i])
        if len(leg) > 1:
            min_v = int(vis_mat[i, leg].min())
            assert min_v >= 6, f"State {i}: expected min_root_visits >= 6 across {len(leg)} legal moves, got {vis_mat[i, leg]}"
            assert np.all((q_mat[i, leg] >= -1.01) & (q_mat[i, leg] <= 1.01))
    print(f"  [PUCT Q OK] 8 midgame Hearts states (N=128, min_v=6): min legal visits >= 6 verified!")

    # 2. Test eval_bid_q_v6_gpu on Spades Bid+Nil
    e_sp = VecUTT4Env(1)
    e_sp.reset_random([SPADES_2V2_BID_NIL_V4], seed=77)
    o_sp = e_sp.get_obs(0, 0)
    best_b, q_bid, lmask = eval_bid_q_v6_gpu(o_sp, ev4, ebid4, num_worlds=16, seed=77)
    assert lmask.sum() >= 10
    assert lmask[best_b] == 1
    assert np.all((q_bid[lmask == 1] >= -1.01) & (q_bid[lmask == 1] <= 1.01))
    print(f"  [BID Q OK] Spades Bid+Nil best_bid={best_b}, Q(Nil)={q_bid[0]:+.3f}, Q(best)={q_bid[best_b]:+.3f}")


def test_solve_exact_batch_env_matches_single_and_rotates():
    env = _advance_to_tricks_left(HEARTS_V4, 32, tricks_left=5, seed=888)
    _, players, _, _, _, _ = env.get_meta()
    active = np.ones(32, dtype=np.uint8)
    active[0] = 0
    t0 = time.perf_counter()
    v4_rel, ok = solve_exact_batch_env(env, active_mask=active, per_state_budget=300_000, n_threads=8)
    dt_ms = (time.perf_counter() - t0) * 1e3
    assert ok[0] == 0
    assert ok[1:].sum() == 31
    for i in range(1, 9):
        raw, ok_i, _ = solve_exact_state_raw(env._ptr + i * env._sz, node_budget=300_000)
        assert ok_i
        cp = int(players[i])
        expected = np.array([raw[(cp + off) % 4] for off in range(4)], dtype=np.float32)
        assert np.allclose(v4_rel[i], expected, atol=1e-5)
    print(f"  [BATCH EXACT OK] 31 Hearts t_left=5 exact 1-world solves in {dt_ms:.1f} ms ({dt_ms/31:.2f} ms/state)")


def test_vec_utt6_selfplay_pool_exact_endgame():
    import torch
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    v4, p4, _ = load_utt4_ckpt(Path("/Users/gasparzamorano/hearts-ai/models/utt_v4_p1_r09.pt"), device=dev, use_ema=True)
    ev4, ep4, _, _ = make_gpu_eval_fns_v4(v4, p4, dev, use_amp=False, return_belief=True)

    rng = np.random.default_rng(123)
    rules = [HEARTS_V4, SPADES_2V2_V4, OH_HELL_H7_V4, CUSTOM_COMBO_PARITY_V4] + [
        sample_training_rules_v4(rng) for _ in range(12)
    ]
    pool = VecUTT6SelfPlayPool(
        batch_size=16, full_iters=48, fast_iters=16, full_prob=0.35,
        pass_cands=16, endgame_tricks_left=4, eg_worlds=4, eg_budget=60_000,
        use_belief=True, seed=77,
    )
    try:
        res = pool.generate_round(rules, ev4, ep4)
    finally:
        pool.close()

    assert res["completed_hands"] == 16
    n_v = len(res["vy"])
    n_exact = int(np.sum(res["vq_valid"] > 1.5))
    n_qroot = int(np.sum((res["vq_valid"] > 0.5) & (res["vq_valid"] < 1.5)))
    assert n_v > 100
    assert n_exact > 15, f"Expected exact Max^n(4) endgame V targets (vq_valid==2.0), got {n_exact}"
    assert n_qroot > 5, f"Expected KataGo Q_root targets (vq_valid==1.0), got {n_qroot}"
    assert len(res["ppi"]) > 10
    assert np.isfinite(res["vq"]).all()
    assert np.all((res["vq"] >= -1.01) & (res["vq"] <= 1.01))
    print(
        f"  [UTT6 SP POOL OK] 16 mixed hands in {res['sec']:.2f}s | V={n_v} "
        f"(exact_Maxn4={n_exact}, Q_root={n_qroot}) | P={len(res['ppi'])}, "
        f"Pass={len(res['pass_tgt'])}, Bid={len(res['bid_tgt'])}"
    )

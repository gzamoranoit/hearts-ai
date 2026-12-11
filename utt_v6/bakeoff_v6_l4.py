"""UTT v6 Single-Pass 1,000,000-State Colab L4 Architecture & Scaling Bake-Off.

Compares 4 genuinely distinct, strictly suit/rank-power equivariant 51-bin HL-Gauss V architectures
on the EXACT SAME 1,000,000 unique single-pass states (~45k-50k hands from 70/30 UTT v4 curriculum,
with exact parallel C Max^n(5) 1-world endgame targets + fast P1_R09 midgame rollouts + 26-dim vaux):

  1. baseline_3m_tf :  3.28M Transformer (UTT v4 P1_R09 size control + 51-bin + Same-Past-Trick edge)
  2. scaled_14m_tf  : 14.12M Transformer (d=384, L=8, h=8, ffn=768, 4.3x scaled)
  3. hypernnue      : 14.37M Rule Hypernetwork -> Fast Equivariant Specialist NNUE (bit-exact rule caching!)
  4. deepsets_film  : 13.13M Attention-Free Equivariant DeepSets-FiLM (zero 61x61 attention matrices!)

Single epoch (1,000,000 never-repeated states in ~3.56 GB float16 RAM) eliminates overfitting confounders
completely, measures scaling curves at 100k/250k/500k/750k/1000k states on 5 held-out games (including
100% zero-shot First Ten Doubles), benchmarks L4 MCTS inference latency (bs=64/256/512), and saves the
winning Round-0 V checkpoint for iterative C_MCTS + Max^n(5) self-play!
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utt_v4.c_backend import (
    TrickRulesV4C,
    UTT4_CL_DIM,
    UTT4_MAX_CLAUSES,
    UTT4_VC_DIM,
    UTT4_VG_DIM,
    UTT4_VS_DIM,
    VecUTT4Env,
)
from utt_v4.rules import (
    CLAUSE_CONTRACT_EXACT,
    CLAUSE_CONTRACT_MIN,
    CLAUSE_SET_BONUS,
    CLAUSE_TRICK_PARITY,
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
from utt_v4.transformer import ModelEMA, load_utt4_ckpt
from utt_v5.model import hl_gauss_target_v5
from utt_v5.train_utt_v5_ptie import compute_vaux_from_end, sample_plackett_luce_np
from utt_v6.archs import (
    ALL_CONTENDERS,
    HyperNNUEContender,
    HyperTransformerVContender,
    build_v6_contender,
)
from utt_v6.c_teacher import solve_exact_batch_env


def make_first_ten_doubles_v4() -> TrickRulesV4:
    """100% unseen zero-shot benchmark rule: First Ten Doubles + Q_spades=-5 + trump=Spades."""
    cv = [0.0] * 52
    cv[2 * 13 + 10] = -5.0
    c_ten = ClauseV4(type=CLAUSE_SET_BONUS, card_mask=rank_mask([8]), threshold=1, is_mult=True, value=2.0)
    return TrickRulesV4(
        card_val=tuple(cv),
        trick_val=1.0,
        reward_scale=26.0,
        card_power=STANDARD_POWER,
        trump_suit=2,
        broken_suit=-1,
        num_players=4,
        hand_size=13,
        team_mode=False,
        clauses=(c_ten, EMPTY_CLAUSE, EMPTY_CLAUSE, EMPTY_CLAUSE),
        name="first_ten_doubles",
    ).normalized()


EVAL_GAMES: tuple[tuple[str, TrickRulesV4], ...] = (
    ("Hearts", HEARTS_V4),
    ("Spades_2v2", SPADES_2V2_V4),
    ("Spades_BidNil", SPADES_2V2_BID_NIL_V4),
    ("OhHell_H7", OH_HELL_H7_V4),
    ("Combo_Parity", CUSTOM_COMBO_PARITY_V4),
    ("FirstTenDoubles_ZS", make_first_ten_doubles_v4()),
)


def _select_device(requested: str = "auto") -> tuple[torch.device, bool, torch.dtype]:
    req = requested.strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(req)

    if dev.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return dev, True, amp_dtype
    return dev, False, torch.float32


@torch.no_grad()
def _p_forward_play(
    p_net: nn.Module,
    pc: np.ndarray,
    ps: np.ndarray,
    pg: np.ndarray,
    pcl: np.ndarray,
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    bs: int = 1024,
) -> np.ndarray:
    n = len(pc)
    out = np.empty((n, 52), dtype=np.float32)
    for s in range(0, n, bs):
        e = min(n, s + bs)
        xc = torch.from_numpy(pc[s:e]).to(dev, non_blocking=True)
        xs = torch.from_numpy(ps[s:e]).to(dev, non_blocking=True)
        xg = torch.from_numpy(pg[s:e]).to(dev, non_blocking=True)
        xcl = torch.from_numpy(pcl[s:e]).to(dev, non_blocking=True)
        if use_amp:
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                al, _, _, _ = p_net(xc, xs, xg, xcl)
        else:
            al, _, _, _ = p_net(xc, xs, xg, xcl)
        out[s:e] = al.float().cpu().numpy()
    return out


@torch.no_grad()
def _p_forward_pass(
    p_net: nn.Module,
    pc: np.ndarray,
    ps: np.ndarray,
    pg: np.ndarray,
    pcl: np.ndarray,
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> np.ndarray:
    xc = torch.from_numpy(pc).to(dev, non_blocking=True)
    xs = torch.from_numpy(ps).to(dev, non_blocking=True)
    xg = torch.from_numpy(pg).to(dev, non_blocking=True)
    xcl = torch.from_numpy(pcl).to(dev, non_blocking=True)
    if use_amp:
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
            _, pl, _, _ = p_net(xc, xs, xg, xcl)
    else:
        _, pl, _, _ = p_net(xc, xs, xg, xcl)
    return pl.float().cpu().numpy()


@torch.no_grad()
def _p_forward_bid(
    p_net: nn.Module,
    pc: np.ndarray,
    ps: np.ndarray,
    pg: np.ndarray,
    pcl: np.ndarray,
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> np.ndarray:
    xc = torch.from_numpy(pc).to(dev, non_blocking=True)
    xs = torch.from_numpy(ps).to(dev, non_blocking=True)
    xg = torch.from_numpy(pg).to(dev, non_blocking=True)
    xcl = torch.from_numpy(pcl).to(dev, non_blocking=True)
    if use_amp:
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
            _, _, bl, _ = p_net(xc, xs, xg, xcl)
    else:
        _, _, bl, _ = p_net(xc, xs, xg, xcl)
    return bl.float().cpu().numpy()


def _run_batched_hands_for_v(
    rules_list: list[TrickRulesV4],
    p_net: nn.Module,
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    rng: np.random.Generator,
    *,
    play_temp: float = 0.25,
    pass_temp: float = 0.25,
    bid_temp: float = 0.25,
    exact_endgame: bool = True,
    exact_budget: int = 120_000,
    n_threads: int = 8,
    subsample_mid_trick: bool = True,
) -> dict[str, Any]:
    """Roll out a batch of hands with P1_R09 and extract (vc, vs, vg, vcl, y_v, vm, va, is_exact, t_left)."""
    m = len(rules_list)
    env = VecUTT4Env(m)
    env.reset_random(rules_list, seed=int(rng.integers(1, 2**31 - 1)))
    state_sz = env._sz

    # ---- 1. Passing Phase (if any hand has pass_count > 0 and pass_direction != 0) ----
    pass_groups: dict[tuple[int, int], list[int]] = {}
    for i, r in enumerate(rules_list):
        if int(r.pass_count) > 0 and int(r.pass_direction) != 0:
            pass_groups.setdefault((int(r.pass_count), int(r.num_players)), []).append(i)
    for (kp, _), idxs in pass_groups.items():
        ep = VecUTT4Env(len(idxs))
        for pos, i in enumerate(idxs):
            ep._buf[pos * state_sz : (pos + 1) * state_sz] = env._buf[i * state_sz : (i + 1) * state_sz]
        pass_queues: dict[tuple[int, int], list[int]] = {}
        while True:
            masks, players, phases, _, _, _ = ep.get_meta()
            if not (phases == 1).any():
                break
            need_pos = [pos for pos in range(len(idxs)) if phases[pos] == 1 and (pos, int(players[pos])) not in pass_queues]
            if need_pos:
                pc, ps, pg, pcl, pm, _ = ep.encode_p()
                pl = _p_forward_pass(p_net, pc[need_pos], ps[need_pos], pg[need_pos], pcl[need_pos], dev, use_amp, amp_dtype)
                for j, pos in enumerate(need_pos):
                    chosen, _ = sample_plackett_luce_np(pl[j], pm[pos], kp, pass_temp, rng)
                    pass_queues[(pos, int(players[pos]))] = list(chosen)
            acts = np.zeros(len(idxs), dtype=np.int32)
            for pos in range(len(idxs)):
                if phases[pos] == 1:
                    acts[pos] = pass_queues[(pos, int(players[pos]))].pop(0)
            ep.step(acts)
        for pos, i in enumerate(idxs):
            env._buf[i * state_sz : (i + 1) * state_sz] = ep._buf[pos * state_sz : (pos + 1) * state_sz]

    # ---- 2. Sequential Bidding Phase (if any hand has contract clause) ----
    need_bid = [
        i for i in range(m)
        if any(cl.type in (CLAUSE_CONTRACT_EXACT, CLAUSE_CONTRACT_MIN) for cl in rules_list[i].clauses)
    ]
    if need_bid:
        _, play_leaders, _, _, _, _ = env.get_meta()
        post_hands: dict[int, list[list[int]]] = {}
        for i in need_bid:
            np_i = int(rules_list[i].num_players)
            post_hands[i] = [[c for c in range(52) if (int(env.get_obs(i, s).my_hand) >> c) & 1] for s in range(np_i)]
        bids_mat = [[-1, -1, -1, -1] for _ in range(m)]
        inv_tb = 1.0 / max(1e-6, float(bid_temp))
        for b_seat in range(4):
            active_b = [i for i in need_bid if b_seat < int(rules_list[i].num_players)]
            if not active_b:
                continue
            e_tmp = VecUTT4Env(len(active_b))
            rot_deals, rot_rules = [], []
            for i in active_b:
                r = rules_list[i]
                np_i = int(r.num_players)
                rd_i = [post_hands[i][(b_seat + off) % np_i] for off in range(np_i)]
                rb_i = tuple(bids_mat[i][(b_seat + off) % np_i] if off < np_i else -1 for off in range(4))
                rot_deals.append(rd_i)
                rot_rules.append(
                    replace(r, pass_count=0, pass_direction=0, forced_opening_card=-1, bids=rb_i).normalized()
                )
            e_tmp.reset_from_hands(rot_rules, rot_deals, starters=[0] * len(active_b))
            pc_b, ps_b, pg_b, pcl_b, _, _ = e_tmp.encode_p()
            for pos, i in enumerate(active_b):
                np_i = int(rules_list[i].num_players)
                cp_rel = (int(play_leaders[i]) - b_seat) % np_i
                pg_b[pos, 59:63] = 0.0
                pg_b[pos, 59 + cp_rel] = 1.0
            bl = _p_forward_bid(p_net, pc_b, ps_b, pg_b, pcl_b, dev, use_amp, amp_dtype)
            for pos, i in enumerate(active_b):
                r = rules_list[i]
                hs_i, np_i = int(r.hand_size), int(r.num_players)
                prev_sum = sum(bids_mat[i][:b_seat])
                leg_b = [
                    b_val for b_val in range(hs_i + 1)
                    if not (r.screw_dealer and b_seat == np_i - 1 and (prev_sum + b_val == hs_i))
                ]
                z = bl[pos, leg_b].astype(np.float64) * inv_tb
                z -= z.max()
                p = np.exp(z)
                p /= p.sum()
                bids_mat[i][b_seat] = int(leg_b[int(rng.choice(len(leg_b), p=p))])
        for i in need_bid:
            rc_view = TrickRulesV4C.from_buffer(env._buf, i * state_sz)
            for s_idx in range(4):
                rc_view.bids[s_idx] = int(bids_mat[i][s_idx])
            rules_list[i] = replace(rules_list[i], bids=tuple(bids_mat[i])).normalized()

    # Precompute per-hand exact max tricks threshold (5 for standard games, 4 for multi-clause/combo)
    max_t_exact = np.empty(m, dtype=np.int32)
    hand_sizes = np.empty(m, dtype=np.int32)
    num_players = np.empty(m, dtype=np.int32)
    for i, r in enumerate(rules_list):
        hand_sizes[i] = int(r.hand_size)
        num_players[i] = int(r.num_players)
        n_act_cl = sum(1 for cl in r.clauses if cl.type != 0)
        has_cp = any(cl.type in (CLAUSE_SET_BONUS, CLAUSE_TRICK_PARITY) for cl in r.clauses)
        max_t_exact[i] = 4 if (has_cp or n_act_cl >= 2) else 5

    # ---- 3. Play Phase ----
    per_hand_recs: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray | None, int]]] = [
        [] for _ in range(m)
    ]
    inv_tp = 1.0 / max(1e-6, float(play_temp))
    ply = 0

    while True:
        masks, players, _, done, _, _ = env.get_meta()
        if done.all():
            break
        active_i = np.flatnonzero(done == 0)
        pc, ps, pg, pcl, _, _ = env.encode_p()
        vc, vs, vg, vcl = env.encode_v()

        # Decide which active hands to record on this ply:
        # Always record trick-lead states (trick_len == 0), plus ~1/3 of mid-trick states -> ~2 states/trick!
        is_lead = vg[:, 32] < 1e-4
        if subsample_mid_trick:
            mid_keep = rng.random(m) < 0.34
            keep_mask = (done == 0) & (is_lead | mid_keep)
        else:
            keep_mask = done == 0

        # Compute exact tricks_left for each hand
        t_idx = np.where(hand_sizes > 1, np.rint(vg[:, 31] * (hand_sizes - 1)).astype(np.int32), 0)
        t_left = np.maximum(1, hand_sizes - t_idx)

        # Solve exact 1-world Max^n(5) in parallel C threads on kept endgame lead states!
        exact_v4: np.ndarray | None = None
        exact_ok: np.ndarray | None = None
        if exact_endgame:
            solve_mask = (keep_mask & is_lead & (t_left <= max_t_exact)).astype(np.uint8)
            if solve_mask.any():
                exact_v4, exact_ok = solve_exact_batch_env(
                    env, active_mask=solve_mask, per_state_budget=exact_budget, n_threads=n_threads
                )

        kept_idxs = np.flatnonzero(keep_mask)
        for i in kept_idxs:
            ev_i = exact_v4[i].copy() if (exact_ok is not None and exact_ok[i] == 1) else None
            per_hand_recs[i].append((
                vc[i].astype(np.float16),
                vs[i].astype(np.float16),
                vg[i].astype(np.float16),
                vcl[i].astype(np.float16),
                int(players[i]),
                ev_i,
                int(t_left[i]),
            ))

        # Batched P1_R09 play step (vectorized Gumbel-max softmax sampling -> zero Python inner loop!)
        al = _p_forward_play(p_net, pc[active_i], ps[active_i], pg[active_i], pcl[active_i], dev, use_amp, amp_dtype)
        acts = np.zeros(m, dtype=np.int32)
        act_masks = masks[active_i] > 0
        u = rng.uniform(1e-7, 1.0 - 1e-7, size=al.shape)
        gumbel = -np.log(-np.log(u))
        scores = np.where(act_masks, al.astype(np.float64) * inv_tp + gumbel, -1e30)
        acts[active_i] = np.argmax(scores, axis=-1).astype(np.int32)
        env.step(acts)
        ply += 1

    # ---- 4. Assemble Targets (Exact Max^n(5) where solved, else rollout z) + 26-dim vaux ----
    _, _, _, _, moons, rew = env.get_meta()
    total_recs = sum(len(x) for x in per_hand_recs)
    out_vc = np.empty((total_recs, 52, UTT4_VC_DIM), dtype=np.float16)
    out_vs = np.empty((total_recs, 4, UTT4_VS_DIM), dtype=np.float16)
    out_vg = np.empty((total_recs, UTT4_VG_DIM), dtype=np.float16)
    out_vcl = np.empty((total_recs, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float16)
    out_yv = np.empty((total_recs, 4), dtype=np.float32)
    out_yz = np.empty((total_recs, 4), dtype=np.float32)
    out_vm = np.zeros((total_recs, 4), dtype=np.float32)
    out_va = np.empty((total_recs, 26), dtype=np.float16)
    out_ex = np.zeros(total_recs, dtype=np.uint8)
    out_tl = np.empty(total_recs, dtype=np.int16)

    cur = 0
    for i in range(m):
        recs = per_hand_recs[i]
        if not recs:
            continue
        r = rules_list[i]
        np_i = int(r.num_players)
        obs_end = env.get_obs(i, 0)
        moon_h = bool(int(moons[i]) >= 0)
        va_by_ref = [compute_vaux_from_end(r, obs_end, ref, moon_h).astype(np.float16) for ref in range(np_i)]
        rz = rew[i]
        for vc_i, vs_i, vg_i, vcl_i, ref, ev_i, tl_i in recs:
            out_vc[cur] = vc_i
            out_vs[cur] = vs_i
            out_vg[cur] = vg_i
            out_vcl[cur] = vcl_i
            z_rel = np.zeros(4, dtype=np.float32)
            for off in range(np_i):
                z_rel[off] = float(rz[(ref + off) % np_i])
                out_vm[cur, off] = 1.0
            out_yz[cur] = z_rel
            if ev_i is not None:
                out_yv[cur] = ev_i
                out_ex[cur] = 1
            else:
                out_yv[cur] = z_rel
            out_va[cur] = va_by_ref[ref]
            out_tl[cur] = tl_i
            cur += 1

    return {
        "vc": out_vc,
        "vs": out_vs,
        "vg": out_vg,
        "vcl": out_vcl,
        "y_v": out_yv,
        "y_z": out_yz,
        "vm": out_vm,
        "va": out_va,
        "is_exact": out_ex,
        "t_left": out_tl,
    }


def build_eval_suite(
    p_net: nn.Module,
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    hands_per_game: int,
    n_threads: int,
    seed: int = 990001,
) -> dict[str, dict[str, np.ndarray]]:
    """Generate fixed zero-leakage held-out evaluation sets across all 5 benchmark games."""
    rng = np.random.default_rng(seed)
    suite: dict[str, dict[str, np.ndarray]] = {}
    t0 = time.perf_counter()
    for gname, rule in EVAL_GAMES:
        rules_batch = [rule for _ in range(hands_per_game)]
        d = _run_batched_hands_for_v(
            rules_batch, p_net, dev, use_amp, amp_dtype, rng,
            play_temp=0.20, pass_temp=0.20, bid_temp=0.20,
            exact_endgame=True, exact_budget=200_000, n_threads=n_threads,
            subsample_mid_trick=True,
        )
        suite[gname] = d
    dt = time.perf_counter() - t0
    tot_n = sum(len(d["y_v"]) for d in suite.values())
    tot_ex = sum(int(d["is_exact"].sum()) for d in suite.values())
    print(
        f"[EVAL SUITE] Built {len(suite)} games x {hands_per_game} hands = {tot_n:,} states "
        f"({tot_ex:,} exact Max^n(5) endgames) in {dt:.1f}s",
        flush=True,
    )
    return suite


def generate_shared_dataset(
    target_states: int,
    batch_hands: int,
    p_net: nn.Module,
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    n_threads: int,
    seed: int = 202606,
) -> dict[str, np.ndarray]:
    """Pre-allocate compact float16 RAM buffer and fill with unique single-pass states."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    vc = np.empty((target_states, 52, UTT4_VC_DIM), dtype=np.float16)
    vs = np.empty((target_states, 4, UTT4_VS_DIM), dtype=np.float16)
    vg = np.empty((target_states, UTT4_VG_DIM), dtype=np.float16)
    vcl = np.empty((target_states, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float16)
    y_v = np.empty((target_states, 4), dtype=np.float32)
    vm = np.empty((target_states, 4), dtype=np.float32)
    va = np.empty((target_states, 26), dtype=np.float16)

    ram_gb = (
        vc.nbytes + vs.nbytes + vg.nbytes + vcl.nbytes + y_v.nbytes + vm.nbytes + va.nbytes
    ) / (1024**3)
    print(f"[DATA GEN] Pre-allocated {target_states:,} states buffer ({ram_gb:.2f} GB RAM)...", flush=True)

    filled = 0
    total_hands = 0
    total_exact = 0
    next_log = max(1, target_states // 5)

    while filled < target_states:
        rules_batch = [sample_training_rules_v4(rng) for _ in range(batch_hands)]
        d = _run_batched_hands_for_v(
            rules_batch, p_net, dev, use_amp, amp_dtype, rng,
            play_temp=0.25, pass_temp=0.25, bid_temp=0.25,
            exact_endgame=True, exact_budget=120_000, n_threads=n_threads,
            subsample_mid_trick=True,
        )
        n_new = len(d["y_v"])
        take = min(n_new, target_states - filled)
        vc[filled : filled + take] = d["vc"][:take]
        vs[filled : filled + take] = d["vs"][:take]
        vg[filled : filled + take] = d["vg"][:take]
        vcl[filled : filled + take] = d["vcl"][:take]
        y_v[filled : filled + take] = d["y_v"][:take]
        vm[filled : filled + take] = d["vm"][:take]
        va[filled : filled + take] = d["va"][:take]
        filled += take
        total_hands += batch_hands
        total_exact += int(d["is_exact"][:take].sum())

        if filled >= next_log or filled >= target_states:
            el = time.perf_counter() - t0
            rate = filled / max(el, 1e-6)
            print(
                f"  [DATA] {filled:>9,}/{target_states:,} states | {total_hands:>6,} hands | "
                f"exact={total_exact:>7,} ({100.0 * total_exact / max(filled, 1):.1f}%) | "
                f"{rate:,.0f} st/s | {el:.1f}s",
                flush=True,
            )
            next_log += max(1, target_states // 5)

    return {"vc": vc, "vs": vs, "vg": vg, "vcl": vcl, "y_v": y_v, "vm": vm, "va": va}


def _pearson_r_and_mse(pred: np.ndarray, tgt: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    m = mask > 0.5
    p = pred[m].astype(np.float64)
    y = tgt[m].astype(np.float64)
    if len(p) < 4:
        return 0.0, 0.0
    mse = float(np.mean((p - y) ** 2))
    p_c = p - p.mean()
    y_c = y - y.mean()
    denom = float(np.sqrt(np.sum(p_c * p_c) * np.sum(y_c * y_c)))
    r = float(np.sum(p_c * y_c) / denom) if denom > 1e-12 else 0.0
    return r, mse


@torch.no_grad()
def evaluate_v_model(
    model: nn.Module,
    eval_suite: dict[str, dict[str, np.ndarray]],
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    bs: int = 1024,
) -> dict[str, Any]:
    was_train = model.training
    model.eval()
    per_game: dict[str, dict[str, float]] = {}
    end_rs, mid_rs, end_mses, mid_mses = [], [], [], []

    for gname, d in eval_suite.items():
        n = len(d["y_v"])
        preds = np.empty((n, 4), dtype=np.float32)
        for s in range(0, n, bs):
            e = min(n, s + bs)
            xc = torch.from_numpy(d["vc"][s:e]).to(dev, dtype=torch.float32, non_blocking=True)
            xs = torch.from_numpy(d["vs"][s:e]).to(dev, dtype=torch.float32, non_blocking=True)
            xg = torch.from_numpy(d["vg"][s:e]).to(dev, dtype=torch.float32, non_blocking=True)
            xcl = torch.from_numpy(d["vcl"][s:e]).to(dev, dtype=torch.float32, non_blocking=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                    vp = model.forward_value_only(xc, xs, xg, xcl)
            else:
                vp = model.forward_value_only(xc, xs, xg, xcl)
            preds[s:e] = vp.float().cpu().numpy()

        # Exclude trivial 1- and 2-trick endgames from eval end_R so we measure true multi-trick tactical reading (t_left=3..5)!
        ex_idx = (d["is_exact"] == 1) & (d["t_left"] >= 3)
        mid_idx = d["t_left"] >= (4 if gname == "OhHell_H7" else 6)

        end_r, end_mse = _pearson_r_and_mse(preds[ex_idx], d["y_v"][ex_idx], d["vm"][ex_idx])
        mid_r, mid_mse = _pearson_r_and_mse(preds[mid_idx], d["y_z"][mid_idx], d["vm"][mid_idx])
        per_game[gname] = {
            "end_R": round(end_r, 5),
            "end_MSE": round(end_mse, 5),
            "mid_R": round(mid_r, 5),
            "mid_MSE": round(mid_mse, 5),
        }
        end_rs.append(end_r)
        mid_rs.append(mid_r)
        end_mses.append(end_mse)
        mid_mses.append(mid_mse)

    if was_train:
        model.train()

    mean_end_r = float(np.mean(end_rs))
    mean_mid_r = float(np.mean(mid_rs))
    zs = per_game["FirstTenDoubles_ZS"]
    zs_r = 0.55 * zs["end_R"] + 0.45 * zs["mid_R"]
    composite = 0.55 * mean_end_r + 0.45 * mean_mid_r
    return {
        "composite_R": round(composite, 5),
        "mean_end_R": round(mean_end_r, 5),
        "mean_mid_R": round(mean_mid_r, 5),
        "mean_end_MSE": round(float(np.mean(end_mses)), 5),
        "mean_mid_MSE": round(float(np.mean(mid_mses)), 5),
        "zeroshot_R": round(zs_r, 5),
        "per_game": per_game,
    }


def _sync_device(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def benchmark_inference_speed(
    model: nn.Module,
    sample_batch: dict[str, np.ndarray],
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    batch_sizes: tuple[int, ...] = (64, 256, 512),
    iters: int = 40,
) -> dict[str, dict[str, float]]:
    """Measure real GPU MCTS leaf-evaluation throughput (evals/sec & ms/batch)."""
    model.eval()
    results: dict[str, dict[str, float]] = {}

    def _bench(fn, bs: int) -> tuple[float, float]:
        for _ in range(8):
            fn()
        _sync_device(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        _sync_device(dev)
        dt = (time.perf_counter() - t0) / iters
        return round(bs / max(dt, 1e-9), 1), round(dt * 1e3, 3)

    n_avail = len(sample_batch["vc"])
    for bs in batch_sizes:
        idx = np.arange(bs) % n_avail
        xc = torch.from_numpy(sample_batch["vc"][idx]).to(dev, dtype=torch.float32)
        xs = torch.from_numpy(sample_batch["vs"][idx]).to(dev, dtype=torch.float32)
        xg = torch.from_numpy(sample_batch["vg"][idx]).to(dev, dtype=torch.float32)
        xcl = torch.from_numpy(sample_batch["vcl"][idx]).to(dev, dtype=torch.float32)

        def _run_std():
            if use_amp:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                    return model.forward_value_only(xc, xs, xg, xcl)
            return model.forward_value_only(xc, xs, xg, xcl)

        eps, ms = _bench(_run_std, bs)
        entry: dict[str, float] = {"evals_per_sec": eps, "ms_per_batch": ms}

        if isinstance(model, (HyperNNUEContender, HyperTransformerVContender)):
            # Also benchmark MCTS cached-rule fast path (rule weights synthesized ONCE per hand!)
            if use_amp:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                    rw_once = model.synthesize_rule_weights(xs[:1], xg[:1], xcl[:1])
            else:
                rw_once = model.synthesize_rule_weights(xs[:1], xg[:1], xcl[:1])

            def _run_cached():
                if use_amp:
                    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                        return model.forward_value_only(xc, xs, xg, xcl, rw=rw_once)
                return model.forward_value_only(xc, xs, xg, xcl, rw=rw_once)

            eps_c, ms_c = _bench(_run_cached, bs)
            entry["cached_evals_per_sec"] = eps_c
            entry["cached_ms_per_batch"] = ms_c
        results[f"bs{bs}"] = entry
    return results


def train_contender(
    name: str,
    data: dict[str, np.ndarray],
    perm: np.ndarray,
    eval_suite: dict[str, dict[str, np.ndarray]],
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    *,
    batch_size: int = 256,
    use_compile: bool = False,
    out_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = build_v6_contender(name).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    ema = ModelEMA(model, decay=0.995)

    # Width-calibrated peak LR for bs=256 (~3,906 steps on 1M states): 5e-4 for 3M control, 3.5e-4 for 13-14M architectures
    peak_lr = 5e-4 if n_params < 6_000_000 else 3.5e-4
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=1e-4)
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler(dev.type, enabled=use_scaler)

    fwd_model: nn.Module = model
    if use_compile and dev.type == "cuda":
        fwd_model = torch.compile(model)

    n_states = len(perm)
    n_steps = max(1, n_states // batch_size)
    warmup_steps = max(5, int(0.05 * n_steps))
    milestones_frac = (0.10, 0.25, 0.50, 0.75, 1.00)
    milestone_steps = sorted({max(1, int(round(f * n_steps))) for f in milestones_frac})

    edges = model.bin_edges.to(dev)
    hl_sigma = float(model.hl_sigma)
    cls_idx = torch.arange(14, device=dev).view(1, 1, 14)

    print(
        f"\n================ [{name}] {n_params / 1e6:.2f}M params | lr={peak_lr:.1e} | "
        f"{n_states:,} states ({n_steps:,} steps, bs={batch_size}) ================",
        flush=True,
    )

    t0 = time.perf_counter()
    curve: list[dict[str, Any]] = []
    running_loss = 0.0
    running_n = 0

    model.train()
    for step in range(1, n_steps + 1):
        # Linear warmup + cosine decay to 1% of peak_lr
        if step <= warmup_steps:
            lr_now = peak_lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, n_steps - warmup_steps)
            lr_now = peak_lr * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        s0 = (step - 1) * batch_size
        idx = perm[s0 : s0 + batch_size]
        xc = torch.from_numpy(data["vc"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
        xs = torch.from_numpy(data["vs"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
        xg = torch.from_numpy(data["vg"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
        xcl = torch.from_numpy(data["vcl"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
        yv = torch.from_numpy(data["y_v"][idx]).to(dev, non_blocking=True)
        vm = torch.from_numpy(data["vm"][idx]).to(dev, non_blocking=True)
        va = torch.from_numpy(data["va"][idx]).to(dev, dtype=torch.float32, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                _, v_log, t_log, c_log, m_log = fwd_model(xc, xs, xg, xcl)
        else:
            _, v_log, t_log, c_log, m_log = fwd_model(xc, xs, xg, xcl)

        v_log = v_log.float()
        t_log = t_log.float()
        c_log = c_log.float()
        m_log = m_log.float()

        tgt_p = hl_gauss_target_v5(yv, edges, sigma=hl_sigma)
        vm_den = vm.sum().clamp_min(1.0)
        loss_v = (-(tgt_p * F.log_softmax(v_log, dim=-1)).sum(dim=-1) * vm).sum() / vm_den

        tw = va[:, :4].long().clamp(0, 13)
        hs = va[:, 5:6].long()
        t_log_m = t_log.masked_fill(cls_idx > hs.unsqueeze(-1), -1e9)
        ce_t = F.cross_entropy(t_log_m.reshape(-1, 14), tw.reshape(-1), reduction="none").view(-1, 4)
        loss_t = (ce_t * vm).sum() / vm_den

        cl_act = va[:, 6:10].unsqueeze(1) * vm.unsqueeze(-1)
        cl_tgt = va[:, 10:26].view(-1, 4, 4)
        loss_c = (
            F.binary_cross_entropy_with_logits(c_log, cl_tgt, reduction="none") * cl_act
        ).sum() / cl_act.sum().clamp_min(1.0)
        loss_m = F.binary_cross_entropy_with_logits(m_log.squeeze(-1), va[:, 4])

        loss = loss_v + 0.20 * loss_t + 0.20 * loss_c + 0.05 * loss_m

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        ema.update(model)
        running_loss += float(loss_v.item())
        running_n += 1

        if step in milestone_steps:
            # Evaluate EMA model (after warmup, EMA is cleaner; at tiny smoke steps also check raw if <30 steps)
            eval_net = ema.ema if step >= 25 else model
            ev = evaluate_v_model(eval_net, eval_suite, dev, use_amp, amp_dtype)
            seen = step * batch_size
            el = time.perf_counter() - t0
            pg_h = ev["per_game"]["Hearts"]
            pg_zs = ev["per_game"]["FirstTenDoubles_ZS"]
            entry = {
                "states_seen": seen,
                "step": step,
                "elapsed_s": round(el, 1),
                "train_v_ce": round(running_loss / max(1, running_n), 4),
                **ev,
            }
            curve.append(entry)
            print(
                f"  [{name:<14}] {seen:>9,} st ({el:>5.1f}s) | comp_R={ev['composite_R']:.4f} "
                f"(end={ev['mean_end_R']:.4f}, mid={ev['mean_mid_R']:.4f}) | "
                f"Hearts={pg_h['end_R']:.4f}/{pg_h['mid_R']:.4f} | "
                f"ZS={pg_zs['end_R']:.4f}/{pg_zs['mid_R']:.4f} | CE={entry['train_v_ce']:.3f}",
                flush=True,
            )
            running_loss = 0.0
            running_n = 0
            model.train()

    train_s = time.perf_counter() - t0
    final_net = ema.ema if n_steps >= 25 else model
    speed = benchmark_inference_speed(final_net, eval_suite["Hearts"], dev, use_amp, amp_dtype)

    ckpt_path = out_dir / f"utt_v6_bakeoff_{name}.pt"
    torch.save(
        {
            "arch": name,
            "n_params": n_params,
            "states_trained": n_states,
            "v_state_dict": final_net.state_dict(),
            "final_eval": curve[-1],
            "speed": speed,
        },
        ckpt_path,
    )
    bs256 = speed["bs256"]
    sp_str = f"{bs256['evals_per_sec']:,.0f} ev/s ({bs256['ms_per_batch']:.2f} ms)"
    if "cached_evals_per_sec" in bs256:
        sp_str += f" | cached-MCTS: {bs256['cached_evals_per_sec']:,.0f} ev/s ({bs256['cached_ms_per_batch']:.2f} ms)"
    print(f"  [{name}] DONE in {train_s:.1f}s | Speed(bs=256): {sp_str} | saved {ckpt_path.name}", flush=True)

    return {
        "name": name,
        "n_params": n_params,
        "peak_lr": peak_lr,
        "train_seconds": round(train_s, 1),
        "curve": curve,
        "final": curve[-1],
        "speed": speed,
        "ckpt_path": str(ckpt_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="UTT v6 1M-State Single-Pass Architecture & Scaling Bake-Off")
    ap.add_argument("--states", type=int, default=1_000_000, help="Total unique training states (1 single pass)")
    ap.add_argument("--batch-hands", type=int, default=512, help="Hands per rollout batch during data generation")
    ap.add_argument("--eval-hands", type=int, default=128, help="Held-out hands per benchmark game (6 games)")
    ap.add_argument("--batch-size", type=int, default=256, help="Training minibatch size (256 -> 3,906 steps on 1M states)")
    ap.add_argument("--p1-ckpt", type=str, default="models/utt_v4_p1_r09.pt", help="P1_R09 checkpoint for fast rollouts & ref")
    ap.add_argument("--out-dir", type=str, default="models/utt_v6_bakeoff", help="Output directory for results & ckpts")
    ap.add_argument("--contenders", type=str, default=",".join(ALL_CONTENDERS), help="Comma-separated contenders to run")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--threads", type=int, default=0, help="C solver threads (0=auto)")
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile on CUDA")
    ap.add_argument("--gh-repo", type=str, default="gzamoranoit/hearts-ai", help="GitHub repo for Draft Release sync")
    ap.add_argument("--gh-tag", type=str, default="", help="Optional GitHub Draft Release tag to upload results")
    ap.add_argument("--merge-gh", action="store_true", help="Download existing bakeoff_v6_results.json from --gh-tag and merge new contenders into leaderboard")
    ap.add_argument("--smoke", action="store_true", help="Fast local end-to-end verification (~30-60s)")
    args = ap.parse_args()

    if args.smoke:
        args.states = 6_144
        args.batch_hands = 64
        args.eval_hands = 20
        args.batch_size = 256
        args.out_dir = "scratch/utt_v6_bakeoff_smoke"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev, use_amp, amp_dtype = _select_device(args.device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    n_threads = args.threads if args.threads > 0 else min(16, max(2, __import__("os").cpu_count() or 4))
    contenders = [c.strip() for c in args.contenders.split(",") if c.strip()]

    print(
        f"=== UTT v6 Architecture & Scaling Bake-Off ===\n"
        f"Device: {dev} (amp={use_amp}, dtype={amp_dtype}) | Threads: {n_threads}\n"
        f"States: {args.states:,} (1 pass) | Eval: {args.eval_hands} hands x {len(EVAL_GAMES)} games\n"
        f"Contenders: {contenders}",
        flush=True,
    )

    v_p1, p_p1, _ = load_utt4_ckpt(Path(args.p1_ckpt), device=dev, use_ema=True)
    v_p1.eval()
    p_p1.eval()

    # 1. Build zero-leakage held-out eval suite & score P1_R09 as reference baseline
    eval_suite = build_eval_suite(p_p1, dev, use_amp, amp_dtype, hands_per_game=args.eval_hands, n_threads=n_threads)
    p1_ref_eval = evaluate_v_model(v_p1, eval_suite, dev, use_amp, amp_dtype)
    p1_ref_speed = benchmark_inference_speed(v_p1, eval_suite["Hearts"], dev, use_amp, amp_dtype)
    print(
        f"[P1_R09 REF] comp_R={p1_ref_eval['composite_R']:.4f} "
        f"(end={p1_ref_eval['mean_end_R']:.4f}, mid={p1_ref_eval['mean_mid_R']:.4f}) | "
        f"Hearts={p1_ref_eval['per_game']['Hearts']['end_R']:.4f}/{p1_ref_eval['per_game']['Hearts']['mid_R']:.4f} | "
        f"ZS={p1_ref_eval['per_game']['FirstTenDoubles_ZS']['end_R']:.4f}/{p1_ref_eval['per_game']['FirstTenDoubles_ZS']['mid_R']:.4f} | "
        f"bs256={p1_ref_speed['bs256']['evals_per_sec']:,.0f} ev/s",
        flush=True,
    )

    # 2. Generate the shared 1,000,000-state single-pass training buffer
    data = generate_shared_dataset(
        args.states, args.batch_hands, p_p1, dev, use_amp, amp_dtype, n_threads=n_threads
    )

    # Free P1_R09 VRAM before training contenders!
    del v_p1, p_p1
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Shared permutation so every contender sees states in the EXACT same order!
    perm = np.random.default_rng(202607).permutation(args.states)
    use_compile = (not args.no_compile) and (dev.type == "cuda")

    # 3. Train & benchmark each contender
    results: dict[str, Any] = {
        "config": {
            "states": args.states,
            "eval_hands_per_game": args.eval_hands,
            "batch_size": args.batch_size,
            "device": str(dev),
            "amp_dtype": str(amp_dtype),
            "compile": use_compile,
        },
        "p1_r09_reference": {
            "eval": p1_ref_eval,
            "speed": p1_ref_speed,
        },
        "contenders": {},
    }

    gh_sync = None
    if args.gh_tag:
        from utt_v4.gh_release_sync import GitHubReleaseSync
        gh_sync = GitHubReleaseSync(repo=args.gh_repo, tag=args.gh_tag)

    report_path = out_dir / "bakeoff_v6_results.json"
    if args.merge_gh and gh_sync is not None and gh_sync.enabled:
        gh_sync.download_if_present(["bakeoff_v6_results.json"], out_dir)
        if report_path.exists():
            try:
                prev = json.loads(report_path.read_text())
                prev_cont = prev.get("contenders", {})
                if isinstance(prev_cont, dict) and prev_cont:
                    results["contenders"].update(prev_cont)
                    print(f"[MERGE] Loaded {len(prev_cont)} prior contenders from {args.gh_tag}: {list(prev_cont.keys())}", flush=True)
            except Exception as exc:
                print(f"[MERGE WARN] Could not load prior JSON ({exc}); starting fresh.", flush=True)

    for name in contenders:
        res = train_contender(
            name, data, perm, eval_suite, dev, use_amp, amp_dtype,
            batch_size=args.batch_size, use_compile=use_compile, out_dir=out_dir,
        )
        results["contenders"][name] = res
        report_path.write_text(json.dumps(results, indent=2))
        if gh_sync is not None and gh_sync.enabled:
            n_up = gh_sync.upload_files([report_path, Path(res["ckpt_path"])])
            print(f"  [GH-Sync] Backed up {name} + updated report ({n_up} files -> {args.gh_tag})", flush=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 4. Crown winner & write summary report
    ranked = sorted(
        results["contenders"].values(),
        key=lambda r: r["final"]["composite_R"],
        reverse=True,
    )
    winner = ranked[0]
    winner_dst = out_dir / "utt_v6_bakeoff_winner.pt"
    winner_updated_locally = False
    if Path(winner["ckpt_path"]).exists():
        shutil.copy2(winner["ckpt_path"], winner_dst)
        winner_updated_locally = True
    results["winner"] = {
        "name": winner["name"],
        "composite_R": winner["final"]["composite_R"],
        "ckpt_path": str(winner_dst),
    }

    report_path.write_text(json.dumps(results, indent=2))

    print("\n================ FINAL BAKE-OFF LEADERBOARD ================", flush=True)
    print(
        f"{'Model':<16} {'Params':>7} {'Comp_R':>8} {'End_R':>8} {'Mid_R':>8} {'ZS_R':>8} {'EndMSE':>8} {'bs256 ev/s':>12} {'Train':>7}",
        flush=True,
    )
    print("-" * 92, flush=True)
    print(
        f"{'P1_R09 (ref)':<16} {'3.28M':>7} {p1_ref_eval['composite_R']:>8.4f} "
        f"{p1_ref_eval['mean_end_R']:>8.4f} {p1_ref_eval['mean_mid_R']:>8.4f} "
        f"{p1_ref_eval['zeroshot_R']:>8.4f} {p1_ref_eval['mean_end_MSE']:>8.4f} "
        f"{p1_ref_speed['bs256']['evals_per_sec']:>12,.0f} {'--':>7}",
        flush=True,
    )
    for r in ranked:
        f = r["final"]
        sp = r["speed"]["bs256"].get("cached_evals_per_sec", r["speed"]["bs256"]["evals_per_sec"])
        tag = "*" if r["name"] == winner["name"] else " "
        print(
            f"{tag}{r['name']:<15} {r['n_params']/1e6:>6.2f}M {f['composite_R']:>8.4f} "
            f"{f['mean_end_R']:>8.4f} {f['mean_mid_R']:>8.4f} {f['zeroshot_R']:>8.4f} "
            f"{f['mean_end_MSE']:>8.4f} {sp:>12,.0f} {r['train_seconds']:>6.0f}s",
            flush=True,
        )

    print("\n--- Per-Game Breakdown (Endgame t=3..5 R / Midgame R) ---", flush=True)
    hdr_games = [g for g, _ in EVAL_GAMES]
    print(f"{'Model':<16} " + " ".join(f"{g[:13]:>13}" for g in hdr_games), flush=True)
    print("-" * (17 + 14 * len(hdr_games)), flush=True)
    ref_cols = " ".join(
        f"{p1_ref_eval['per_game'][g]['end_R']:.3f}/{p1_ref_eval['per_game'][g]['mid_R']:.3f}" for g in hdr_games
    )
    print(f"{'P1_R09 (ref)':<16} {ref_cols}", flush=True)
    for r in ranked:
        pg = r["final"]["per_game"]
        cols = " ".join(f"{pg[g]['end_R']:.3f}/{pg[g]['mid_R']:.3f}" for g in hdr_games)
        print(f" {r['name']:<15} {cols}", flush=True)
    print(f"\nSaved full JSON report -> {report_path}", flush=True)
    print(f"Saved winner checkpoint -> {winner_dst} ({winner['name']})", flush=True)

    if gh_sync is not None and gh_sync.enabled:
        to_up = [report_path] + ([winner_dst] if winner_updated_locally else [])
        n_up = gh_sync.upload_files(to_up)
        print(f"[GH-Sync] Uploaded final report{' + new winner ckpt' if winner_updated_locally else ''} ({n_up} files -> {args.gh_tag})", flush=True)


if __name__ == "__main__":
    main()

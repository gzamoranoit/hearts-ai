"""UTT v5.1 Production Trainer: Exact All-Actions PTIE (Mean Actor-Critic) + R-NaD
+ Per-Contract-Normalized Twin-Deal GRPO (BidHead) + Twin-Deal GRPO (PassHead) + 51-Bin HL-Gauss V.

Core Paradigm (warm-started from UTT v4 P1_R09):
  1. 51-Bin Unbiased HL-Gauss God-Mode Critic V ([-1.08, +1.08], sigma=0.030):
       Exact zero-data analytical 21 -> 51 transfer (<1 ms), trained on TD(lambda=0.85) +
       exact 26-dim vaux (14-class trick dist, 4x4 clause triggers, exact C moon detection).
  2. Exact All-Actions PTIE (Mean Actor-Critic) for PlayHead (ZERO MCTS, ZERO PPO ratio noise):
       Steps every legal card a in C (avg ~4 cards/ply) and evaluates V_god(s_{t+1}(a)) immediately
       (or exact terminal C reward on the last trick). Maximizes E_{a ~ pi(.|I)}[V_god(H, a)] - eta * KL(pi || pi_reg):
         - Zero 3-opponent noise (t -> t+1, not t -> t+4)
         - Zero action-sampling variance (all legal actions graded simultaneously)
         - Zero PPO clipping / dropout ratio bias
         - Provably zero peeking bias (exact Bayesian expectation over hidden hands H | I)
  3. Twin-Deal GRPO for End-to-End 4-Seat PassHead (Plackett-Luce) & BidHead (Sequential):
       Identical twin deals (pair-aligned in every mini-batch) cancel 100% of deal-luck variance,
       preserve exact C passed/received/pinned memory masks, preserve exact Trick-0 leader encoding,
       and normalize BidHead advantages SEPARATELY by contract family (CONTRACT_EXACT vs CONTRACT_MIN)
       so Spades Nil's +/-100 cliff never drowns out Oh Hell!
  4. DeepNash R-NaD Analytic KL Anchor (P_reg) on ALL 3 Policy Heads + 25% Historical Opponent Pool
     (permanently pinning P1_R09 + rolling snapshots across Pass, Bid, and Play; team-aligned in 2v2).
  5. Exact 70/30 Zero-Leakage Curriculum locked + 4 read-only zero-shot probes + CUDA fp16 GradScaler
     (auto-enabled on T4, no-op on L4/A100 bf16) + GitHub Draft Release auto-resume (`utt-v51-ptie`).
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utt_v4.build_probes import replay_probe_v4
from utt_v4.c_backend import TrickRulesV4C, VecUTT4Env
from utt_v4.gh_release_sync import GitHubReleaseSync
from utt_v4.rules import (
    CLAUSE_CONTRACT_EXACT,
    CLAUSE_CONTRACT_MIN,
    CLAUSE_LAST_TRICK,
    CLAUSE_SET_BONUS,
    CLAUSE_TRICK_PARITY,
    CUSTOM_COMBO_PARITY_V4,
    HEARTS_V4,
    OH_HELL_H7_V4,
    SPADES_2V2_V4,
    TrickRulesV4,
    sample_training_rules_v4,
)
from utt_v4.train_utt_v4_gpu import eval_zero_shot_probe_v4
from utt_v4.transformer import ModelEMA, UTT4TransformerP, count_parameters
from utt_v5.model import (
    HL51_EDGE_BOUND,
    HL51_NUM_BINS,
    HL51_SIGMA,
    UTT5TransformerV,
    distill_v21_to_v51,
    hl_gauss_target_v5,
    load_utt5_ckpt,
    save_utt5_ckpt,
)


# ---------------------------------------------------------------------------
# Helpers: vaux, Plackett-Luce log-prob, per-contract norm, batched inference
# ---------------------------------------------------------------------------

def compute_vaux_from_end(rule: TrickRulesV4, obs_end, ref: int, moon_happened: bool) -> np.ndarray:
    """Exact 26-dim vaux matching utt4_sp_flush_hand_v."""
    va = np.zeros(26, dtype=np.float32)
    np_ = int(rule.num_players)
    for off in range(np_):
        seat = (ref + off) % np_
        va[off] = float(obs_end.tricks_won[seat])
    va[4] = 1.0 if moon_happened else 0.0
    va[5] = float(rule.hand_size)
    for k in range(4):
        cl = rule.clauses[k]
        if cl.type == 0:
            continue
        va[6 + k] = 1.0
        for off in range(np_):
            seat = (ref + off) % np_
            trig = 0
            if cl.type == CLAUSE_SET_BONUS:
                if bin(int(obs_end.captured_by[seat]) & int(cl.card_mask)).count("1") >= int(cl.threshold):
                    trig = 1
            elif cl.type == CLAUSE_TRICK_PARITY:
                if (int(obs_end.tricks_won[seat]) & 1) == (int(cl.threshold) & 1):
                    trig = 1
            elif cl.type == CLAUSE_LAST_TRICK:
                if int(obs_end.last_trick_winner) == seat:
                    trig = 1
            elif cl.type == CLAUSE_CONTRACT_EXACT:
                b = int(rule.bids[seat])
                if b >= 0 and int(obs_end.tricks_won[seat]) == b:
                    trig = 1
            elif cl.type == CLAUSE_CONTRACT_MIN:
                b = int(rule.bids[seat])
                if b == 0 and float(cl.bag_or_nil) > 1e-6:
                    if int(obs_end.tricks_won[seat]) == 0:
                        trig = 1
                elif rule.team_mode and np_ == 4:
                    pt = (seat + 2) & 3
                    bp = int(rule.bids[pt])
                    tb = (b if b > 0 else 0) + (bp if bp > 0 else 0)
                    tt = (int(obs_end.tricks_won[seat]) if b > 0 else 0) + (int(obs_end.tricks_won[pt]) if bp > 0 else 0)
                    if tb > 0 and tt >= tb:
                        trig = 1
                elif b >= 0 and int(obs_end.tricks_won[seat]) >= b:
                    trig = 1
            va[10 + off * 4 + k] = 1.0 if trig else 0.0
    return va


def normalize_bid_advantages_by_contract(raw_adv: np.ndarray, is_exact: np.ndarray) -> np.ndarray:
    """Normalize BidHead Twin-Deal GRPO advantages separately for CONTRACT_EXACT vs CONTRACT_MIN.

    Prevents Spades Nil's +/-100 cliff from shouting 4x louder than Oh Hell's +/-12 exact contract.
    """
    n = len(raw_adv)
    out = np.zeros(n, dtype=np.float32)
    if n == 0:
        return out
    global_std = float(raw_adv.std()) + 1e-6
    for mask in (is_exact, ~is_exact):
        cnt = int(mask.sum())
        if cnt >= 4:
            sub = raw_adv[mask]
            out[mask] = np.clip((sub - sub.mean()) / (sub.std() + 1e-6), -4.0, 4.0)
        elif cnt > 0:
            out[mask] = np.clip(raw_adv[mask] / global_std, -4.0, 4.0)
    return out


def sample_plackett_luce_np(
    logits: np.ndarray,
    hand_mask: np.ndarray,
    k: int,
    temp: float,
    rng: np.random.Generator,
) -> tuple[list[int], float]:
    """Sample k distinct cards without replacement via Plackett-Luce at temperature `temp`."""
    rem = hand_mask > 0
    chosen: list[int] = []
    total_lp = 0.0
    inv_t = 1.0 / max(1e-6, float(temp))
    for _ in range(int(k)):
        leg = np.flatnonzero(rem)
        z = logits[leg].astype(np.float64) * inv_t
        z_max = float(z.max())
        ez = np.exp(z - z_max)
        s = float(ez.sum())
        lse = z_max + math.log(max(s, 1e-30))
        probs = ez / s
        pick_pos = int(rng.choice(len(leg), p=probs))
        c = int(leg[pick_pos])
        total_lp += float(z[pick_pos] - lse)
        chosen.append(c)
        rem[c] = False
    return chosen, total_lp


def plackett_luce_logprob_torch(
    logits: torch.Tensor,   # (B, 52) float32
    hm: torch.Tensor,       # (B, 52) bool
    chosen: torch.Tensor,   # (B, 4) int64
    kp: torch.Tensor,       # (B,) int64 in {1,2,3,4}
    temp: float,
) -> torch.Tensor:
    """Exact differentiable Plackett-Luce log-prob matching `sample_plackett_luce_np`."""
    rem = hm.clone()
    total_lp = logits.new_zeros(logits.shape[0])
    scaled = logits * (1.0 / max(1e-6, float(temp)))
    max_k = int(kp.max().item()) if len(kp) > 0 else 0
    for j in range(max_k):
        active = kp > j
        if not active.any():
            break
        masked = scaled.masked_fill(~rem, -1e9)
        lp = F.log_softmax(masked, dim=-1)
        c_j = chosen[:, j].clamp(0, 51)
        step_lp = lp.gather(1, c_j.unsqueeze(1)).squeeze(1)
        total_lp = total_lp + torch.where(active, step_lp, torch.zeros_like(step_lp))
        cur_val = rem.gather(1, c_j.unsqueeze(1))
        rem.scatter_(1, c_j.unsqueeze(1), torch.where(active.unsqueeze(1), torch.zeros_like(cur_val), cur_val))
    return total_lp


def _amp_config(dev: torch.device) -> tuple[bool, torch.dtype]:
    if dev.type == "cuda":
        return True, (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    if dev.type == "mps":
        return True, torch.float16
    return False, torch.float32


class _VInferWrap(nn.Module):
    def __init__(self, mod: UTT5TransformerV) -> None:
        super().__init__()
        self.mod = mod

    def forward(self, vc: torch.Tensor, vs: torch.Tensor, vg: torch.Tensor, vcl: torch.Tensor) -> torch.Tensor:
        return self.mod.forward_value_only(vc, vs, vg, vcl)


class _PPlayWrap(nn.Module):
    def __init__(self, mod: UTT4TransformerP) -> None:
        super().__init__()
        self.mod = mod

    def forward(self, pc: torch.Tensor, ps: torch.Tensor, pg: torch.Tensor, pcl: torch.Tensor) -> torch.Tensor:
        al, _ = self.mod.forward_play(pc, ps, pg, pcl, need_belief=False)
        return al


class _PPlayBeliefWrap(nn.Module):
    def __init__(self, mod: UTT4TransformerP) -> None:
        super().__init__()
        self.mod = mod

    def forward(
        self, pc: torch.Tensor, ps: torch.Tensor, pg: torch.Tensor, pcl: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.mod.forward_play(pc, ps, pg, pcl, need_belief=True)


@torch.inference_mode()
def _p_forward_play(p_call: nn.Module, pc, ps, pg, pcl, dev: torch.device, use_amp: bool, amp_dtype: torch.dtype) -> np.ndarray:
    xc = torch.from_numpy(pc).to(dev, non_blocking=True)
    xs = torch.from_numpy(ps).to(dev, non_blocking=True)
    xg = torch.from_numpy(pg).to(dev, non_blocking=True)
    xcl = torch.from_numpy(pcl).to(dev, non_blocking=True)
    if use_amp:
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
            al = p_call(xc, xs, xg, xcl)
    else:
        al = p_call(xc, xs, xg, xcl)
    return al.float().cpu().numpy()


@torch.inference_mode()
def _p_forward_pass(p_net: UTT4TransformerP, pc, ps, pg, pcl, dev: torch.device, use_amp: bool, amp_dtype: torch.dtype) -> np.ndarray:
    xc = torch.from_numpy(pc).to(dev, non_blocking=True)
    xs = torch.from_numpy(ps).to(dev, non_blocking=True)
    xg = torch.from_numpy(pg).to(dev, non_blocking=True)
    xcl = torch.from_numpy(pcl).to(dev, non_blocking=True)
    if use_amp:
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
            pl = p_net.forward_pass(xc, xs, xg, xcl)
    else:
        pl = p_net.forward_pass(xc, xs, xg, xcl)
    return pl.float().cpu().numpy()


@torch.inference_mode()
def _p_forward_bid(p_net: UTT4TransformerP, pc, ps, pg, pcl, dev: torch.device, use_amp: bool, amp_dtype: torch.dtype) -> np.ndarray:
    xc = torch.from_numpy(pc).to(dev, non_blocking=True)
    xs = torch.from_numpy(ps).to(dev, non_blocking=True)
    xg = torch.from_numpy(pg).to(dev, non_blocking=True)
    xcl = torch.from_numpy(pcl).to(dev, non_blocking=True)
    if use_amp:
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
            bl = p_net.forward_bid(xc, xs, xg, xcl)
    else:
        bl = p_net.forward_bid(xc, xs, xg, xcl)
    return bl.float().cpu().numpy()


@torch.inference_mode()
def _v_forward_batched(
    v_call: nn.Module,
    vc: np.ndarray,
    vs: np.ndarray,
    vg: np.ndarray,
    vcl: np.ndarray,
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    bs: int = 2048,
) -> np.ndarray:
    n = len(vc)
    out = np.empty((n, 4), dtype=np.float32)
    for s in range(0, n, bs):
        e = min(n, s + bs)
        xc = torch.from_numpy(vc[s:e]).to(dev, dtype=torch.float32, non_blocking=True)
        xs = torch.from_numpy(vs[s:e]).to(dev, dtype=torch.float32, non_blocking=True)
        xg = torch.from_numpy(vg[s:e]).to(dev, dtype=torch.float32, non_blocking=True)
        xcl = torch.from_numpy(vcl[s:e]).to(dev, dtype=torch.float32, non_blocking=True)
        if use_amp:
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                vp = v_call(xc, xs, xg, xcl)
        else:
            vp = v_call(xc, xs, xg, xcl)
        out[s:e] = vp.float().clamp(-1.0, 1.0).cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# Twin-Deal All-Actions PTIE Rollout Collector
# ---------------------------------------------------------------------------

def collect_twin_ptie_rollout(
    n_hands: int,
    p_cur: UTT4TransformerP,
    p_hist_pool: list[UTT4TransformerP],
    v_critic: UTT5TransformerV,
    dev: torch.device,
    rng: np.random.Generator,
    *,
    p_play_call: nn.Module | None = None,
    v_infer_call: nn.Module | None = None,
    batch_hands: int = 512,
    hist_prob: float = 0.25,
    td_lam: float = 0.85,
    play_temp: float = 0.75,
    pass_temp: float = 0.75,
    bid_temp: float = 0.75,
    v_sub_prob: float = 0.20,
) -> dict[str, Any]:
    """Collect `n_hands` twin-deal PTIE rollouts with EXACT All-Actions 1-step God-Mode Q(s, a)."""
    t0 = time.perf_counter()
    use_amp, amp_dtype = _amp_config(dev)
    p_cur.eval()
    v_critic.eval()
    p_play_fn = p_play_call if p_play_call is not None else _PPlayWrap(p_cur)
    v_infer_fn = v_infer_call if v_infer_call is not None else _VInferWrap(v_critic)

    batch_hands = max(2, int(batch_hands) - (int(batch_hands) & 1))
    n_hands = max(2, int(n_hands) + (int(n_hands) & 1))
    n_chunks = (n_hands + batch_hands - 1) // batch_hands

    # Exact All-Actions PTIE Play + Belief arrays
    p_pc, p_ps, p_pg, p_pcl, p_pm, p_qall, p_bel = [], [], [], [], [], [], []
    # Twin-Deal GRPO PassHead arrays
    pa_pc, pa_ps, pa_pg, pa_pcl, pa_hm, pa_chosen, pa_kp, pa_old_lp, pa_adv = [], [], [], [], [], [], [], [], []
    # Per-Contract Twin-Deal GRPO BidHead arrays
    bi_pc, bi_ps, bi_pg, bi_pcl, bi_mask, bi_bid, bi_old_lp, bi_adv, bi_is_exact = [], [], [], [], [], [], [], [], []
    # God-Mode Critic V arrays
    v_vc, v_vs, v_vg, v_vcl, v_ytd, v_yz, v_vm, v_va = [], [], [], [], [], [], [], []

    total_hands_done = 0
    pass_pairs_total = 0
    pass_pairs_diff = 0
    bid_pairs_total = 0
    bid_pairs_diff = 0
    total_children_eval = 0

    for _ in range(n_chunks):
        rem_hands = n_hands - total_hands_done
        m = min(batch_hands, rem_hands)
        if m & 1:
            m += 1
        n_pairs = m // 2

        # 1. Sample `n_pairs` unique base rules + deals from the locked 70/30 curriculum
        base_rules = [sample_training_rules_v4(rng) for _ in range(n_pairs)]
        env_init = VecUTT4Env(n_pairs)
        env_init.reset_random(base_rules, seed=int(rng.integers(1, 1 << 30)))

        use_hist = (len(p_hist_pool) > 0) and (hist_prob > 0.0)
        hist_p: UTT4TransformerP | None = None
        hist_play_fn: nn.Module | None = None
        if use_hist:
            hist_p = p_hist_pool[int(rng.integers(0, len(p_hist_pool)))]
            hist_p.eval()
            hist_play_fn = _PPlayWrap(hist_p)

        rules_list: list[TrickRulesV4] = []
        deals_init: list[list[list[int]]] = []
        starters_init: list[int] = []
        learner_mask = np.ones((m, 4), dtype=bool)

        for k in range(n_pairs):
            o0 = env_init.get_obs(k, 0)
            r = replace(
                base_rules[k],
                trump_suit=int(o0.rules.trump_suit),
                trump_indicator_card=int(o0.rules.trump_indicator_card),
            ).normalized()
            np_k = int(r.num_players)
            deal_k = [[c for c in range(52) if (int(env_init.get_obs(k, s).my_hand) >> c) & 1] for s in range(np_k)]
            st_k = int(o0.starter)

            a, b = 2 * k, 2 * k + 1
            rules_list.append(r)
            rules_list.append(r)
            deals_init.append([list(h) for h in deal_k])
            deals_init.append([list(h) for h in deal_k])
            starters_init.append(st_k)
            starters_init.append(st_k)

            if hist_p is not None and rng.random() < hist_prob:
                lseat = int(rng.integers(0, np_k))
                lmask = np.zeros(4, dtype=bool)
                lmask[lseat] = True
                if r.team_mode and np_k == 4:
                    lmask[(lseat + 2) & 3] = True
                learner_mask[a] = lmask
                learner_mask[b] = lmask

        env = VecUTT4Env(m)
        env.reset_from_hands(rules_list, deals_init, starters=starters_init)
        state_sz = env._sz

        # ---- 2. All-4-Seat Plackett-Luce Passing (preserves exact C pass/pin memory!) ----
        pass_records: list[dict[int, dict[str, Any]]] = [{} for _ in range(m)]
        pass_groups: dict[tuple[int, int], list[int]] = {}
        for i, r in enumerate(rules_list):
            if r.pass_count > 0 and r.pass_direction != 0:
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
                need_pos = [pos for pos in range(len(idxs)) if (pos, int(players[pos])) not in pass_queues]
                if need_pos:
                    pc, ps, pg, pcl, pm, _ = ep.encode_p()
                    cur_pos = [pos for pos in need_pos if learner_mask[idxs[pos], int(players[pos])]]
                    hst_pos = [pos for pos in need_pos if not learner_mask[idxs[pos], int(players[pos])]]
                    plog_map: dict[int, np.ndarray] = {}
                    if cur_pos:
                        pl_c = _p_forward_pass(p_cur, pc[cur_pos], ps[cur_pos], pg[cur_pos], pcl[cur_pos], dev, use_amp, amp_dtype)
                        for j, pos in enumerate(cur_pos):
                            plog_map[pos] = pl_c[j]
                    if hst_pos and hist_p is not None:
                        pl_h = _p_forward_pass(hist_p, pc[hst_pos], ps[hst_pos], pg[hst_pos], pcl[hst_pos], dev, use_amp, amp_dtype)
                        for j, pos in enumerate(hst_pos):
                            plog_map[pos] = pl_h[j]

                    for pos in need_pos:
                        i = idxs[pos]
                        seat = int(players[pos])
                        chosen, old_lp = sample_plackett_luce_np(plog_map[pos], pm[pos], kp, pass_temp, rng)
                        pass_queues[(pos, seat)] = list(chosen)
                        if learner_mask[i, seat]:
                            ch_pad = np.zeros(4, dtype=np.int64)
                            ch_pad[:kp] = chosen
                            pass_records[i][seat] = {
                                "pc": pc[pos].astype(np.float16),
                                "ps": ps[pos].astype(np.float16),
                                "pg": pg[pos].astype(np.float16),
                                "pcl": pcl[pos].astype(np.float16),
                                "hm": pm[pos].copy(),
                                "chosen": ch_pad,
                                "kp": kp,
                                "old_lp": float(old_lp),
                            }

                acts = np.zeros(len(idxs), dtype=np.int32)
                for pos in range(len(idxs)):
                    q = pass_queues[(pos, int(players[pos]))]
                    c = q.pop(0)
                    assert masks[pos, c] > 0, f"Illegal pass card {c} for pos={pos}"
                    acts[pos] = c
                ep.step(acts)

            for pos, i in enumerate(idxs):
                env._buf[i * state_sz : (i + 1) * state_sz] = ep._buf[pos * state_sz : (pos + 1) * state_sz]

        # ---- 3. All-4-Seat Sequential BidHead Bidding (exact Trick-0 leader + preserves pass masks!) ----
        bid_records: list[dict[int, dict[str, Any]]] = [{} for _ in range(m)]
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
                _, tmp_players, _, _, _, _ = e_tmp.get_meta()
                assert (tmp_players == 0).all(), f"Bid encoding seat mismatch: {tmp_players}"
                pc_b, ps_b, pg_b, pcl_b, _, _ = e_tmp.encode_p()
                for pos, i in enumerate(active_b):
                    np_i = int(rules_list[i].num_players)
                    cp_rel = (int(play_leaders[i]) - b_seat) % np_i
                    pg_b[pos, 59:63] = 0.0
                    pg_b[pos, 59 + cp_rel] = 1.0

                cur_pos = [pos for pos, i in enumerate(active_b) if learner_mask[i, b_seat]]
                hst_pos = [pos for pos, i in enumerate(active_b) if not learner_mask[i, b_seat]]
                bl_map: dict[int, np.ndarray] = {}
                if cur_pos:
                    bl_c = _p_forward_bid(p_cur, pc_b[cur_pos], ps_b[cur_pos], pg_b[cur_pos], pcl_b[cur_pos], dev, use_amp, amp_dtype)
                    for j, pos in enumerate(cur_pos):
                        bl_map[pos] = bl_c[j]
                if hst_pos and hist_p is not None:
                    bl_h = _p_forward_bid(hist_p, pc_b[hst_pos], ps_b[hst_pos], pg_b[hst_pos], pcl_b[hst_pos], dev, use_amp, amp_dtype)
                    for j, pos in enumerate(hst_pos):
                        bl_map[pos] = bl_h[j]

                inv_tb = 1.0 / max(1e-6, float(bid_temp))
                for pos, i in enumerate(active_b):
                    r = rules_list[i]
                    hs_i, np_i = int(r.hand_size), int(r.num_players)
                    prev_sum = sum(bids_mat[i][:b_seat])
                    bmask = np.zeros(14, dtype=np.uint8)
                    for b_val in range(hs_i + 1):
                        if not (r.screw_dealer and b_seat == np_i - 1 and (prev_sum + b_val == hs_i)):
                            bmask[b_val] = 1
                    leg_b = np.flatnonzero(bmask)
                    z = bl_map[pos][leg_b].astype(np.float64) * inv_tb
                    z_max = float(z.max())
                    ez = np.exp(z - z_max)
                    s = float(ez.sum())
                    lse = z_max + math.log(max(s, 1e-30))
                    pick_idx = int(rng.choice(len(leg_b), p=ez / s))
                    bid_val = int(leg_b[pick_idx])
                    bids_mat[i][b_seat] = bid_val
                    if learner_mask[i, b_seat] and len(leg_b) > 1:
                        is_ex = any(cl.type == CLAUSE_CONTRACT_EXACT for cl in r.clauses)
                        bid_records[i][b_seat] = {
                            "pc": pc_b[pos].astype(np.float16),
                            "ps": ps_b[pos].astype(np.float16),
                            "pg": pg_b[pos].astype(np.float16),
                            "pcl": pcl_b[pos].astype(np.float16),
                            "bmask": bmask,
                            "bid": bid_val,
                            "old_lp": float(z[pick_idx] - lse),
                            "is_exact": is_ex,
                        }

            for i in need_bid:
                rc_view = TrickRulesV4C.from_buffer(env._buf, i * state_sz)
                for s_idx in range(4):
                    rc_view.bids[s_idx] = int(bids_mat[i][s_idx])
                rules_list[i] = replace(rules_list[i], bids=tuple(bids_mat[i])).normalized()

        # ---- 4. Play Phase WITH EXACT ALL-ACTIONS 1-STEP V_god(s_{t+1}(a)) ----
        per_hand_steps: list[list[dict[str, Any]]] = [[] for _ in range(m)]
        inv_tp = 1.0 / max(1e-6, float(play_temp))

        while True:
            masks, players, phases, done, _, _ = env.get_meta()
            if done.all():
                break
            assert not (phases != 0).any(), "Expected all hands in phase==0 during play!"
            active_i = [i for i in range(m) if not done[i]]
            pc, ps, pg, pcl, pm, bel = env.encode_p()
            vc, vs, vg, vcl = env.encode_v()

            cur_idx = [i for i in active_i if learner_mask[i, int(players[i])]]
            hst_idx = [i for i in active_i if not learner_mask[i, int(players[i])]]

            logits_map: dict[int, np.ndarray] = {}
            if cur_idx:
                al_c = _p_forward_play(p_play_fn, pc[cur_idx], ps[cur_idx], pg[cur_idx], pcl[cur_idx], dev, use_amp, amp_dtype)
                for j, i in enumerate(cur_idx):
                    logits_map[i] = al_c[j]
            if hst_idx and hist_play_fn is not None:
                al_h = _p_forward_play(hist_play_fn, pc[hst_idx], ps[hst_idx], pg[hst_idx], pcl[hst_idx], dev, use_amp, amp_dtype)
                for j, i in enumerate(hst_idx):
                    logits_map[i] = al_h[j]

            # Step ALL legal cards for every non-forced learner state in ONE C VecUTT4Env!
            child_meta: list[tuple[int, int, int, int]] = []  # (hand_i, seat, np_i, card_a)
            for i in cur_idx:
                leg = np.flatnonzero(masks[i])
                if len(leg) > 1:
                    seat = int(players[i])
                    np_i = int(rules_list[i].num_players)
                    for c_a in leg:
                        child_meta.append((i, seat, np_i, int(c_a)))

            qall_map: dict[int, np.ndarray] = {}
            if child_meta:
                nc = len(child_meta)
                total_children_eval += nc
                e_ch = VecUTT4Env(nc)
                parent_idx = np.fromiter((cm[0] for cm in child_meta), dtype=np.int64, count=nc)
                ch_acts = np.fromiter((cm[3] for cm in child_meta), dtype=np.int32, count=nc)
                e_ch._buf.reshape(nc, state_sz)[:] = env._buf.reshape(m, state_sz)[parent_idx]
                e_ch.step(ch_acts)
                _, ch_players, _, ch_done, _, ch_rew = e_ch.get_meta()

                nonterm = np.flatnonzero(ch_done == 0)
                v_ch_rel: np.ndarray | None = None
                if len(nonterm) > 0:
                    cvc, cvs, cvg, cvcl = e_ch.encode_v()
                    v_ch_rel = _v_forward_batched(
                        v_infer_fn, cvc[nonterm], cvs[nonterm], cvg[nonterm], cvcl[nonterm],
                        dev, use_amp, amp_dtype, bs=2048,
                    )
                nt_pos = {int(c_idx): pos for pos, c_idx in enumerate(nonterm)}
                for idx_c, (hi, seat, np_i, ca) in enumerate(child_meta):
                    if hi not in qall_map:
                        qall_map[hi] = np.zeros(52, dtype=np.float32)
                    if ch_done[idx_c]:
                        qall_map[hi][ca] = float(ch_rew[idx_c, seat])
                    else:
                        assert v_ch_rel is not None
                        ref_nxt = int(ch_players[idx_c])
                        off = (seat - ref_nxt) % np_i
                        qall_map[hi][ca] = float(v_ch_rel[nt_pos[idx_c], off])

            acts = np.zeros(m, dtype=np.int32)
            for i in active_i:
                leg = np.flatnonzero(masks[i])
                seat = int(players[i])
                if len(leg) == 1:
                    mv = int(leg[0])
                else:
                    z = logits_map[i][leg].astype(np.float64) * inv_tp
                    ez = np.exp(z - float(z.max()))
                    mv = int(leg[int(rng.choice(len(leg), p=ez / ez.sum()))])
                acts[i] = mv
                if i in qall_map:
                    p_pc.append(pc[i].astype(np.float16))
                    p_ps.append(ps[i].astype(np.float16))
                    p_pg.append(pg[i].astype(np.float16))
                    p_pcl.append(pcl[i].astype(np.float16))
                    p_pm.append(pm[i].copy())
                    p_qall.append(qall_map[i].astype(np.float16))
                    p_bel.append(bel[i].copy())
                per_hand_steps[i].append({
                    "player": seat,
                    "vc": vc[i].astype(np.float16),
                    "vs": vs[i].astype(np.float16),
                    "vg": vg[i].astype(np.float16),
                    "vcl": vcl[i].astype(np.float16),
                })
            env.step(acts)

        # ---- 5. Batched God-Mode Critic Pass -> TD(lambda) V Targets + Twin-Deal GRPO ----
        _, _, _, done, moons, rew = env.get_meta()
        assert done.all()

        flat_vc, flat_vs, flat_vg, flat_vcl = [], [], [], []
        hand_offsets: list[int] = []
        for i in range(m):
            hand_offsets.append(len(flat_vc))
            for st in per_hand_steps[i]:
                flat_vc.append(st["vc"])
                flat_vs.append(st["vs"])
                flat_vg.append(st["vg"])
                flat_vcl.append(st["vcl"])
        hand_offsets.append(len(flat_vc))

        v_rel_all = _v_forward_batched(
            v_infer_fn,
            np.stack(flat_vc), np.stack(flat_vs), np.stack(flat_vg), np.stack(flat_vcl),
            dev, use_amp, amp_dtype, bs=2048,
        )

        v0_abs_mat = np.zeros((m, 4), dtype=np.float32)
        z_abs_mat = rew.astype(np.float32)

        for i in range(m):
            r = rules_list[i]
            np_i = int(r.num_players)
            steps = per_hand_steps[i]
            T = len(steps)
            if T == 0:
                continue
            off0 = hand_offsets[i]
            v_abs = np.zeros((T, 4), dtype=np.float32)
            for t in range(T):
                ref = steps[t]["player"]
                for off in range(np_i):
                    v_abs[t, (ref + off) % np_i] = v_rel_all[off0 + t, off]
            v0_abs_mat[i] = v_abs[0]
            z_abs = z_abs_mat[i]

            lam_ply = float(td_lam ** (1.0 / max(1, np_i)))
            g_abs = np.zeros((T, 4), dtype=np.float32)
            g_next = z_abs.copy()
            for t in range(T - 1, -1, -1):
                v_nxt = v_abs[t + 1] if (t + 1 < T) else z_abs
                g_cur = (1.0 - lam_ply) * v_nxt + lam_ply * g_next
                g_abs[t] = g_cur
                g_next = g_cur

            obs_end = env.get_obs(i, 0)
            moon_happened = bool(int(moons[i]) >= 0)

            for t in range(T):
                if (t % np_i == 0) or (rng.random() < v_sub_prob):
                    ref = steps[t]["player"]
                    ytd = np.zeros(4, dtype=np.float32)
                    yz = np.zeros(4, dtype=np.float32)
                    vm = np.zeros(4, dtype=np.float32)
                    for off in range(np_i):
                        seat = (ref + off) % np_i
                        ytd[off] = g_abs[t, seat]
                        yz[off] = z_abs[seat]
                        vm[off] = 1.0
                    v_vc.append(steps[t]["vc"])
                    v_vs.append(steps[t]["vs"])
                    v_vg.append(steps[t]["vg"])
                    v_vcl.append(steps[t]["vcl"])
                    v_ytd.append(ytd)
                    v_yz.append(yz)
                    v_vm.append(vm)
                    v_va.append(compute_vaux_from_end(r, obs_end, ref, moon_happened))

        # ---- 6. Pair Twin Deals (2k vs 2k+1) for Zero-Deal-Luck PassHead & BidHead GRPO ----
        for k in range(n_pairs):
            a, b = 2 * k, 2 * k + 1
            np_k = int(rules_list[a].num_players)

            for seat in range(np_k):
                if seat in pass_records[a] and seat in pass_records[b]:
                    pass_pairs_total += 1
                    ra = pass_records[a][seat]
                    rb = pass_records[b][seat]
                    kp = ra["kp"]
                    if frozenset(ra["chosen"][:kp].tolist()) == frozenset(rb["chosen"][:kp].tolist()):
                        continue
                    pass_pairs_diff += 1
                    val_a = 0.50 * float(v0_abs_mat[a, seat]) + 0.50 * float(z_abs_mat[a, seat])
                    val_b = 0.50 * float(v0_abs_mat[b, seat]) + 0.50 * float(z_abs_mat[b, seat])
                    adv_a = 0.5 * (val_a - val_b)
                    for rec, adv_v in ((ra, adv_a), (rb, -adv_a)):
                        pa_pc.append(rec["pc"])
                        pa_ps.append(rec["ps"])
                        pa_pg.append(rec["pg"])
                        pa_pcl.append(rec["pcl"])
                        pa_hm.append(rec["hm"])
                        pa_chosen.append(rec["chosen"])
                        pa_kp.append(rec["kp"])
                        pa_old_lp.append(rec["old_lp"])
                        pa_adv.append(adv_v)

            for seat in range(np_k):
                if seat in bid_records[a] and seat in bid_records[b]:
                    bid_pairs_total += 1
                    ra = bid_records[a][seat]
                    rb = bid_records[b][seat]
                    if ra["bid"] == rb["bid"]:
                        continue
                    bid_pairs_diff += 1
                    val_a = 0.35 * float(v0_abs_mat[a, seat]) + 0.65 * float(z_abs_mat[a, seat])
                    val_b = 0.35 * float(v0_abs_mat[b, seat]) + 0.65 * float(z_abs_mat[b, seat])
                    adv_a = 0.5 * (val_a - val_b)
                    for rec, adv_v in ((ra, adv_a), (rb, -adv_a)):
                        bi_pc.append(rec["pc"])
                        bi_ps.append(rec["ps"])
                        bi_pg.append(rec["pg"])
                        bi_pcl.append(rec["pcl"])
                        bi_mask.append(rec["bmask"])
                        bi_bid.append(rec["bid"])
                        bi_old_lp.append(rec["old_lp"])
                        bi_adv.append(adv_v)
                        bi_is_exact.append(rec["is_exact"])

        total_hands_done += m

    dt = time.perf_counter() - t0
    data: dict[str, Any] = {
        "p_pc": np.stack(p_pc),
        "p_ps": np.stack(p_ps),
        "p_pg": np.stack(p_pg),
        "p_pcl": np.stack(p_pcl),
        "p_pm": np.stack(p_pm),
        "p_qall": np.stack(p_qall),
        "p_bel": np.stack(p_bel),
        "v_vc": np.stack(v_vc),
        "v_vs": np.stack(v_vs),
        "v_vg": np.stack(v_vg),
        "v_vcl": np.stack(v_vcl),
        "v_ytd": np.stack(v_ytd),
        "v_yz": np.stack(v_yz),
        "v_vm": np.stack(v_vm),
        "v_va": np.stack(v_va),
        "n_hands": total_hands_done,
        "n_p": len(p_qall),
        "n_v": len(v_yz),
        "n_pass": len(pa_adv),
        "n_bid": len(bi_adv),
        "n_children": total_children_eval,
        "pass_diff_rate": 100.0 * pass_pairs_diff / max(1, pass_pairs_total),
        "bid_diff_rate": 100.0 * bid_pairs_diff / max(1, bid_pairs_total),
        "sec": dt,
    }
    if len(pa_adv) > 0:
        data.update({
            "pa_pc": np.stack(pa_pc),
            "pa_ps": np.stack(pa_ps),
            "pa_pg": np.stack(pa_pg),
            "pa_pcl": np.stack(pa_pcl),
            "pa_hm": np.stack(pa_hm),
            "pa_chosen": np.stack(pa_chosen),
            "pa_kp": np.asarray(pa_kp, dtype=np.int64),
            "pa_old_lp": np.asarray(pa_old_lp, dtype=np.float32),
            "pa_adv": np.asarray(pa_adv, dtype=np.float32),
        })
    if len(bi_adv) > 0:
        data.update({
            "bi_pc": np.stack(bi_pc),
            "bi_ps": np.stack(bi_ps),
            "bi_pg": np.stack(bi_pg),
            "bi_pcl": np.stack(bi_pcl),
            "bi_mask": np.stack(bi_mask),
            "bi_bid": np.asarray(bi_bid, dtype=np.int64),
            "bi_old_lp": np.asarray(bi_old_lp, dtype=np.float32),
            "bi_adv": np.asarray(bi_adv, dtype=np.float32),
            "bi_is_exact": np.asarray(bi_is_exact, dtype=bool),
        })
    return data


# ---------------------------------------------------------------------------
# Joint All-Actions PTIE + R-NaD + Per-Contract Twin-Deal GRPO Optimizer Step
# ---------------------------------------------------------------------------

def ptie_all_actions_update(
    p_net: UTT4TransformerP,
    p_ema: ModelEMA,
    p_reg: UTT4TransformerP,
    opt_p: torch.optim.Optimizer,
    v_net: UTT5TransformerV,
    v_ema: ModelEMA,
    opt_v: torch.optim.Optimizer,
    data: dict[str, Any],
    dev: torch.device,
    rng: np.random.Generator,
    *,
    lr_p: float = 4e-5,
    lr_v: float = 6e-5,
    eta_raw: float = 0.06,
    play_scale: float = 10.0,
    clip_eps: float = 0.15,
    rnad_eta_pass: float = 0.20,
    rnad_eta_bid: float = 0.15,
    ent_coef_aux: float = 0.002,
    bel_coef: float = 0.35,
    pass_temp: float = 0.75,
    bid_temp: float = 0.75,
    bs: int = 1024,
    aux_bs: int = 512,
    play_epochs: int = 1,
    v_epochs: int = 1,
    grad_clip: float = 1.0,
    v_train_call: nn.Module | None = None,
    p_play_train_call: nn.Module | None = None,
    scaler_v: torch.amp.GradScaler | None = None,
    scaler_p: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    """Update 51-bin Critic V and jointly update Actor P (Exact All-Actions Play + Pass + Bid + Belief)."""
    use_amp, amp_dtype = _amp_config(dev)
    use_scaler = use_amp and (dev.type == "cuda") and (amp_dtype == torch.float16)
    sc_v = scaler_v if scaler_v is not None else torch.amp.GradScaler("cuda", enabled=use_scaler)
    sc_p = scaler_p if scaler_p is not None else torch.amp.GradScaler("cuda", enabled=use_scaler)
    v_fwd = v_train_call if v_train_call is not None else v_net
    p_play_fwd = p_play_train_call if p_play_train_call is not None else _PPlayBeliefWrap(p_net)
    for g in opt_p.param_groups:
        g["lr"] = lr_p
    for g in opt_v.param_groups:
        g["lr"] = lr_v

    def _opt_step(loss: torch.Tensor, model: nn.Module, opt: torch.optim.Optimizer, sc: torch.amp.GradScaler, ema: ModelEMA) -> None:
        if sc.is_enabled():
            sc.scale(loss).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            sc.step(opt)
            sc.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
        ema.update(model)

    # ---- 1. Critic V Update (51-bin HL-Gauss TD(lambda) + 26-dim vaux) ----
    v_net.train()
    nv = int(data["n_v"])
    v_mod = v_net._orig_mod if hasattr(v_net, "_orig_mod") else v_net
    edges = v_mod.bin_edges.to(dev)
    hl_sigma = float(v_mod.hl_sigma)
    cls_idx = torch.arange(14, device=dev).view(1, 1, 14)

    v_mse_tot = 0.0
    v_steps = 0
    for _ in range(v_epochs):
        perm = rng.permutation(nv)
        for s in range(0, nv, bs):
            idx = perm[s : s + bs]
            if len(idx) < 16:
                continue
            xc = torch.from_numpy(data["v_vc"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
            xs = torch.from_numpy(data["v_vs"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
            xg = torch.from_numpy(data["v_vg"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
            xcl = torch.from_numpy(data["v_vcl"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
            ytd = torch.from_numpy(data["v_ytd"][idx]).to(dev, non_blocking=True)
            yz = torch.from_numpy(data["v_yz"][idx]).to(dev, non_blocking=True)
            vm = torch.from_numpy(data["v_vm"][idx]).to(dev, non_blocking=True)
            va = torch.from_numpy(data["v_va"][idx]).to(dev, non_blocking=True)

            opt_v.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                    v_exp, v_log, t_log, c_log, m_log = v_fwd(xc, xs, xg, xcl)
            else:
                v_exp, v_log, t_log, c_log, m_log = v_fwd(xc, xs, xg, xcl)
            v_log = v_log.float()
            t_log = t_log.float()
            c_log = c_log.float()
            m_log = m_log.float()
            v_exp = v_exp.float()

            tgt_p = hl_gauss_target_v5(ytd, edges, sigma=hl_sigma)
            loss_v = (-(tgt_p * F.log_softmax(v_log, dim=-1)).sum(dim=-1) * vm).sum() / vm.sum().clamp_min(1.0)

            tw = va[:, :4].long().clamp(0, 13)
            hs = va[:, 5:6].long()
            t_log_m = t_log.masked_fill(cls_idx > hs.unsqueeze(-1), -1e9)
            ce_t = F.cross_entropy(t_log_m.reshape(-1, 14), tw.reshape(-1), reduction="none").view(-1, 4)
            loss_t = (ce_t * vm).sum() / vm.sum().clamp_min(1.0)

            cl_act = va[:, 6:10].unsqueeze(1) * vm.unsqueeze(-1)
            cl_tgt = va[:, 10:26].view(-1, 4, 4)
            loss_c = (
                F.binary_cross_entropy_with_logits(c_log, cl_tgt, reduction="none") * cl_act
            ).sum() / cl_act.sum().clamp_min(1.0)
            loss_m = F.binary_cross_entropy_with_logits(m_log.squeeze(-1), va[:, 4])

            loss = loss_v + 0.20 * loss_t + 0.20 * loss_c + 0.05 * loss_m
            _opt_step(loss, v_net, opt_v, sc_v, v_ema)
            with torch.no_grad():
                v_mse_tot += float((((v_exp - yz) ** 2) * vm).sum().item() / vm.sum().clamp_min(1.0).item())
            v_steps += 1

    # ---- 2. Joint Actor P Update (Exact All-Actions Play + Interleaved Twin-Deal Pass & Bid) ----
    p_net.train()
    p_reg.eval()
    np_ = int(data["n_p"])
    n_pass = int(data["n_pass"])
    n_bid = int(data["n_bid"])

    pa_adv_n = (
        np.clip((data["pa_adv"] - data["pa_adv"].mean()) / (data["pa_adv"].std() + 1e-6), -4.0, 4.0).astype(np.float32)
        if n_pass > 0 else np.empty(0, dtype=np.float32)
    )
    bi_adv_n = (
        normalize_bid_advantages_by_contract(data["bi_adv"], data["bi_is_exact"])
        if n_bid > 0 else np.empty(0, dtype=np.float32)
    )
    inv_tb = 1.0 / max(1e-6, float(bid_temp))

    kl_tot = ent_tot = q_gain_tot = bel_h = bel_c = 0.0
    pa_kl_tot = bi_kl_tot = 0.0
    p_steps = pa_steps = bi_steps = 0

    def _step_pass_batch(idx_pa: np.ndarray) -> None:
        nonlocal pa_kl_tot, pa_steps
        xc = torch.from_numpy(data["pa_pc"][idx_pa]).to(dev, dtype=torch.float32, non_blocking=True)
        xs = torch.from_numpy(data["pa_ps"][idx_pa]).to(dev, dtype=torch.float32, non_blocking=True)
        xg = torch.from_numpy(data["pa_pg"][idx_pa]).to(dev, dtype=torch.float32, non_blocking=True)
        xcl = torch.from_numpy(data["pa_pcl"][idx_pa]).to(dev, dtype=torch.float32, non_blocking=True)
        hm = torch.from_numpy(data["pa_hm"][idx_pa] > 0).to(dev, non_blocking=True)
        chosen = torch.from_numpy(data["pa_chosen"][idx_pa]).long().to(dev, non_blocking=True)
        kp = torch.from_numpy(data["pa_kp"][idx_pa]).long().to(dev, non_blocking=True)
        old_lp = torch.from_numpy(data["pa_old_lp"][idx_pa]).to(dev, non_blocking=True)
        adv = torch.from_numpy(pa_adv_n[idx_pa]).to(dev, non_blocking=True)

        with torch.no_grad():
            if use_amp:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                    reg_pl = p_reg.forward_pass(xc, xs, xg, xcl)
            else:
                reg_pl = p_reg.forward_pass(xc, xs, xg, xcl)
            reg_lp1 = F.log_softmax(reg_pl.float().masked_fill(~hm, -1e9), dim=-1)

        opt_p.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                pl = p_net.forward_pass(xc, xs, xg, xcl)
        else:
            pl = p_net.forward_pass(xc, xs, xg, xcl)
        pl = pl.float()
        new_lp = plackett_luce_logprob_torch(pl, hm, chosen, kp, pass_temp)
        ratio = (new_lp - old_lp).exp()
        loss_ppo = -torch.min(ratio * adv, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv).mean()

        lp1 = F.log_softmax(pl.masked_fill(~hm, -1e9), dim=-1)
        pr1 = lp1.exp()
        loss_kl = (pr1 * (lp1 - reg_lp1)).masked_fill(~hm, 0.0).sum(dim=-1).mean()
        ent = -(pr1 * lp1).masked_fill(~hm, 0.0).sum(dim=-1).mean()

        loss = loss_ppo + rnad_eta_pass * loss_kl - ent_coef_aux * ent
        _opt_step(loss, p_net, opt_p, sc_p, p_ema)
        with torch.no_grad():
            pa_kl_tot += float(loss_kl.item())
        pa_steps += 1

    def _step_bid_batch(idx_bi: np.ndarray) -> None:
        nonlocal bi_kl_tot, bi_steps
        xc = torch.from_numpy(data["bi_pc"][idx_bi]).to(dev, dtype=torch.float32, non_blocking=True)
        xs = torch.from_numpy(data["bi_ps"][idx_bi]).to(dev, dtype=torch.float32, non_blocking=True)
        xg = torch.from_numpy(data["bi_pg"][idx_bi]).to(dev, dtype=torch.float32, non_blocking=True)
        xcl = torch.from_numpy(data["bi_pcl"][idx_bi]).to(dev, dtype=torch.float32, non_blocking=True)
        bm = torch.from_numpy(data["bi_mask"][idx_bi] > 0).to(dev, non_blocking=True)
        bid = torch.from_numpy(data["bi_bid"][idx_bi]).long().to(dev, non_blocking=True)
        old_lp = torch.from_numpy(data["bi_old_lp"][idx_bi]).to(dev, non_blocking=True)
        adv = torch.from_numpy(bi_adv_n[idx_bi]).to(dev, non_blocking=True)

        with torch.no_grad():
            if use_amp:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                    reg_bl = p_reg.forward_bid(xc, xs, xg, xcl)
            else:
                reg_bl = p_reg.forward_bid(xc, xs, xg, xcl)
            reg_lp1 = F.log_softmax(reg_bl.float().masked_fill(~bm, -1e9), dim=-1)

        opt_p.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                bl = p_net.forward_bid(xc, xs, xg, xcl)
        else:
            bl = p_net.forward_bid(xc, xs, xg, xcl)
        bl = bl.float()
        lp_beh = F.log_softmax((bl * inv_tb).masked_fill(~bm, -1e9), dim=-1)
        new_lp = lp_beh.gather(1, bid.unsqueeze(1)).squeeze(1)
        ratio = (new_lp - old_lp).exp()
        loss_ppo = -torch.min(ratio * adv, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv).mean()

        lp1 = F.log_softmax(bl.masked_fill(~bm, -1e9), dim=-1)
        pr1 = lp1.exp()
        loss_kl = (pr1 * (lp1 - reg_lp1)).masked_fill(~bm, 0.0).sum(dim=-1).mean()
        ent = -(pr1 * lp1).masked_fill(~bm, 0.0).sum(dim=-1).mean()

        loss = loss_ppo + rnad_eta_bid * loss_kl - ent_coef_aux * ent
        _opt_step(loss, p_net, opt_p, sc_p, p_ema)
        with torch.no_grad():
            bi_kl_tot += float(loss_kl.item())
        bi_steps += 1

    def _pair_shuffled_batches(n_rows: int, batch_sz: int) -> list[np.ndarray]:
        n_pairs_r = n_rows // 2
        if n_pairs_r < 8:
            return []
        pair_bs = max(8, batch_sz // 2)
        p_perm = rng.permutation(n_pairs_r)
        out_b: list[np.ndarray] = []
        for s in range(0, n_pairs_r, pair_bs):
            chunk_p = p_perm[s : s + pair_bs]
            if len(chunk_p) < 8:
                continue
            idx = np.empty(len(chunk_p) * 2, dtype=np.int64)
            idx[0::2] = chunk_p * 2
            idx[1::2] = chunk_p * 2 + 1
            out_b.append(idx)
        return out_b

    for _ in range(play_epochs):
        play_perm = rng.permutation(np_)
        play_batches = [play_perm[s : s + bs] for s in range(0, np_, bs) if len(play_perm[s : s + bs]) >= 16]
        pa_batches = _pair_shuffled_batches(n_pass, aux_bs)
        bi_batches = _pair_shuffled_batches(n_bid, aux_bs)

        n_pb = max(1, len(play_batches))
        pa_cursor = 0
        bi_cursor = 0

        for step_i, idx in enumerate(play_batches):
            xc = torch.from_numpy(data["p_pc"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
            xs = torch.from_numpy(data["p_ps"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
            xg = torch.from_numpy(data["p_pg"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
            xcl = torch.from_numpy(data["p_pcl"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
            pm = torch.from_numpy(data["p_pm"][idx] > 0).to(dev, non_blocking=True)
            qall = torch.from_numpy(data["p_qall"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
            bel = torch.from_numpy(data["p_bel"][idx]).long().to(dev, non_blocking=True)

            with torch.no_grad():
                if use_amp:
                    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                        reg_al, _ = p_reg.forward_play(xc, xs, xg, xcl, need_belief=False)
                else:
                    reg_al, _ = p_reg.forward_play(xc, xs, xg, xcl, need_belief=False)
                reg_lp = F.log_softmax(reg_al.float().masked_fill(~pm, -1e9), dim=-1)
                reg_pr = reg_lp.exp()
                q_base = (reg_pr * qall).masked_fill(~pm, 0.0).sum(dim=-1, keepdim=True)
                adv_all = (qall - q_base).masked_fill(~pm, 0.0)

            opt_p.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                    al, bl = p_play_fwd(xc, xs, xg, xcl)
            else:
                al, bl = p_play_fwd(xc, xs, xg, xcl)
            al = al.float().masked_fill(~pm, -1e9)
            lp = F.log_softmax(al, dim=-1)
            pr = lp.exp()

            # Exact All-Actions PTIE (Mean Actor-Critic) + Closed-Form R-NaD KL!
            exp_adv = (pr * adv_all).masked_fill(~pm, 0.0).sum(dim=-1).mean()
            kl_reg = (pr * (lp - reg_lp)).masked_fill(~pm, 0.0).sum(dim=-1).mean()
            ent = -(pr * lp).masked_fill(~pm, 0.0).sum(dim=-1).mean()
            loss_play = play_scale * (-exp_adv + eta_raw * kl_reg)

            assert bl is not None
            bl = bl.float()
            cls_ok = torch.cat([xg[:, 45:48] > 0.5, xg[:, 49:50] > 1e-6], dim=-1)
            bl = bl.masked_fill(~cls_ok.unsqueeze(1), -1e9)
            vb = bel < 4
            loss_bel = F.cross_entropy(bl[vb], bel[vb]) if vb.any() else al.new_tensor(0.0)

            loss = loss_play + bel_coef * loss_bel
            _opt_step(loss, p_net, opt_p, sc_p, p_ema)

            with torch.no_grad():
                kl_tot += float(kl_reg.item())
                ent_tot += float(ent.item())
                q_gain_tot += float(exp_adv.item())
                if vb.any():
                    bel_h += float((bl[vb].argmax(dim=-1) == bel[vb]).sum().item())
                    bel_c += float(vb.sum().item())
            p_steps += 1

            frac = (step_i + 1) / n_pb
            while pa_cursor < len(pa_batches) and (pa_cursor + 0.5) / max(1, len(pa_batches)) <= frac:
                _step_pass_batch(pa_batches[pa_cursor])
                pa_cursor += 1
            while bi_cursor < len(bi_batches) and (bi_cursor + 0.5) / max(1, len(bi_batches)) <= frac:
                _step_bid_batch(bi_batches[bi_cursor])
                bi_cursor += 1

        while pa_cursor < len(pa_batches):
            _step_pass_batch(pa_batches[pa_cursor])
            pa_cursor += 1
        while bi_cursor < len(bi_batches):
            _step_bid_batch(bi_batches[bi_cursor])
            bi_cursor += 1

    return {
        "v_mse": v_mse_tot / max(1, v_steps),
        "kl": kl_tot / max(1, p_steps),
        "ent": ent_tot / max(1, p_steps),
        "q_gain": q_gain_tot / max(1, p_steps),
        "bel": 100.0 * bel_h / max(1.0, bel_c),
        "pa_kl": pa_kl_tot / max(1, pa_steps),
        "bi_kl": bi_kl_tot / max(1, bi_steps),
    }


# ---------------------------------------------------------------------------
# Probes, LR Schedule, Speed Check & Main Training Loop
# ---------------------------------------------------------------------------

def load_all_probes() -> dict[str, dict[str, np.ndarray]]:
    return {
        "hearts": replay_probe_v4(ROOT / "utt_v4/probe_hearts_v4.npz", HEARTS_V4, has_pass=True),
        "sp2v2": replay_probe_v4(ROOT / "utt_v4/probe_spades2v2_v4.npz", SPADES_2V2_V4),
        "ohhell": replay_probe_v4(ROOT / "utt_v4/probe_ohhell_v4.npz", OH_HELL_H7_V4, is_ohhell=True),
        "combo": replay_probe_v4(ROOT / "utt_v4/probe_combo_playonly_v4.npz", CUSTOM_COMBO_PARITY_V4, has_pass=True),
    }


def eval_all_probes(
    v_net: UTT5TransformerV,
    p_net: UTT4TransformerP,
    probes: dict[str, dict[str, np.ndarray]],
    dev: torch.device,
) -> dict[str, dict[str, float]]:
    use_amp, amp_dtype = _amp_config(dev)
    return {
        k: eval_zero_shot_probe_v4(v_net, p_net, pr, dev, use_amp=use_amp, amp_dtype=amp_dtype)  # type: ignore[arg-type]
        for k, pr in probes.items()
    }


def format_probe_line(tag: str, zs: dict[str, dict[str, float]]) -> str:
    h, sp, oh, cb = zs["hearts"], zs["sp2v2"], zs["ohhell"], zs["combo"]
    return (
        f"  [{tag:8s}] H: V={h['v_mse']:.4f} t1={h['p_top1']:4.1f}% pas={h.get('pass_top3', 0):4.1f}% bel={h['bel_acc']:4.1f}% | "
        f"Sp: R={sp['v_corr']:+.3f} t1={sp['p_top1']:4.1f}% | "
        f"OH: R={oh['v_corr']:+.3f} t1={oh['p_top1']:4.1f}% bid={oh.get('bid_acc', 0):4.1f}% | "
        f"Cb: R={cb['v_corr']:+.3f} mse={cb['v_mse']:.4f} t1={cb['p_top1']:4.1f}%"
    )


def composite_probe_score(zs: dict[str, dict[str, float]]) -> float:
    h, sp, oh, cb = zs["hearts"], zs["sp2v2"], zs["ohhell"], zs["combo"]
    return (
        -12.0 * h["v_mse"]
        + 0.015 * h["p_top1"]
        + 0.008 * h.get("pass_top3", 0.0)
        + 1.0 * sp["v_corr"]
        + 1.0 * oh["v_corr"]
        + 0.008 * oh.get("bid_acc", 0.0)
        + 1.5 * cb["v_corr"]
    )


def cosine_lr(base_lr: float, min_lr: float, progress: float) -> float:
    p = max(0.0, min(1.0, float(progress)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * p))


def run_speed_check(dev: torch.device, args: argparse.Namespace) -> None:
    print(f"=== UTT v5.1 All-Actions PTIE Speed Check on {dev} (batch_hands={args.batch_hands}, bs={args.bs}, compile={args.compile}) ===", flush=True)
    v_net = UTT5TransformerV().to(dev).eval()
    p_net = UTT4TransformerP().to(dev).eval()
    v_ema = ModelEMA(v_net, decay=0.995)
    p_ema = ModelEMA(p_net, decay=0.995)
    p_reg = copy.deepcopy(p_net).to(dev).eval()
    p_hist = [copy.deepcopy(p_net).to(dev).eval()]
    opt_v = torch.optim.AdamW(v_net.parameters(), lr=args.lr_v, weight_decay=2e-2)
    opt_p = torch.optim.AdamW(p_net.parameters(), lr=args.lr_p, weight_decay=2e-2)

    p_play_call: nn.Module = _PPlayWrap(p_net)
    v_infer_call: nn.Module = _VInferWrap(v_ema.ema)
    v_train_call: nn.Module = v_net
    p_play_train_call: nn.Module = _PPlayBeliefWrap(p_net)
    if args.compile and dev.type == "cuda":
        p_play_call = torch.compile(p_play_call, dynamic=True)
        v_infer_call = torch.compile(v_infer_call, dynamic=True)
        v_train_call = torch.compile(v_net, dynamic=True)
        p_play_train_call = torch.compile(p_play_train_call, dynamic=True)

    rng = np.random.default_rng(12345)
    w_data = collect_twin_ptie_rollout(
        args.batch_hands, p_net, p_hist, v_ema.ema, dev, rng,
        p_play_call=p_play_call, v_infer_call=v_infer_call,
        batch_hands=args.batch_hands,
    )
    _ = ptie_all_actions_update(
        p_net, p_ema, p_reg, opt_p, v_net, v_ema, opt_v, w_data, dev, rng,
        lr_p=args.lr_p, lr_v=args.lr_v, bs=args.bs, aux_bs=args.aux_bs,
        play_epochs=1, v_epochs=1,
        eta_raw=args.eta_raw, play_scale=args.play_scale,
        v_train_call=v_train_call, p_play_train_call=p_play_train_call,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize()

    n_test = min(args.hands_per_iter, 2048)
    t0 = time.perf_counter()
    data = collect_twin_ptie_rollout(
        n_test, p_net, p_hist, v_ema.ema, dev, rng,
        p_play_call=p_play_call, v_infer_call=v_infer_call,
        batch_hands=args.batch_hands,
        play_temp=args.play_temp, pass_temp=args.pass_temp, bid_temp=args.bid_temp,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_roll = time.perf_counter() - t0

    t1 = time.perf_counter()
    _ = ptie_all_actions_update(
        p_net, p_ema, p_reg, opt_p, v_net, v_ema, opt_v, data, dev, rng,
        lr_p=args.lr_p, lr_v=args.lr_v, bs=args.bs, aux_bs=args.aux_bs,
        play_epochs=args.play_epochs, v_epochs=args.v_epochs,
        eta_raw=args.eta_raw, play_scale=args.play_scale,
        v_train_call=v_train_call, p_play_train_call=p_play_train_call,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_upd = time.perf_counter() - t1

    tot = t_roll + t_upd
    hps = n_test / max(1e-6, tot)
    hph = hps * 3600.0
    eta_1m_hr = 1_000_000.0 / max(1.0, hph)
    print(
        f"  Measured {n_test}h ({data['n_children']:,} child V evals): rollout={t_roll:.2f}s ({n_test/t_roll:.1f} h/s), "
        f"update={t_upd:.2f}s | End-to-end={hps:.1f} hands/s = {hph:,.0f} hands/hr -> 1,000,000 hands ETA = {eta_1m_hr:.2f} hrs!",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="UTT v5.1 Exact All-Actions PTIE + R-NaD + Twin-Deal GRPO Trainer")
    ap.add_argument("--out-dir", type=str, default="models_utt_v51")
    ap.add_argument("--seed-ckpt", type=str, default="models/utt_v4_p1_r09.pt")
    ap.add_argument("--seed-gh-tag", type=str, default="utt-v4-p1-r06")
    ap.add_argument("--seed-gh-asset", type=str, default="utt_v4_r09.pt")
    ap.add_argument("--target-hands", type=int, default=1_000_000)
    ap.add_argument("--stop-at-hands", type=int, default=1_000_000)
    ap.add_argument("--hands-per-iter", type=int, default=4096)
    ap.add_argument("--batch-hands", type=int, default=512)
    ap.add_argument("--rnad-every-iters", type=int, default=10)
    ap.add_argument("--eval-every-hands", type=int, default=50_000)
    ap.add_argument("--pool-max", type=int, default=8)
    ap.add_argument("--hist-prob", type=float, default=0.25)

    # All-Actions PTIE / R-NaD / GRPO hyperparameters
    ap.add_argument("--lr-v", type=float, default=6e-5)
    ap.add_argument("--lr-p", type=float, default=4e-5)
    ap.add_argument("--min-lr-mult", type=float, default=0.20)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--aux-bs", type=int, default=512)
    ap.add_argument("--play-epochs", type=int, default=1)
    ap.add_argument("--v-epochs", type=int, default=1)
    ap.add_argument("--eta-raw", type=float, default=0.06, help="Exact R-NaD temp: pi*(a) ~ pi_reg(a)*exp(Q(a)/eta_raw)")
    ap.add_argument("--play-scale", type=float, default=10.0)
    ap.add_argument("--clip-eps", type=float, default=0.15)
    ap.add_argument("--td-lam", type=float, default=0.85)
    ap.add_argument("--rnad-eta-pass", type=float, default=0.20)
    ap.add_argument("--rnad-eta-bid", type=float, default=0.15)
    ap.add_argument("--ent-coef-aux", type=float, default=0.002)
    ap.add_argument("--bel-coef", type=float, default=0.35)
    ap.add_argument("--play-temp", type=float, default=0.75)
    ap.add_argument("--pass-temp", type=float, default=0.75)
    ap.add_argument("--bid-temp", type=float, default=0.75)
    ap.add_argument("--ema-decay", type=float, default=0.995)

    # Infra & Sync
    ap.add_argument("--seed", type=int, default=202651)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--max-total-min", type=float, default=450.0)
    ap.add_argument("--speed-check", action="store_true")
    ap.add_argument("--gh-sync", action="store_true")
    ap.add_argument("--gh-repo", type=str, default="gzamoranoit/hearts-ai")
    ap.add_argument("--gh-tag", type=str, default="utt-v51-ptie")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        if args.require_gpu:
            raise RuntimeError("--require-gpu set but no CUDA/MPS GPU detected!")
        dev = torch.device("cpu")

    if args.speed_check:
        run_speed_check(dev, args)
        return

    t_wall0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_path = out_dir / "utt_v51_latest.pt"
    best_path = out_dir / "utt_v51_best.pt"
    log_path = out_dir / "utt_v51_train_log.jsonl"

    gh = GitHubReleaseSync(args.gh_repo, args.gh_tag) if args.gh_sync else None
    if gh is not None and gh.enabled:
        gh.download_if_present(["utt_v51_latest.pt", "utt_v51_train_log.jsonl"], out_dir)

    print(
        f"=== UTT v5.1 Exact All-Actions PTIE + R-NaD + Per-Contract Bid GRPO + 51-Bin V ===\n"
        f"  Device: {dev} | Target: {args.target_hands:,}h (stop={args.stop_at_hands:,}h) | "
        f"Iter: {args.hands_per_iter:,}h (batch={args.batch_hands}) | eta_raw={args.eta_raw} | "
        f"R-NaD every {args.rnad_every_iters} iters | Eval every {args.eval_every_hands:,}h",
        flush=True,
    )

    probes = load_all_probes()

    p_hist_pool: list[UTT4TransformerP] = []
    start_iter = 0
    total_hands = 0
    rnad_updates = 0
    best_score = -1e9
    next_eval_hands = args.eval_every_hands

    seed_path = Path(args.seed_ckpt)
    if not seed_path.exists() and gh is not None and gh.enabled:
        seed_dir = out_dir / "seed"
        GitHubReleaseSync(args.gh_repo, args.seed_gh_tag).download_if_present([args.seed_gh_asset], seed_dir)
        cand = seed_dir / args.seed_gh_asset
        if cand.exists():
            seed_path = cand

    if latest_path.exists():
        print(f"Resuming UTT v5.1 from {latest_path}...", flush=True)
        v_net_loaded, p_net, ckpt = load_utt5_ckpt(latest_path, device=dev, use_ema=False)
        assert isinstance(v_net_loaded, UTT5TransformerV)
        v_net = v_net_loaded
        v_ema = ModelEMA(v_net, decay=args.ema_decay)
        p_ema = ModelEMA(p_net, decay=args.ema_decay)
        if "v_ema_state_dict" in ckpt:
            v_ema.ema.load_state_dict(ckpt["v_ema_state_dict"])
        if "p_ema_state_dict" in ckpt:
            p_ema.ema.load_state_dict(ckpt["p_ema_state_dict"])
        v_ema.num_updates = int(ckpt.get("v_ema_updates", 2000))
        p_ema.num_updates = int(ckpt.get("p_ema_updates", 2000))
        p_reg = copy.deepcopy(p_ema.ema).to(dev).eval()
        if "p_reg_state_dict" in ckpt:
            p_reg.load_state_dict(ckpt["p_reg_state_dict"])
        for p in p_reg.parameters():
            p.requires_grad_(False)

        opt_v = torch.optim.AdamW(v_net.parameters(), lr=args.lr_v, weight_decay=2e-2)
        opt_p = torch.optim.AdamW(p_net.parameters(), lr=args.lr_p, weight_decay=2e-2)
        if "opt_v_state_dict" in ckpt:
            opt_v.load_state_dict(ckpt["opt_v_state_dict"])
        if "opt_p_state_dict" in ckpt:
            opt_p.load_state_dict(ckpt["opt_p_state_dict"])

        start_iter = int(ckpt.get("iter", 0))
        total_hands = int(ckpt.get("total_hands", 0))
        rnad_updates = int(ckpt.get("rnad_updates", 0))
        best_score = float(ckpt.get("best_score", -1e9))
        next_eval_hands = ((total_hands // args.eval_every_hands) + 1) * args.eval_every_hands

        if seed_path.exists():
            _, p_anchor, _ = load_utt5_ckpt(seed_path, device=dev, use_ema=True)
            for p in p_anchor.parameters():
                p.requires_grad_(False)
            p_hist_pool.append(p_anchor.eval())
        p_hist_pool.append(copy.deepcopy(p_reg).to(dev).eval())
        print(f"  Resumed at iter={start_iter}, total_hands={total_hands:,}, rnad_updates={rnad_updates}", flush=True)
    else:
        assert seed_path.exists(), f"Seed checkpoint not found at {seed_path}!"
        print(f"Warm-starting UTT v5.1 from {seed_path} (EMA) + analytical 21->51 HL-Gauss transfer...", flush=True)
        v_loaded, p_net, _ = load_utt5_ckpt(seed_path, device=dev, use_ema=True)
        if isinstance(v_loaded, UTT5TransformerV):
            v_net = v_loaded
        else:
            t_d = time.perf_counter()
            v_net, d_stats = distill_v21_to_v51(
                v_loaded, dev, n_bins=HL51_NUM_BINS, edge_bound=HL51_EDGE_BOUND, hl_sigma=HL51_SIGMA
            )
            print(
                f"  Transferred 21->51 bin V in {time.perf_counter()-t_d:.2f}s: "
                f"rmse={d_stats['rmse']:.5f}, max_err={d_stats['max_err']:.4f}",
                flush=True,
            )
        print(f"  Params: V={count_parameters(v_net):,} (51-bin) + P={count_parameters(p_net):,}", flush=True)
        v_ema = ModelEMA(v_net, decay=args.ema_decay)
        p_ema = ModelEMA(p_net, decay=args.ema_decay)
        v_ema.num_updates = 2000
        p_ema.num_updates = 2000
        p_reg = copy.deepcopy(p_net).to(dev).eval()
        for p in p_reg.parameters():
            p.requires_grad_(False)
        p_hist_pool.append(copy.deepcopy(p_net).to(dev).eval())
        opt_v = torch.optim.AdamW(v_net.parameters(), lr=args.lr_v, weight_decay=2e-2)
        opt_p = torch.optim.AdamW(p_net.parameters(), lr=args.lr_p, weight_decay=2e-2)

        zs0 = eval_all_probes(v_ema.ema, p_ema.ema, probes, dev)
        best_score = composite_probe_score(zs0)
        print(format_probe_line("BASE51", zs0), flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"iter": 0, "hands": 0, "tag": "BASE51", "probes": zs0, "score": best_score}) + "\n")

    p_play_call: nn.Module = _PPlayWrap(p_net)
    v_infer_call: nn.Module = _VInferWrap(v_ema.ema)
    v_train_call: nn.Module = v_net
    p_play_train_call: nn.Module = _PPlayBeliefWrap(p_net)
    if args.compile and dev.type == "cuda":
        p_play_call = torch.compile(p_play_call, dynamic=True)
        v_infer_call = torch.compile(v_infer_call, dynamic=True)
        v_train_call = torch.compile(v_net, dynamic=True)
        p_play_train_call = torch.compile(p_play_train_call, dynamic=True)

    use_amp_main, amp_dtype_main = _amp_config(dev)
    use_scaler_main = use_amp_main and (dev.type == "cuda") and (amp_dtype_main == torch.float16)
    scaler_v = torch.amp.GradScaler("cuda", enabled=use_scaler_main)
    scaler_p = torch.amp.GradScaler("cuda", enabled=use_scaler_main)
    print(f"  AMP: enabled={use_amp_main} dtype={amp_dtype_main} grad_scaler={use_scaler_main}", flush=True)

    rng = np.random.default_rng(args.seed + start_iter * 9973)
    it = start_iter
    last_saved_hands = total_hands

    while total_hands < args.stop_at_hands:
        elapsed_min = (time.perf_counter() - t_wall0) / 60.0
        if elapsed_min >= args.max_total_min:
            print(f"\nReached --max-total-min ({elapsed_min:.1f} >= {args.max_total_min:.1f}); saving & stopping cleanly!", flush=True)
            if total_hands > last_saved_hands:
                zs_exit = eval_all_probes(v_ema.ema, p_ema.ema, probes, dev)
                print(format_probe_line("EXIT", zs_exit), flush=True)
                extra_exit = {
                    "iter": it,
                    "total_hands": total_hands,
                    "rnad_updates": rnad_updates,
                    "v_ema_updates": v_ema.num_updates,
                    "p_ema_updates": p_ema.num_updates,
                    "best_score": best_score,
                    "opt_v_state_dict": opt_v.state_dict(),
                    "opt_p_state_dict": opt_p.state_dict(),
                    "probes": zs_exit,
                }
                save_utt5_ckpt(latest_path, v_net, p_net, v_ema=v_ema, p_ema=p_ema, p_reg=p_reg, extra=extra_exit)
                if gh is not None and gh.enabled:
                    gh.upload_files([latest_path, log_path], replace_existing=True)
            break

        it += 1
        prog = total_hands / max(1, args.target_hands)
        cur_lr_v = cosine_lr(args.lr_v, args.lr_v * args.min_lr_mult, prog)
        cur_lr_p = cosine_lr(args.lr_p, args.lr_p * args.min_lr_mult, prog)

        data = collect_twin_ptie_rollout(
            args.hands_per_iter, p_net, p_hist_pool, v_ema.ema, dev, rng,
            p_play_call=p_play_call, v_infer_call=v_infer_call,
            batch_hands=args.batch_hands, hist_prob=args.hist_prob,
            td_lam=args.td_lam,
            play_temp=args.play_temp, pass_temp=args.pass_temp, bid_temp=args.bid_temp,
        )
        t_u = time.perf_counter()
        st = ptie_all_actions_update(
            p_net, p_ema, p_reg, opt_p, v_net, v_ema, opt_v, data, dev, rng,
            lr_p=cur_lr_p, lr_v=cur_lr_v,
            eta_raw=args.eta_raw, play_scale=args.play_scale,
            clip_eps=args.clip_eps,
            rnad_eta_pass=args.rnad_eta_pass, rnad_eta_bid=args.rnad_eta_bid,
            ent_coef_aux=args.ent_coef_aux, bel_coef=args.bel_coef,
            pass_temp=args.pass_temp, bid_temp=args.bid_temp,
            bs=args.bs, aux_bs=args.aux_bs, play_epochs=args.play_epochs, v_epochs=args.v_epochs,
            v_train_call=v_train_call, p_play_train_call=p_play_train_call,
            scaler_v=scaler_v, scaler_p=scaler_p,
        )
        u_sec = time.perf_counter() - t_u
        total_hands += int(data["n_hands"])

        hps = data["n_hands"] / max(1e-6, data["sec"] + u_sec)
        print(
            f"Iter {it:03d} ({total_hands/1000:6.1f}k h) | {data['sec']:.1f}s+{u_sec:.1f}s ({hps:.0f} h/s) | "
            f"P={data['n_p']//1000}k Pa={data['n_pass']}({data['pass_diff_rate']:.0f}%) Bi={data['n_bid']}({data['bid_diff_rate']:.0f}%) | "
            f"vMSE={st['v_mse']:.4f} kl={st['kl']:.4f} ent={st['ent']:.3f} qG={st['q_gain']:+.5f} bel={st['bel']:.1f}% "
            f"pKL={st['pa_kl']:.4f} bKL={st['bi_kl']:.4f}",
            flush=True,
        )

        if it % args.rnad_every_iters == 0:
            rnad_updates += 1
            p_reg.load_state_dict(p_ema.ema.state_dict())
            snap = copy.deepcopy(p_ema.ema).to(dev).eval()
            for p in snap.parameters():
                p.requires_grad_(False)
            p_hist_pool.append(snap)
            if len(p_hist_pool) > args.pool_max:
                p_hist_pool.pop(1)  # Always keep index 0 (P1_R09 anchor) forever!
            print(f"  [R-NaD #{rnad_updates:02d}] Advanced P_reg <- P_ema | pool_size={len(p_hist_pool)}", flush=True)

        should_eval = (total_hands >= next_eval_hands) or (total_hands >= args.stop_at_hands)
        if should_eval:
            zs = eval_all_probes(v_ema.ema, p_ema.ema, probes, dev)
            sc = composite_probe_score(zs)
            tag = f"{total_hands // 1000:04d}k"
            print(format_probe_line(tag, zs), flush=True)

            rec = {
                "iter": it,
                "hands": total_hands,
                "rnad_updates": rnad_updates,
                "lr_v": cur_lr_v,
                "lr_p": cur_lr_p,
                "train": st,
                "probes": zs,
                "score": sc,
                "wall_min": (time.perf_counter() - t_wall0) / 60.0,
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            extra_meta = {
                "iter": it,
                "total_hands": total_hands,
                "rnad_updates": rnad_updates,
                "v_ema_updates": v_ema.num_updates,
                "p_ema_updates": p_ema.num_updates,
                "best_score": max(best_score, sc),
                "opt_v_state_dict": opt_v.state_dict(),
                "opt_p_state_dict": opt_p.state_dict(),
                "probes": zs,
            }
            save_utt5_ckpt(latest_path, v_net, p_net, v_ema=v_ema, p_ema=p_ema, p_reg=p_reg, extra=extra_meta)

            milestone_path = out_dir / f"utt_v51_{total_hands // 1000:04d}k.pt"
            save_utt5_ckpt(
                milestone_path, v_net, p_net, v_ema=v_ema, p_ema=p_ema, p_reg=p_reg,
                extra={"iter": it, "total_hands": total_hands, "rnad_updates": rnad_updates, "probes": zs, "score": sc},
            )
            sync_files = [latest_path, milestone_path, log_path]
            if sc > best_score:
                best_score = sc
                save_utt5_ckpt(
                    best_path, v_net, p_net, v_ema=v_ema, p_ema=p_ema, p_reg=p_reg,
                    extra={"iter": it, "total_hands": total_hands, "rnad_updates": rnad_updates, "probes": zs, "score": sc},
                )
                sync_files.append(best_path)
                print(f"  [NEW BEST] score={sc:.4f} -> {best_path.name}", flush=True)

            if gh is not None and gh.enabled:
                n_up = gh.upload_files(sync_files, replace_existing=True)
                print(f"  [GH-Sync] Uploaded {n_up}/{len(sync_files)} files to Draft Release '{args.gh_tag}'", flush=True)

            last_saved_hands = total_hands
            while next_eval_hands <= total_hands:
                next_eval_hands += args.eval_every_hands

    print(f"\nUTT v5.1 finished cleanly: total_hands={total_hands:,} in {(time.perf_counter()-t_wall0)/60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()

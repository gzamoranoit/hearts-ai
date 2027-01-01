"""Standard Stage B Benchmark Metrics, Fixed Offline Critic Diagnostics, and Moon-Defense Probe.

Implements the three official reporting metrics agreed with Astra & Gaspar:
  1. Normalized competitive margin (with deal-grouped paired bootstrap 95% CIs).
  2. Duplicate-Deal Win Score = `100 * (wins + 0.5 * ties) / total_deals` (equal-group inside
     each panel, equal-panel overall; exact parity with `scratch/v8_local/astra/interpret/score.py`).
  3. Full-Match Hearts Victory Probabilities (`50 / 100 / 150` pt targets + 1-hand first-place share;
     exact parity with `scratch/v8_local/astra/interpret/hearts.py`, plus deal-resample 95% CIs and
     explicit fixed-hand-policy simulation disclaimer).

Also implements:
  4. Offline 4-seat critic diagnostics (`evaluate_critic_offline_diagnostics`):
     - Acting-seat MSE/r, non-acting-seat MSE/r, within-position opponent differentiation `r_opp_diff`
       (overall 3p/4p individual, `solo_exact_overtrump`, and `hearts_pass`).
     - Fixed 1-ply sibling ranking regret capturing turns `(12, 24, 32)` OUTSIDE the outer turn filter
       (fixing the `critic_crossover.py:797` turn-nesting bug caught by Astra!).
     - Astra §3 constant-shift comparison (`hybrid_scalar_opp` vs `zero_opp` vs `pay4_native` vs `Arm D`).
  5. Direct Hearts 4th-seat moon-defense probe (`evaluate_hearts_moon_defense_probe`) on `13+/17+/20+`
     sole-opponent moon-threat situations.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from utt_v4.rules import TrickRulesV4
from utt_v7.full.table import PLAY, begin, encode, run
from utt_v8.engine import c_extract_public_batch, c_pack_mask_batch
from utt_v8.fast_rl.critic_crossover import (
    acting_margin_to_puct_vrel,
    eval_arm_d_on_v,
)
from utt_v8.fast_rl.models_fast import CardPool13Actor
from utt_v8.fast_rl.stage_b.critic_b import (
    Pool13SeatBaselineV2,
    eval_baseline_v2_on_p,
    hybrid_scalar_and_pay4_opp_to_vrel,
)


# ---------------------------------------------------------------------------
# 1. Duplicate-Deal Win Score (Exact Parity with Astra's `score.py`)
# ---------------------------------------------------------------------------

def _summarize_vec_boot(v: np.ndarray, bs: np.ndarray) -> dict[str, Any]:
    mu = v.mean(axis=0)
    ci = np.quantile(bs, [0.025, 0.975], axis=0).T
    return {
        "win_rate": round(float(mu[0]), 6),
        "tie_rate": round(float(mu[1]), 6),
        "loss_rate": round(float(mu[2]), 6),
        "margin": round(float(mu[3]), 6),
        "win_score_pct": round(float(mu[4] * 100.0), 4),
        "margin_ci95": [round(float(ci[3, 0]), 6), round(float(ci[3, 1]), 6)],
        "win_score_pct_ci95": [round(float(ci[4, 0] * 100.0), 4), round(float(ci[4, 1] * 100.0), 4)],
    }


def compute_duplicate_deal_win_score(
    deal_margins_by_panel_group: dict[str, dict[str, np.ndarray]],
    *,
    tie_tol: float = 1e-6,
    n_boot: int = 20_000,
    seed: int = 713_547,
) -> dict[str, Any]:
    """Compute exact Duplicate-Deal Win Score & margin with equal-group and equal-panel weighting.

    Input:
      `deal_margins_by_panel_group[panel][group] = 1D float array` of whole-deal paired margin
      differences (`challenger - reference`), averaged across seat rotations within each deal.
    """
    rng = np.random.default_rng(int(seed))
    panels_out: dict[str, Any] = {}
    panel_means: list[np.ndarray] = []
    panel_boots: list[np.ndarray] = []
    all_vecs: list[np.ndarray] = []
    total_deals = 0

    for panel, grp_map in deal_margins_by_panel_group.items():
        grp_out: dict[str, Any] = {}
        g_means: list[np.ndarray] = []
        g_boots: list[np.ndarray] = []
        p_deals = 0
        for gname in sorted(grp_map.keys()):
            a = np.asarray(grp_map[gname], dtype=np.float64).copy()
            a[np.abs(a) < tie_tol] = 0.0
            ng = len(a)
            if ng == 0:
                continue
            p_deals += ng
            total_deals += ng
            v = np.stack([(a > 0).astype(float), (a == 0).astype(float), (a < 0).astype(float), a, (a > 0) + 0.5 * (a == 0)], axis=1)
            ixr = rng.integers(ng, size=(int(n_boot), ng))
            bs = np.stack([v[ixr, col].mean(axis=1) for col in range(5)], axis=1)
            g_means.append(v.mean(axis=0))
            g_boots.append(bs)
            all_vecs.append(v)
            grp_out[gname] = {
                "n_deals": int(ng),
                "counts_wtl": [int(v[:, 0].sum()), int(v[:, 1].sum()), int(v[:, 2].sum())],
                **_summarize_vec_boot(v, bs),
            }
        if not g_means:
            continue
        pm = np.mean(g_means, axis=0)
        pb = np.mean(g_boots, axis=0)
        panel_means.append(pm)
        panel_boots.append(pb)
        panels_out[panel] = {
            "n_deals": int(p_deals),
            **_summarize_vec_boot(np.stack(g_means, axis=0), pb),
            "groups": grp_out,
        }

    comb = np.vstack(all_vecs) if all_vecs else np.zeros((0, 5), dtype=np.float64)
    overall = _summarize_vec_boot(np.stack(panel_means, axis=0), np.mean(panel_boots, axis=0)) if panel_means else {}
    return {
        "n_deals_total": int(total_deals),
        "counts_wtl": [int(comb[:, 0].sum()), int(comb[:, 1].sum()), int(comb[:, 2].sum())] if len(comb) else [0, 0, 0],
        "overall": overall,
        "panels": panels_out,
    }


def compute_win_score_from_tournament_npz(
    npz_path: Path,
    *,
    challenger_side: int = 1,
    tie_tol: float = 1e-6,
    n_boot: int = 20_000,
    seed: int = 713_547,
) -> dict[str, Any]:
    """Helper to verify exact parity on saved tournament `.npz` traces (`seat_owner`, `pay`, `deal_idx`, `names`)."""
    x = dict(np.load(npz_path))
    owner = x["seat_owner"]
    pay = x["pay"].astype(np.float64)
    other = 1 - int(challenger_side)
    side_c = (pay * (owner == challenger_side)).sum(axis=1) / np.maximum(1, (owner == challenger_side).sum(axis=1))
    side_o = (pay * (owner == other)).sum(axis=1) / np.maximum(1, (owner == other).sum(axis=1))
    mm = side_c - side_o
    ids = x["deal_idx"]
    _, ix = np.unique(ids, return_index=True)
    ns = x["names"][ix]
    m_deal = np.bincount(ids, weights=mm) / np.maximum(1, np.bincount(ids))
    grp_map = {str(g): m_deal[ns == g] for g in np.unique(ns)}
    return compute_duplicate_deal_win_score({"panel": grp_map}, tie_tol=tie_tol, n_boot=n_boot, seed=seed)


# ---------------------------------------------------------------------------
# 2. Full-Match Hearts Victory Probabilities (Exact Parity with Astra's `hearts.py`)
# ---------------------------------------------------------------------------

def _sim_hearts_matches_once(
    scores_n_e_4: np.ndarray,  # (4*n_deals, E, 4) int16; deals ordered [L, R, A, H] x 4 rotations
    goals: tuple[int, ...],
    n_batches: int,
    batch_matches: int,
    rng: np.random.Generator,
    quad_pool_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run coupled match simulation preserving fixed entrant seat & L/R/A/Hold schedule."""
    n_hands, E, _ = scores_n_e_4.shape
    assert n_hands % 16 == 0, f"Expected multiple of 16 hands (4 pass dirs x 4 rotations), got {n_hands}"
    n_quads = n_hands // 16
    goals_arr = np.array([*goals, 30_000], dtype=np.int32)
    G = len(goals)
    max_hands = max(28, int(max(goals) // 4 + 12))

    batch_win = np.zeros((n_batches, E, G), dtype=np.float64)
    batch_len = np.zeros((n_batches, E, G), dtype=np.float64)
    for b in range(n_batches):
        N = int(batch_matches)
        r = rng.integers(4, size=N)
        total = np.zeros((N, E, 4), dtype=np.int32)
        next_goal = np.zeros((N, E), dtype=np.int32)
        fin = np.zeros((N, E, G), dtype=np.float64)
        turns = np.zeros((N, E, G), dtype=np.float64)
        for t in range(max_hands):
            q_draw = rng.integers(n_quads, size=N)
            if quad_pool_idx is not None:
                q_draw = quad_pool_idx[q_draw]
            idx = (4 * q_draw + (t % 4)) * 4 + r
            total += scores_n_e_4[idx]
            high = total.max(axis=2)
            # Loop handles the rare case of crossing a small goal gap cleanly
            while True:
                crossed = high >= goals_arr[next_goal]
                if not crossed.any():
                    break
                ii, jj = np.where(crossed)
                gg = next_goal[ii, jj]
                winning = total[ii, jj]
                win = winning == winning.min(axis=1, keepdims=True)
                fin[ii, jj, gg] = win[np.arange(len(win)), r[ii]] / win.sum(axis=1)
                turns[ii, jj, gg] = t + 1
                next_goal[ii, jj] += 1
            if (next_goal == G).all():
                break
        assert (next_goal == G).all(), f"Match did not terminate within {max_hands} hands!"
        batch_win[b] = fin.mean(axis=0)
        batch_len[b] = turns.mean(axis=0)
    return batch_win.mean(axis=0), batch_win.std(axis=0) / np.sqrt(max(1, n_batches)), batch_len.mean(axis=0)


def simulate_hearts_match_victory(
    scores_by_entrant: dict[str, np.ndarray],
    *,
    goals: tuple[int, ...] = (50, 100, 150),
    n_matches: int = 200_000,
    batch_size: int = 10_000,
    n_deal_boot: int = 200,
    boot_matches_per_rep: int = 4_000,
    seed: int = 19_035,
) -> dict[str, Any]:
    """Compute 1-hand first-place share and full-match victory probabilities (50/100/150 pts) vs L6-v3.

    Preserves entrant seat and L/R/A/Hold pass schedule across each simulated match using coupled draws.
    Explicitly flags that this is a fixed-hand-policy match simulation (no match-score-aware adaptation).
    """
    names = list(scores_by_entrant.keys())
    scores = np.stack([np.asarray(scores_by_entrant[nm], dtype=np.int16) for nm in names], axis=1)  # (H, E, 4)
    H, E, _ = scores.shape
    assert H % 16 == 0, f"Hearts scores length must be multiple of 16 (4 dirs x 4 rots), got {H}"
    rot = np.arange(H) % 4
    own = scores[np.arange(H), :, rot].astype(np.float64)
    margin = (scores.sum(axis=2) - 4.0 * own) / 3.0
    w_mask = scores == scores.min(axis=-1, keepdims=True)
    first_share = w_mask[np.arange(H), :, rot] / w_mask.sum(axis=-1)

    rng = np.random.default_rng(int(seed))
    n_batches = max(1, int(round(n_matches / batch_size)))
    win_p, mc_se, mean_len = _sim_hearts_matches_once(scores, goals, n_batches, batch_size, rng)

    # Deal-resample 95% CIs (resampling 4-direction deal quads with replacement)
    n_quads = H // 16
    boot_wins = np.zeros((max(1, int(n_deal_boot)), E, len(goals)), dtype=np.float64)
    if n_deal_boot > 0:
        for bi in range(int(n_deal_boot)):
            q_idx = rng.integers(n_quads, size=n_quads)
            bw, _, _ = _sim_hearts_matches_once(scores, goals, 1, int(boot_matches_per_rep), rng, quad_pool_idx=q_idx)
            boot_wins[bi] = bw

    entrants_out: dict[str, Any] = {}
    for ei, nm in enumerate(names):
        entry: dict[str, Any] = {
            "mean_margin_pts": round(float(margin[:, ei].mean()), 4),
            "mean_own_penalty_pts": round(float(own[:, ei].mean()), 4),
            "one_hand_first_place_pct": round(float(first_share[:, ei].mean() * 100.0), 3),
            "targets": {},
        }
        for gi, g in enumerate(goals):
            ci_lo, ci_hi = (
                np.quantile(boot_wins[:, ei, gi], [0.025, 0.975]).tolist()
                if n_deal_boot > 0
                else [float(win_p[ei, gi]), float(win_p[ei, gi])]
            )
            entry["targets"][str(g)] = {
                "win_prob_pct": round(float(win_p[ei, gi] * 100.0), 3),
                "mc_se_pct": round(float(mc_se[ei, gi] * 100.0), 4),
                "deal_boot_ci95_pct": [round(ci_lo * 100.0, 3), round(ci_hi * 100.0, 3)],
                "mean_hands": round(float(mean_len[ei, gi]), 2),
            }
        entrants_out[nm] = entry

    return {
        "schema": "utt8-stage-b-hearts-match-sim-v1",
        "simulation_disclaimer": (
            "Fixed-hand-policy match simulation resampling complete 4-player hand score vectors "
            "(preserving fixed entrant seat and L/R/A/Hold pass schedule); policies do not adapt to match score."
        ),
        "n_hands_per_entrant": int(H),
        "n_deals_per_entrant": int(H // 4),
        "n_simulated_matches": int(n_batches * batch_size),
        "n_deal_boot": int(n_deal_boot),
        "goals": [int(g) for g in goals],
        "entrants": entrants_out,
    }


# ---------------------------------------------------------------------------
# 3. Direct 4th-Seat Hearts Moon-Defense Probe
# ---------------------------------------------------------------------------

def _card_penalty_pts(rule: TrickRulesV4, card: int) -> float:
    """Exact penalty points of `card` directly from `rule.card_val` (positive magnitude of negative value)."""
    v = float(rule.card_val[int(card)])
    return -v if v < 0.0 else 0.0


def evaluate_hearts_moon_defense_probe(
    *,
    rules_list: list[TrickRulesV4],
    seeds: list[int],
    moves_list: list[list[int]] | np.ndarray,
    entrant_seats: list[int],
    thresholds: tuple[int, ...] = (13, 17, 20),
) -> dict[str, Any]:
    """Replay recorded Hearts hands via the actual `utt_v7.full.table` C engine and measure 4th-seat moon defense.

    Accepts `moves_list` in the exact `run()` / `eval_r3` recorded format (either `(T, N)` int array or
    list of `N` per-hand move sequences covering PASS steps in `run()` order followed by 52 PLAY cards).

    Triggers whenever:
      - Phase is `PLAY`, acting seat is the entrant, and the entrant is playing 4th to a trick (`trick_len == 3`).
      - Exactly one opponent currently holds >= `thr` penalty points (`others == 0`).
      - That threatening opponent is currently winning the trick (before the 4th card is played).
      - Separately tracks:
          * `actionable`: entrant holds BOTH >=1 legal winning card AND >=1 legal ducking card.
          * `penalty_trick_actionable`: actionable AND taking the trick directly breaks the moon
            (trick already contains >=1 penalty point OR the entrant's winning card adds a penalty point).
          * `zero_penalty_trick_actionable`: actionable on a 0-penalty trick (taking the lead without
            immediately breaking the moon).
          * `impossible_intervention`: threatening opponent holds >= `thr` and is winning the trick,
            but entrant has ZERO legal cards that can win the trick.
    """
    from utt_v4.c_backend import VecUTT4Env

    n_hands = len(rules_list)
    assert len(seeds) == n_hands and len(entrant_seats) == n_hands
    if isinstance(moves_list, np.ndarray) and moves_list.ndim == 2:
        assert moves_list.shape[1] == n_hands
        per_hand_moves = [moves_list[:, i].astype(np.int64).tolist() for i in range(n_hands)]
    else:
        assert len(moves_list) == n_hands
        per_hand_moves = [list(map(int, m)) for m in moves_list]

    norm_rules = [r.normalized() for r in rules_list]
    counts = {
        int(t): {
            "actionable": 0,
            "intervened": 0,
            "penalty_trick_actionable": 0,
            "penalty_trick_intervened": 0,
            "zero_penalty_trick_actionable": 0,
            "zero_penalty_trick_intervened": 0,
            "ducked_threat_shot_moon": 0,
            "impossible_intervention": 0,
        }
        for t in thresholds
    }

    for hi in range(n_hands):
        rl = norm_rules[hi]
        sd = int(seeds[hi])
        es = int(entrant_seats[hi])
        mvs = [a for a in per_hand_moves[hi] if a >= 0]
        if not mvs:
            continue
        cursor = [0]
        pending_duck_checks: list[tuple[int, int]] = []  # (threshold, threat_abs_seat)

        def _replay_cb(phase, turn, ids, seats, env: VecUTT4Env, mask):
            if cursor[0] >= len(mvs):
                raise ValueError(f"Hand {hi}: replay ran past recorded move list ({len(mvs)} moves)")
            act = int(mvs[cursor[0]])
            cursor[0] += 1
            if act < 0 or act >= mask.shape[1] or not bool(mask[0, act]):
                raise ValueError(f"Hand {hi}: illegal recorded action {act} at phase={phase}, turn={turn}")

            if phase == PLAY and int(seats[0]) == es:
                ob = env.get_obs(0, es)
                if int(ob.trick_len) == 3:
                    # `ob.card_score` and `ob.trick_players` are in ABSOLUTE seat order 0..3!
                    abs_pts = [int(round(-float(ob.card_score[p]))) for p in range(4)]
                    nz_abs = [p for p in range(4) if abs_pts[p] > 0]
                    if len(nz_abs) == 1 and nz_abs[0] != es:
                        threat_abs = nz_abs[0]
                        t_pts = abs_pts[threat_abs]

                        lead_card = int(ob.trick_cards[0])
                        lead_suit = lead_card // 13
                        best_abs = int(ob.trick_players[0])
                        best_rank = lead_card % 13
                        trick_pen = _card_penalty_pts(rl, lead_card)
                        for k in range(1, 3):
                            ck = int(ob.trick_cards[k])
                            trick_pen += _card_penalty_pts(rl, ck)
                            if ck // 13 == lead_suit and (ck % 13) > best_rank:
                                best_abs = int(ob.trick_players[k])
                                best_rank = ck % 13

                        if best_abs == threat_abs:
                            legal = [c for c in range(52) if bool(mask[0, c])]
                            can_win = [c for c in legal if (c // 13 == lead_suit and (c % 13) > best_rank)]
                            can_duck = [c for c in legal if c not in can_win]
                            win_breaks_moon = [c for c in can_win if (trick_pen + _card_penalty_pts(rl, c)) > 1e-6]

                            for thr in thresholds:
                                if t_pts < thr:
                                    continue
                                cdict = counts[int(thr)]
                                if not can_win:
                                    cdict["impossible_intervention"] += 1
                                elif can_win and can_duck:
                                    took = act in can_win
                                    cdict["actionable"] += 1
                                    if took:
                                        cdict["intervened"] += 1
                                    else:
                                        pending_duck_checks.append((int(thr), threat_abs))

                                    if win_breaks_moon:
                                        cdict["penalty_trick_actionable"] += 1
                                        if act in win_breaks_moon:
                                            cdict["penalty_trick_intervened"] += 1
                                    else:
                                        cdict["zero_penalty_trick_actionable"] += 1
                                        if took:
                                            cdict["zero_penalty_trick_intervened"] += 1

            return np.array([act], dtype=np.int64)

        e1 = begin([rl], [sd])
        _ml, _pay, moons_arr, _bids = run(e1, [rl], _replay_cb)
        ms = int(moons_arr[0])
        for thr, threat_abs in pending_duck_checks:
            if ms == threat_abs:
                counts[thr]["ducked_threat_shot_moon"] += 1

    out: dict[str, Any] = {}
    for thr in thresholds:
        c = counts[int(thr)]
        act_n = c["actionable"]
        pen_n = c["penalty_trick_actionable"]
        zpen_n = c["zero_penalty_trick_actionable"]
        out[f"threat_{thr}plus"] = {
            "actionable_opportunities": int(act_n),
            "intervened": int(c["intervened"]),
            "intervention_rate_pct": round(100.0 * c["intervened"] / act_n, 2) if act_n > 0 else None,
            "penalty_trick_opportunities": int(pen_n),
            "penalty_trick_intervened": int(c["penalty_trick_intervened"]),
            "direct_moon_break_rate_pct": round(100.0 * c["penalty_trick_intervened"] / pen_n, 2) if pen_n > 0 else None,
            "zero_penalty_trick_opportunities": int(zpen_n),
            "zero_penalty_trick_intervened": int(c["zero_penalty_trick_intervened"]),
            "zero_penalty_take_rate_pct": round(100.0 * c["zero_penalty_trick_intervened"] / zpen_n, 2) if zpen_n > 0 else None,
            "ducked_and_threat_shot_moon": int(c["ducked_threat_shot_moon"]),
            "impossible_interventions": int(c["impossible_intervention"]),
        }
    return out


# ---------------------------------------------------------------------------
# 4. Offline 4-Seat Critic Diagnostics (Fixed 1-Ply Turns 12/24/32 + Opp Diff!)
# ---------------------------------------------------------------------------

def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or float(np.std(a)) < 1e-7 or float(np.std(b)) < 1e-7:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _vrel_to_acting_margin(vrel: np.ndarray, np_a: np.ndarray, tm_a: np.ndarray) -> np.ndarray:
    """Convert per-seat relative payoffs `vrel (N, 4)` into acting-seat competitive margin."""
    out = np.zeros(len(vrel), dtype=np.float32)
    for i in range(len(vrel)):
        n = int(np_a[i])
        if n == 2:
            out[i] = vrel[i, 0] - vrel[i, 1]
        elif n == 4 and bool(tm_a[i]):
            out[i] = 0.5 * (vrel[i, 0] + vrel[i, 2]) - 0.5 * (vrel[i, 1] + vrel[i, 3])
        else:
            out[i] = vrel[i, 0] - float(np.mean(vrel[i, 1:n]))
    return out


@torch.inference_mode()
def evaluate_critic_offline_diagnostics(
    *,
    actor: CardPool13Actor,
    baseline_v2: Pool13SeatBaselineV2,
    arm_d_net: torch.nn.Module | None,
    rules_by_family: dict[str, list[TrickRulesV4]],
    seeds_by_family: dict[str, list[int]],
    device: torch.device,
    sample_turns: tuple[int, ...] = (4, 12, 20, 28, 36),
    sibling_turns: tuple[int, ...] = (12, 24, 32),
    max_states_per_family: int = 128,
    max_sibling_states_per_family: int = 24,
    seed: int = 15_590_000,
) -> dict[str, Any]:
    """Evaluate `Pool13SeatBaselineV2` (and optional `Arm D`) offline on real on-policy trajectories.

    Uses the verified C-bridge helpers from `critic_crossover.py` (100% vectorized, exact PUCT ABI) and
    explicitly fixes the `critic_crossover.py:797` turn-nesting bug by capturing `sibling_turns`
    INDEPENDENTLY of `sample_turns`, so turns 12, 24, and 32 are ALL evaluated!
    """
    from utt_v4.c_backend import (
        UTT4_CL_DIM, UTT4_MAX_CLAUSES, UTT4_PC_DIM, UTT4_PG_DIM, UTT4_PS_DIM,
        UTT4_VC_DIM, UTT4_VG_DIM, UTT4_VS_DIM, VecUTT4Env,
    )
    from utt_v7.full.table import subset
    from utt_v7.scale.view import observation, public
    from utt_v8.fast_rl.critic_crossover import (
        load_critic_bridge_lib,
        rollout_states_to_terminal,
    )
    from utt_v8.fast_rl.eval_fast import _choose_fast_logits

    actor.eval()
    baseline_v2.eval()
    if arm_d_net is not None:
        arm_d_net.eval()

    lib = load_critic_bridge_lib()
    rng = np.random.default_rng(int(seed))
    st_set = set(int(t) for t in sample_turns)
    sib_set = set(int(t) for t in sibling_turns)

    probe_rules: list[TrickRulesV4] = []
    probe_seeds: list[int] = []
    probe_fams: list[str] = []
    for fam in sorted(rules_by_family.keys()):
        for r, sd in zip(rules_by_family[fam], seeds_by_family[fam]):
            probe_rules.append(r.normalized())
            probe_seeds.append(int(sd))
            probe_fams.append(fam)

    if not probe_rules:
        return {"n_states": 0, "by_family": {}, "sibling_ranking_1ply": {"n_total": 0, "by_turn": {}}}

    captured_states: list[tuple[np.ndarray, str, int]] = []
    captured_sib_roots: list[tuple[np.ndarray, str, int]] = []

    def _choose_rec(phase, turn, ids, seats, sub_env, mask):
        a = mask.argmax(1).astype(np.int64)
        ix = np.flatnonzero(mask.sum(1) > 1)
        if len(ix) == 0:
            return a
        sub = subset(sub_env, ix)
        pc, ps, pg, cl, lm, _ = encode(sub, phase, turn)
        obs_sub = observation(sub, seats[ix])
        pub = public(obs_sub, phase)
        z = _choose_fast_logits(actor, phase, pc, ps, pg, cl, lm, pub, device)
        a[ix] = np.where(mask[ix], z, -np.inf).argmax(1)
        if phase == PLAY:
            t_i = int(turn)
            raw_rows = sub._buf.reshape(sub.n, -1)
            # INDEPENDENT checks — fixes the `critic_crossover.py:797` nested-turn bug!
            if t_i in st_set:
                for k_loc, oid in enumerate(ids[ix].tolist()):
                    captured_states.append((raw_rows[k_loc].copy(), probe_fams[oid], t_i))
            if t_i in sib_set:
                for k_loc, oid in enumerate(ids[ix].tolist()):
                    captured_sib_roots.append((raw_rows[k_loc].copy(), probe_fams[oid], t_i))
        return a

    env = begin(probe_rules, probe_seeds)
    run(env, probe_rules, _choose_rec)

    # Balance sampled states across families
    by_f_st: dict[str, list[tuple[np.ndarray, int]]] = defaultdict(list)
    for sb, fm, tn in captured_states:
        by_f_st[fm].append((sb, tn))
    sel_bufs, sel_fams = [], []
    for fm in sorted(by_f_st.keys()):
        arr = by_f_st[fm]
        k = min(int(max_states_per_family), len(arr))
        idxs = rng.choice(len(arr), size=k, replace=False) if len(arr) > k else np.arange(len(arr))
        for j in idxs:
            sel_bufs.append(arr[int(j)][0])
            sel_fams.append(fm)

    N_st = len(sel_bufs)
    if N_st == 0:
        return {"n_states": 0, "by_family": {}, "sibling_ranking_1ply": {"n_total": 0, "by_turn": {}}}
    states_mat = np.ascontiguousarray(np.stack(sel_bufs, axis=0))
    fam_a = np.asarray(sel_fams)

    # Vectorized greedy continuation ground truth on all N_st states
    pay_true_rel, m_true_rel, np_a, tm_a = rollout_states_to_terminal(
        states_mat, actor, device, temperature=0.0, seed=int(seed) + 11,
    )
    m0_true = m_true_rel[:, 0]

    # Encode P+bel at off=0 for Pool13SeatBaselineV2
    zeros_off = np.zeros(N_st, dtype=np.int32)
    pc = np.empty((N_st, 52, UTT4_PC_DIM), dtype=np.float32)
    ps = np.empty((N_st, 4, UTT4_PS_DIM), dtype=np.float32)
    pg = np.empty((N_st, UTT4_PG_DIM), dtype=np.float32)
    pcl = np.empty((N_st, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
    pub = np.empty((N_st, 11), dtype=np.int8)
    bel = np.empty((N_st, 52), dtype=np.uint8)
    lib.c_cb_encode_states_perspective(
        states_mat.ctypes.data, N_st, zeros_off.ctypes.data, 0, 0,
        pc.ctypes.data, ps.ctypes.data, pg.ctypes.data, pcl.ctypes.data, pub.ctypes.data, bel.ctypes.data,
    )
    m0_head, p4_head = eval_baseline_v2_on_p(baseline_v2, actor.rule_encoder, pc, ps, pg, pcl, pub, bel, device)
    p4_derived_m0 = _vrel_to_acting_margin(p4_head, np_a, tm_a)

    armd_vrel = None
    armd_m0 = None
    if arm_d_net is not None:
        vc = np.empty((N_st, 52, UTT4_VC_DIM), dtype=np.float32)
        vs = np.empty((N_st, 4, UTT4_VS_DIM), dtype=np.float32)
        vg = np.empty((N_st, UTT4_VG_DIM), dtype=np.float32)
        vcl = np.empty((N_st, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
        lib.c_cb_encode_states_v(states_mat.ctypes.data, N_st, vc.ctypes.data, vs.ctypes.data, vg.ctypes.data, vcl.ctypes.data)
        armd_vrel = eval_arm_d_on_v(arm_d_net, vc, vs, vg, vcl, device)
        armd_m0 = _vrel_to_acting_margin(armd_vrel, np_a, tm_a)

    def _opp_diff_r(pred4: np.ndarray, mask: np.ndarray) -> float:
        p_diffs, y_diffs = [], []
        for idx in np.flatnonzero(mask):
            n = int(np_a[idx])
            if n < 3 or bool(tm_a[idx]):
                continue
            po = pred4[idx, 1:n]
            yo = pay_true_rel[idx, 1:n]
            p_diffs.extend((po - po.mean()).tolist())
            y_diffs.extend((yo - yo.mean()).tolist())
        return round(_pearson(np.array(p_diffs), np.array(y_diffs)), 4) if len(p_diffs) >= 3 else 0.0

    def _non_acting_mse_r(pred4: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
        ps_l, ys_l = [], []
        for idx in np.flatnonzero(mask):
            n = int(np_a[idx])
            ps_l.extend(pred4[idx, 1:n].tolist())
            ys_l.extend(pay_true_rel[idx, 1:n].tolist())
        if not ps_l:
            return 0.0, 0.0
        pa, ya = np.array(ps_l), np.array(ys_l)
        return round(float(np.mean((pa - ya) ** 2)), 5), round(_pearson(pa, ya), 4)

    all_m = np.ones(N_st, dtype=bool)
    indiv_m = (np_a >= 3) & (tm_a == 0)
    na_mse, na_r = _non_acting_mse_r(p4_head, all_m)

    by_fam: dict[str, Any] = {}
    for fm in sorted(rules_by_family.keys()):
        mask_f = fam_a == fm
        if not mask_f.any():
            continue
        by_fam[fm] = {
            "n_states": int(mask_f.sum()),
            "margin_head_mse": round(float(np.mean((m0_head[mask_f] - m0_true[mask_f]) ** 2)), 5),
            "pay4_derived_m0_mse": round(float(np.mean((p4_derived_m0[mask_f] - m0_true[mask_f]) ** 2)), 5),
            "pay4_opp_diff_r": _opp_diff_r(p4_head, mask_f),
            "arm_d_m0_mse": round(float(np.mean((armd_m0[mask_f] - m0_true[mask_f]) ** 2)), 5) if armd_m0 is not None else None,
            "arm_d_opp_diff_r": _opp_diff_r(armd_vrel, mask_f) if armd_vrel is not None else None,
        }

    # --- Fixed 1-Ply Sibling Action Ranking across ALL `sibling_turns` (12, 24, 32) ---
    by_ft_sib: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    for sb, fm, tn in captured_sib_roots:
        by_ft_sib[(fm, tn)].append(sb)
    per_ft_cap = max(2, int(max_sibling_states_per_family) // max(1, len(sibling_turns)))
    sib_roots_buf, sib_roots_fam, sib_roots_turn = [], [], []
    for (fm, tn) in sorted(by_ft_sib.keys()):
        arr = by_ft_sib[(fm, tn)]
        k = min(per_ft_cap, len(arr))
        idxs = rng.choice(len(arr), size=k, replace=False) if len(arr) > k else np.arange(len(arr))
        for j in idxs:
            sib_roots_buf.append(arr[int(j)])
            sib_roots_fam.append(fm)
            sib_roots_turn.append(tn)

    sib_records: list[dict[str, Any]] = []
    if sib_roots_buf:
        n_sr = len(sib_roots_buf)
        sr_env = VecUTT4Env(n_sr)
        sr_env._buf[:] = np.stack(sib_roots_buf, axis=0).ravel()
        sr_masks, sr_cp, _, _, _, _ = sr_env.get_meta()

        child_bufs, child_parent, child_parent_seat, child_np, child_tm = [], [], [], [], []
        parent_meta: list[tuple[str, int, int]] = []
        for pi in range(n_sr):
            ob = sr_env.get_obs(pi, int(sr_cp[pi]))
            n_p = int(ob.rules.num_players)
            tm_p = int(bool(ob.rules.team_mode))
            leg = np.flatnonzero(sr_masks[pi] > 0).tolist()
            if len(leg) < 2:
                continue
            p_idx = len(parent_meta)
            parent_meta.append((sib_roots_fam[pi], int(sib_roots_turn[pi]), len(leg)))
            # Step each legal card on a batch copy of this parent state
            c_env = VecUTT4Env(len(leg))
            c_env._buf[:] = np.tile(sib_roots_buf[pi], (len(leg), 1)).ravel()
            c_env.step(np.asarray(leg, dtype=np.int32))
            c_rows = c_env._buf.reshape(len(leg), -1)
            for ci in range(len(leg)):
                child_bufs.append(c_rows[ci].copy())
                child_parent.append(p_idx)
                child_parent_seat.append(int(sr_cp[pi]))
                child_np.append(n_p)
                child_tm.append(tm_p)

        if child_bufs:
            C = len(child_bufs)
            c_mat = np.ascontiguousarray(np.stack(child_bufs, axis=0))
            c_env_all = VecUTT4Env(C)
            c_env_all._buf[:] = c_mat.ravel()
            _, c_cp, _, c_done, _, _ = c_env_all.get_meta()
            c_np_a = np.asarray(child_np, dtype=np.int32)
            c_tm_a = np.asarray(child_tm, dtype=np.int32)
            c_pseat = np.asarray(child_parent_seat, dtype=np.int32)

            # Ground-truth terminal continuation from every child state
            c_pay_rel, _, _, _ = rollout_states_to_terminal(c_mat, actor, device, temperature=0.0, seed=int(seed) + 29)
            # Rotate child's `c_cp`-relative payoffs back to `c_pseat` perspective!
            def _to_parent_margin(v_rel_child: np.ndarray) -> np.ndarray:
                out_m = np.zeros(C, dtype=np.float32)
                for i in range(C):
                    n = int(c_np_a[i])
                    off_p = (int(c_pseat[i]) - int(c_cp[i])) % n
                    v_p = np.zeros(4, dtype=np.float32)
                    for k in range(n):
                        v_p[k] = v_rel_child[i, (off_p + k) % n]
                    out_m[i] = float(_vrel_to_acting_margin(v_p[None], c_np_a[i : i + 1], c_tm_a[i : i + 1])[0])
                return out_m

            c_m_true = _to_parent_margin(c_pay_rel)
            c_zoff = np.zeros(C, dtype=np.int32)
            cpc = np.empty((C, 52, UTT4_PC_DIM), dtype=np.float32)
            cps = np.empty((C, 4, UTT4_PS_DIM), dtype=np.float32)
            cpg = np.empty((C, UTT4_PG_DIM), dtype=np.float32)
            ccl = np.empty((C, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
            cpub = np.empty((C, 11), dtype=np.int8)
            cbel = np.empty((C, 52), dtype=np.uint8)
            lib.c_cb_encode_states_perspective(
                c_mat.ctypes.data, C, c_zoff.ctypes.data, 0, 0,
                cpc.ctypes.data, cps.ctypes.data, cpg.ctypes.data, ccl.ctypes.data, cpub.ctypes.data, cbel.ctypes.data,
            )
            cm0, cp4 = eval_baseline_v2_on_p(baseline_v2, actor.rule_encoder, cpc, cps, cpg, ccl, cpub, cbel, device)
            v_sc = acting_margin_to_puct_vrel(cm0, c_np_a, c_tm_a)
            v_hyb, n_gt2 = hybrid_scalar_and_pay4_opp_to_vrel(cm0, cp4, c_np_a, c_tm_a)
            # On terminal children (`c_done > 0`), all critics see exact terminal payoff!
            done_m = c_done > 0
            v_p4_use = np.where(done_m[:, None], c_pay_rel, np.clip(cp4, -1.0, 1.0))
            v_sc_use = np.where(done_m[:, None], c_pay_rel, v_sc)
            v_hyb_use = np.where(done_m[:, None], c_pay_rel, v_hyb)
            c_m_pay4 = _to_parent_margin(v_p4_use)
            c_m_sc = _to_parent_margin(v_sc_use)
            c_m_hyb = _to_parent_margin(v_hyb_use)

            c_m_armd = None
            if arm_d_net is not None:
                cvc = np.empty((C, 52, UTT4_VC_DIM), dtype=np.float32)
                cvs = np.empty((C, 4, UTT4_VS_DIM), dtype=np.float32)
                cvg = np.empty((C, UTT4_VG_DIM), dtype=np.float32)
                cvcl = np.empty((C, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
                lib.c_cb_encode_states_v(c_mat.ctypes.data, C, cvc.ctypes.data, cvs.ctypes.data, cvg.ctypes.data, cvcl.ctypes.data)
                cav = eval_arm_d_on_v(arm_d_net, cvc, cvs, cvg, cvcl, device)
                c_m_armd = _to_parent_margin(np.where(done_m[:, None], c_pay_rel, cav))

            cp_arr = np.asarray(child_parent, dtype=np.int32)
            for p_idx, (fm, tn, n_leg) in enumerate(parent_meta):
                rows = np.flatnonzero(cp_arr == p_idx)
                mt = c_m_true[rows]
                sib_records.append({
                    "family": fm,
                    "turn": int(tn),
                    "n_legal": int(n_leg),
                    "regret_pay4": float(mt.max() - mt[int(np.argmax(c_m_pay4[rows]))]),
                    "regret_scalar": float(mt.max() - mt[int(np.argmax(c_m_sc[rows]))]),
                    "regret_hybrid": float(mt.max() - mt[int(np.argmax(c_m_hyb[rows]))]),
                    "regret_arm_d": float(mt.max() - mt[int(np.argmax(c_m_armd[rows]))]) if c_m_armd is not None else None,
                    "n_span_gt2": int(n_gt2),
                })

    sib_by_turn: dict[str, Any] = {}
    for t_val in sibling_turns:
        sub_r = [sr for sr in sib_records if sr["turn"] == int(t_val)]
        sib_by_turn[str(t_val)] = {
            "n_states": len(sub_r),
            "regret_pay4": round(float(np.mean([s["regret_pay4"] for s in sub_r])), 5) if sub_r else None,
            "regret_scalar": round(float(np.mean([s["regret_scalar"] for s in sub_r])), 5) if sub_r else None,
            "regret_hybrid": round(float(np.mean([s["regret_hybrid"] for s in sub_r])), 5) if sub_r else None,
            "regret_arm_d": round(float(np.mean([s["regret_arm_d"] for s in sub_r])), 5) if (sub_r and sub_r[0]["regret_arm_d"] is not None) else None,
        }

    return {
        "n_states": int(N_st),
        "acting_margin_head_mse": round(float(np.mean((m0_head - m0_true) ** 2)), 5),
        "acting_margin_head_r": round(_pearson(m0_head, m0_true), 4),
        "pay4_derived_m0_mse": round(float(np.mean((p4_derived_m0 - m0_true) ** 2)), 5),
        "pay4_derived_m0_r": round(_pearson(p4_derived_m0, m0_true), 4),
        "pay4_non_acting_mse": na_mse,
        "pay4_non_acting_r": na_r,
        "pay4_opp_diff_r_indiv": _opp_diff_r(p4_head, indiv_m),
        "arm_d_m0_mse": round(float(np.mean((armd_m0 - m0_true) ** 2)), 5) if armd_m0 is not None else None,
        "arm_d_opp_diff_r_indiv": _opp_diff_r(armd_vrel, indiv_m) if armd_vrel is not None else None,
        "by_family": by_fam,
        "sibling_ranking_1ply": {
            "n_total": len(sib_records),
            "regret_pay4": round(float(np.mean([s["regret_pay4"] for s in sib_records])), 5) if sib_records else None,
            "regret_scalar": round(float(np.mean([s["regret_scalar"] for s in sib_records])), 5) if sib_records else None,
            "regret_hybrid": round(float(np.mean([s["regret_hybrid"] for s in sib_records])), 5) if sib_records else None,
            "regret_arm_d": round(float(np.mean([s["regret_arm_d"] for s in sib_records])), 5) if (sib_records and sib_records[0]["regret_arm_d"] is not None) else None,
            "by_turn": sib_by_turn,
        },
    }

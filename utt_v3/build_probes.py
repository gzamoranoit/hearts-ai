"""Build tiny (~25 KB total) strictly read-only Zero-Shot Probe transcript files for UTT v3.

Creates:
  1. utt_v3/probe_hearts_v3.npz    — 120 Standard Hearts hands from L6-v3(N=200), seed=7777
                                     (reuses the exact deals/actions of Phase 2.1 for 100% apples-to-apples
                                      V_mse & P_top1 comparison, PLUS BeliefHead & L6-v3 Pass_top3 probes!)
  2. utt_v3/probe_spades2v2_v3.npz — 120 2v2 Spades hands from NoNN(N=400), seed=8888
                                     (exact deals/actions of Phase 2.1, PLUS BeliefHead probe!)
  3. utt_v3/probe_ohhell_v3.npz    — 120 Oh Hell (H=7, 4p, screw_dealer, face-up trump indicator, 24-card stub)
                                     hands played by UTT3-Rollout(NoNN, N=400) + rollout-backed bids, seed=9999.

These files store ONLY initial deals + transcripts and are NEVER trained on.
`replay_probe_v3()` replays all 3 through `VecUTT3Env(1)` in ~0.3s on any OS/GPU.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utt_v3.c_backend import (
    VecUTT3Env,
    c_utt3_rollout_puct_act,
    rules_v3_to_c,
)
from utt_v3.rules import (
    HEARTS_V3,
    OH_HELL_H7_V3,
    SPADES_2V2_V3,
    TrickRulesV3,
)


def _rollout_bid_ohhell(
    base_rules: TrickRulesV3,
    deal: list[list[int]],
    starter: int,
    seat: int,
    prev_bids: list[int],
    rng: np.random.Generator,
    n_rollouts: int = 16,
) -> int:
    """Choose a realistic Oh Hell bid for `seat` via fast Monte Carlo rollouts."""
    hs = base_rules.hand_size
    np_ = base_rules.num_players
    legal = []
    for cand in range(hs + 1):
        if base_rules.screw_dealer and seat == np_ - 1 and (sum(prev_bids) + cand == hs):
            continue
        legal.append(cand)

    # Estimate expected tricks won by `seat` using random-rollout completions (determinized opponent hands)
    known = set(deal[seat])
    if base_rules.trump_indicator_card >= 0:
        known.add(base_rules.trump_indicator_card)
    unknown = [c for c in range(52) if c not in known]

    env = VecUTT3Env(1)
    best_bid = legal[0]
    best_ev = -1e9

    # Sample `n_rollouts` random playouts once, then evaluate exact Oh Hell contract reward for every legal bid!
    tricks_won_samples = np.zeros(n_rollouts, dtype=np.int32)
    dummy_rules = replace(base_rules, bids=(0, 0, 0, 0))
    for w in range(n_rollouts):
        perm = rng.permutation(unknown)
        w_deal = [list(deal[seat]) if p == seat else [] for p in range(np_)]
        idx = 0
        for p in range(np_):
            if p == seat:
                continue
            w_deal[p] = sorted(int(c) for c in perm[idx : idx + hs])
            idx += hs
        env.reset_from_hands(dummy_rules, [w_deal], starters=[starter])
        while True:
            mask, pl, _, done, _, _ = env.get_meta()
            if done[0]:
                break
            leg = np.flatnonzero(mask[0])
            mv = int(leg[int(rng.integers(0, len(leg)))])
            env.step([mv])
        obs_end = env.get_obs(0, seat)
        tricks_won_samples[w] = int(obs_end.tricks_won[seat])

    cl = base_rules.clauses[0]
    for b in legal:
        evs = np.where(
            tricks_won_samples == b,
            cl.value + cl.per_trick * b,
            -cl.penalty_per_off * np.abs(tricks_won_samples - b),
        )
        ev = float(evs.mean())
        if ev > best_ev:
            best_ev = ev
            best_bid = b
    return best_bid


def build_ohhell_probe_file(out_path: Path, n_hands: int = 120, seed: int = 9999) -> None:
    rng = np.random.default_rng(seed)
    hs = OH_HELL_H7_V3.hand_size
    np_ = OH_HELL_H7_V3.num_players
    hands_arr = np.zeros((n_hands, np_, hs), dtype=np.uint8)
    starters = np.zeros((n_hands,), dtype=np.uint8)
    trump_cards = np.zeros((n_hands,), dtype=np.uint8)
    bids_arr = np.zeros((n_hands, 4), dtype=np.int8)
    actions_arr = np.full((n_hands, np_ * hs), 255, dtype=np.uint8)

    env = VecUTT3Env(1)
    for h in range(n_hands):
        deck = rng.permutation(52)
        deal = [sorted(int(c) for c in deck[p * hs : (p + 1) * hs]) for p in range(np_)]
        tc = int(deck[np_ * hs])
        st_p = int(h % np_)
        for p in range(np_):
            hands_arr[h, p] = deal[p]
        starters[h] = st_p
        trump_cards[h] = tc

        r_base = replace(
            OH_HELL_H7_V3,
            trump_suit=tc // 13,
            trump_indicator_card=tc,
            bids=(-1, -1, -1, -1),
        ).normalized()

        # Sequential bidding starting at seat 0..3 (matching C self-play order)
        chosen_bids: list[int] = []
        for s in range(np_):
            b = _rollout_bid_ohhell(r_base, deal, st_p, s, chosen_bids, rng, n_rollouts=20)
            chosen_bids.append(b)
        bids_arr[h] = chosen_bids
        r_play = r_base.with_bids(tuple(chosen_bids))

        env.reset_from_hands(r_play, [deal], starters=[st_p])
        for ply in range(np_ * hs):
            mask, pl, _, done, _, _ = env.get_meta()
            if done[0]:
                break
            p = int(pl[0])
            leg = np.flatnonzero(mask[0])
            if len(leg) == 1:
                mv = int(leg[0])
            else:
                obs = env.get_obs(0, p)
                mv = c_utt3_rollout_puct_act(
                    obs, 300,
                    c_puct=1.25, fpu_reduction=0.08, endgame_tricks_left=3, endgame_worlds=24,
                    seed=int(rng.integers(1, 1 << 60)),
                )
                if mv not in leg:
                    mv = int(leg[0])
            actions_arr[h, ply] = mv
            env.step([mv])

    np.savez_compressed(
        out_path,
        hands=hands_arr,
        starters=starters,
        trump_cards=trump_cards,
        bids=bids_arr,
        actions=actions_arr,
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {n_hands} Oh Hell H=7 hands)")


def copy_phase2_probes() -> None:
    """Copy Phase 2.1's exact read-only Hearts & 2v2 Spades transcripts into utt_v3/ for apples-to-apples tracking."""
    pairs = [
        (ROOT / "utt" / "probe_hearts_readonly.npz", ROOT / "utt_v3" / "probe_hearts_v3.npz"),
        (ROOT / "utt" / "probe_spades2v2_readonly.npz", ROOT / "utt_v3" / "probe_spades2v2_v3.npz"),
    ]
    for src, dst in pairs:
        if not src.exists():
            raise FileNotFoundError(f"Missing Phase 2 probe transcript: {src}")
        shutil.copy2(src, dst)
        print(f"Copied {src.name} -> {dst} ({dst.stat().st_size / 1024:.1f} KB)")


def replay_probe_v3(
    npz_path: Path,
    rules_base: TrickRulesV3,
    *,
    has_pass: bool = False,
    is_ohhell: bool = False,
) -> dict[str, np.ndarray]:
    """Replay a tiny probe transcript through VecUTT3Env(1) to build read-only V, P, Belief, and Pass tensors."""
    data = np.load(npz_path)
    hands_arr = data["hands"]
    actions_arr = data["actions"]
    n_hands = len(hands_arr)
    pass_dirs = data["pass_dirs"] if has_pass else np.zeros(n_hands, dtype=np.uint8)
    starters = data["starters"] if "starters" in data else np.zeros(n_hands, dtype=np.uint8)
    n_actions = data["n_actions"] if "n_actions" in data else np.full(n_hands, actions_arr.shape[1], dtype=np.uint8)
    trump_cards = data["trump_cards"] if is_ohhell else None
    bids_arr = data["bids"] if is_ohhell else None

    np_ = rules_base.num_players
    hs = rules_base.hand_size
    total_plays = np_ * hs
    # Sample ~7 evenly spaced play plies for V snapshots (matches Phase 2.1's exact plies for 52-card hands!)
    if total_plays == 52:
        v_plies = {0, 8, 16, 24, 32, 40, 44}
    else:
        v_plies = set(int(round(k * (total_plays - np_) / 6.0)) for k in range(7))

    env = VecUTT3Env(1)
    vc_l, vs_l, vg_l, vcl_l, vy_l, vmask_l = [], [], [], [], [], []
    pc_l, ps_l, pg_l, pcl_l, pm_l, pa_l, pbel_l = [], [], [], [], [], [], []
    pass_pc_l, pass_ps_l, pass_pg_l, pass_pcl_l, pass_hm_l, pass_tgt_l = [], [], [], [], [], []

    for h in range(n_hands):
        r = rules_base
        if has_pass:
            pd = int(pass_dirs[h])
            r = replace(r, pass_direction=pd, pass_count=3 if pd != 0 else 0)
        if is_ohhell:
            tc = int(trump_cards[h])
            bd = tuple(int(x) for x in bids_arr[h])
            r = replace(r, trump_suit=tc // 13, trump_indicator_card=tc, bids=bd).normalized()

        deal = [hands_arr[h, p].tolist() for p in range(np_)]
        env.reset_from_hands(r, [deal], starters=[int(starters[h])])

        h_snaps: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
        play_ply = 0
        pass_seen_seat: set[int] = set()
        pass_cards_by_seat: dict[int, list[int]] = {}
        pass_feat_by_seat: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        for ai in range(int(n_actions[h])):
            mask, pl, ph, done, _, _ = env.get_meta()
            if done[0]:
                break
            p = int(pl[0])
            mv = int(actions_arr[h, ai])
            if ph[0] == 1:
                if p not in pass_seen_seat:
                    pass_seen_seat.add(p)
                    pc, ps, pg, pcl, pm, _ = env.encode_p()
                    pass_feat_by_seat[p] = (pc[0].copy(), ps[0].copy(), pg[0].copy(), pcl[0].copy(), pm[0].copy())
                    pass_cards_by_seat[p] = []
                pass_cards_by_seat[p].append(mv)
            else:
                if int(mask[0].sum()) > 1:
                    pc, ps, pg, pcl, pm, bel = env.encode_p()
                    pc_l.append(pc[0].copy())
                    ps_l.append(ps[0].copy())
                    pg_l.append(pg[0].copy())
                    pcl_l.append(pcl[0].copy())
                    pm_l.append(pm[0].copy())
                    pa_l.append(mv)
                    pbel_l.append(bel[0].copy())
                if play_ply in v_plies:
                    vc, vs, vg, vcl = env.encode_v()
                    h_snaps.append((vc[0].copy(), vs[0].copy(), vg[0].copy(), vcl[0].copy(), p))
                play_ply += 1
            env.step([mv])

        for p, cards in pass_cards_by_seat.items():
            if len(cards) == r.pass_count and r.pass_count > 0:
                pc0, ps0, pg0, pcl0, hm0 = pass_feat_by_seat[p]
                tgt = np.zeros(52, dtype=np.float32)
                for c in cards:
                    tgt[c] = 1.0 / len(cards)
                pass_pc_l.append(pc0)
                pass_ps_l.append(ps0)
                pass_pg_l.append(pg0)
                pass_pcl_l.append(pcl0)
                pass_hm_l.append(hm0)
                pass_tgt_l.append(tgt)

        _, _, _, _, _, rew = env.get_meta()
        for vc0, vs0, vg0, vcl0, ref in h_snaps:
            vc_l.append(vc0)
            vs_l.append(vs0)
            vg_l.append(vg0)
            vcl_l.append(vcl0)
            vy_l.append([rew[0, (ref + off) % np_] if off < np_ else 0.0 for off in range(4)])
            vmask_l.append([1.0 if off < np_ else 0.0 for off in range(4)])

    out = {
        "vc": np.asarray(vc_l, dtype=np.float32),
        "vs": np.asarray(vs_l, dtype=np.float32),
        "vg": np.asarray(vg_l, dtype=np.float32),
        "vcl": np.asarray(vcl_l, dtype=np.float32),
        "vy": np.asarray(vy_l, dtype=np.float32),
        "vmask": np.asarray(vmask_l, dtype=np.float32),
        "pc": np.asarray(pc_l, dtype=np.float32),
        "ps": np.asarray(ps_l, dtype=np.float32),
        "pg": np.asarray(pg_l, dtype=np.float32),
        "pcl": np.asarray(pcl_l, dtype=np.float32),
        "pm": np.asarray(pm_l, dtype=np.uint8),
        "pa": np.asarray(pa_l, dtype=np.int64),
        "pbel": np.asarray(pbel_l, dtype=np.uint8),
    }
    if pass_pc_l:
        out["pass_pc"] = np.asarray(pass_pc_l, dtype=np.float32)
        out["pass_ps"] = np.asarray(pass_ps_l, dtype=np.float32)
        out["pass_pg"] = np.asarray(pass_pg_l, dtype=np.float32)
        out["pass_pcl"] = np.asarray(pass_pcl_l, dtype=np.float32)
        out["pass_hm"] = np.asarray(pass_hm_l, dtype=np.uint8)
        out["pass_tgt"] = np.asarray(pass_tgt_l, dtype=np.float32)
    return out


if __name__ == "__main__":
    copy_phase2_probes()
    build_ohhell_probe_file(ROOT / "utt_v3" / "probe_ohhell_v3.npz", n_hands=120, seed=9999)
    hp = replay_probe_v3(ROOT / "utt_v3" / "probe_hearts_v3.npz", HEARTS_V3, has_pass=True)
    sp = replay_probe_v3(ROOT / "utt_v3" / "probe_spades2v2_v3.npz", SPADES_2V2_V3)
    oh = replay_probe_v3(ROOT / "utt_v3" / "probe_ohhell_v3.npz", OH_HELL_H7_V3, is_ohhell=True)
    print(
        f"Verified all 3 probes:\n"
        f"  Hearts:    V={len(hp['vc'])}, P={len(hp['pc'])}, Pass={len(hp.get('pass_pc', []))}, "
        f"BelValid={(hp['pbel'] < 4).sum()}\n"
        f"  Spades2v2: V={len(sp['vc'])}, P={len(sp['pc'])}, BelValid={(sp['pbel'] < 4).sum()}\n"
        f"  OhHellH7:  V={len(oh['vc'])}, P={len(oh['pc'])}, BelValid={(oh['pbel'] < 4).sum()}, "
        f"UndealtCls={(oh['pbel'] == 3).sum()}"
    )

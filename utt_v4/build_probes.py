"""Read-Only Zero-Shot Probes for UTT v4 (All 4 Held-Out Games, Never Trained On).

1. utt_v4/probe_hearts_v4.npz         — 100 Hearts hands from L6-v3(N=400), with 3-card passing
2. utt_v4/probe_spades2v2_v4.npz      — 120 2v2 Spades hands from NoNN(N=400)
3. utt_v4/probe_ohhell_v4.npz         — 120 Oh Hell (H=7, 4p, screw_dealer, 24-stub) hands
4. utt_v4/probe_combo_playonly_v4.npz — 120 Combo+Parity (H=10, matched pass) hands from NoNN(N=400)

Replayed cleanly through `VecUTT4Env(1)` in ~0.4s to extract exact v4 features (+5 chrono dims).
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

from utt_v4.c_backend import VecUTT4Env
from utt_v4.rules import (
    CUSTOM_COMBO_PARITY_V4,
    HEARTS_V4,
    OH_HELL_H7_V4,
    SPADES_2V2_V4,
    TrickRulesV4,
)


def install_readonly_probes_v4(combo_src: Path | None = None) -> None:
    dst_dir = ROOT / "utt_v4"
    pairs = [
        (ROOT / "utt_v3" / "probe_hearts_v3.npz", dst_dir / "probe_hearts_v4.npz"),
        (ROOT / "utt_v3" / "probe_spades2v2_v3.npz", dst_dir / "probe_spades2v2_v4.npz"),
        (ROOT / "utt_v3" / "probe_ohhell_v3.npz", dst_dir / "probe_ohhell_v4.npz"),
    ]
    if combo_src is not None and combo_src.exists():
        pairs.append((combo_src, dst_dir / "probe_combo_playonly_v4.npz"))
    for src, dst in pairs:
        if not src.exists():
            raise FileNotFoundError(f"Missing source probe: {src}")
        shutil.copy2(src, dst)
        print(f"Installed {dst.name} ({dst.stat().st_size / 1024:.1f} KB)")


def replay_probe_v4(
    npz_path: Path,
    rules_base: TrickRulesV4,
    *,
    has_pass: bool = False,
    is_ohhell: bool = False,
) -> dict[str, np.ndarray]:
    """Replay a read-only probe transcript through VecUTT4Env(1) to extract V, P, Belief, and Pass tensors."""
    data = np.load(npz_path)
    hands_arr = data["hands"] if "hands" in data else data["deals"]
    actions_arr = data["actions"]
    n_hands = len(hands_arr)
    pass_dirs = data["pass_dirs"] if "pass_dirs" in data else np.full(n_hands, rules_base.pass_direction if has_pass else 0, dtype=np.uint8)
    starters = data["starters"] if "starters" in data else np.zeros(n_hands, dtype=np.uint8)
    n_actions = data["n_actions"] if "n_actions" in data else np.full(n_hands, actions_arr.shape[1], dtype=np.uint8)
    passes = data["passes"] if "passes" in data else None
    trump_cards = data["trump_cards"] if (is_ohhell and "trump_cards" in data) else None
    bids_arr = data["bids"] if (is_ohhell and "bids" in data) else None

    np_ = rules_base.num_players
    hs = rules_base.hand_size
    total_plays = np_ * hs
    if total_plays == 52:
        v_plies = {0, 8, 16, 24, 32, 40, 44}
    else:
        v_plies = set(int(round(k * (total_plays - np_) / 6.0)) for k in range(7))

    env = VecUTT4Env(1)
    vc_l, vs_l, vg_l, vcl_l, vy_l, vmask_l = [], [], [], [], [], []
    pc_l, ps_l, pg_l, pcl_l, pm_l, pa_l, pbel_l = [], [], [], [], [], [], []
    pass_pc_l, pass_ps_l, pass_pg_l, pass_pcl_l, pass_hm_l, pass_tgt_l = [], [], [], [], [], []
    bid_pc_l, bid_ps_l, bid_pg_l, bid_pcl_l, bid_mask_l, bid_tgt_l = [], [], [], [], [], []

    for h in range(n_hands):
        r = rules_base
        if has_pass:
            pd = int(pass_dirs[h])
            r = replace(r, pass_direction=pd, pass_count=rules_base.pass_count if pd != 0 else 0).normalized()
        deal = [[int(c) for c in hands_arr[h, p] if int(c) >= 0] for p in range(np_)]
        if is_ohhell and trump_cards is not None and bids_arr is not None:
            tc = int(trump_cards[h])
            bd = tuple(int(x) for x in bids_arr[h])
            # Extract zero-shot BidHead probe states (sequential seats 0..np-1 before each bid!)
            cur_b = [-1, -1, -1, -1]
            for bs_seat in range(np_):
                r_pre = replace(rules_base, trump_suit=tc // 13, trump_indicator_card=tc, bids=tuple(cur_b)).normalized()
                # Rotate deal so bs_seat is seat 0 when encoding via env.encode_p() (or step-less get_obs? No: encode_p uses current_player! So set starter=bs_seat? Wait: starter is Trick 0 leader!)
                # Actually encode_p_batch encodes current_player; keep exact starter by rotating seat in rules? Even simpler: use starter=bs_seat ONLY if bs_seat==starters[h], or skip starter distortion:
                # In Oh Hell, seat 0..3 bid sequentially; let's record seat == starters[h] where current_player == bs_seat cleanly!
                if bs_seat == int(starters[h]):
                    env.reset_from_hands(r_pre, [deal], starters=[int(starters[h])])
                    pc_b, ps_b, pg_b, pcl_b, _, _ = env.encode_p()
                    bm = np.zeros(14, dtype=np.uint8)
                    prev_sum = sum(cur_b[:bs_seat])
                    for cand in range(hs + 1):
                        if r_pre.screw_dealer and bs_seat == np_ - 1 and (prev_sum + cand == hs):
                            continue
                        bm[cand] = 1
                    bid_pc_l.append(pc_b[0].copy()); bid_ps_l.append(ps_b[0].copy())
                    bid_pg_l.append(pg_b[0].copy()); bid_pcl_l.append(pcl_b[0].copy())
                    bid_mask_l.append(bm); bid_tgt_l.append(bd[bs_seat])
                cur_b[bs_seat] = bd[bs_seat]
            r = replace(r, trump_suit=tc // 13, trump_indicator_card=tc, bids=bd).normalized()

        env.reset_from_hands(r, [deal], starters=[int(starters[h])])

        # Step separate matched passes if stored in `passes` (e.g., probe_combo_playonly_v4.npz)
        if has_pass and passes is not None and r.pass_count > 0 and r.pass_direction != 0:
            p_idx = [0, 0, 0, 0]
            while True:
                _, pl, ph, _, _, _ = env.get_meta()
                if ph[0] != 1:
                    break
                p = int(pl[0])
                env.step([int(passes[h, p, p_idx[p]])])
                p_idx[p] += 1

        h_snaps: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
        play_ply = 0
        pass_seen_seat: set[int] = set()
        pass_cards_by_seat: dict[int, list[int]] = {}
        pass_feat_by_seat: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        for ai in range(int(n_actions[h])):
            mv = int(actions_arr[h, ai])
            if mv < 0:
                break
            mask, pl, ph, done, _, _ = env.get_meta()
            if done[0]:
                break
            p = int(pl[0])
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
    if bid_pc_l:
        out["bid_pc"] = np.asarray(bid_pc_l, dtype=np.float32)
        out["bid_ps"] = np.asarray(bid_ps_l, dtype=np.float32)
        out["bid_pg"] = np.asarray(bid_pg_l, dtype=np.float32)
        out["bid_pcl"] = np.asarray(bid_pcl_l, dtype=np.float32)
        out["bid_mask"] = np.asarray(bid_mask_l, dtype=np.uint8)
        out["bid_tgt"] = np.asarray(bid_tgt_l, dtype=np.int64)
    return out


if __name__ == "__main__":
    combo_p = Path("/Users/gasparzamorano/.gemini/antigravity/brain/683f5d81-5210-4feb-9dd2-9a18c89f8bb2/scratch/v4_bakeoff/probe_combo_playonly_v4.npz")
    install_readonly_probes_v4(combo_p)
    for label, fn, r, hp, io in [
        ("HEARTS", "probe_hearts_v4.npz", HEARTS_V4, True, False),
        ("SP2v2", "probe_spades2v2_v4.npz", SPADES_2V2_V4, False, False),
        ("OHHELL", "probe_ohhell_v4.npz", OH_HELL_H7_V4, False, True),
        ("COMBO-PLAYONLY", "probe_combo_playonly_v4.npz", CUSTOM_COMBO_PARITY_V4, True, False),
    ]:
        pr = replay_probe_v4(ROOT / "utt_v4" / fn, r, has_pass=hp, is_ohhell=io)
        print(f"  Verified {label:14s}: V={len(pr['vc'])}, P={len(pr['pc'])}, pass={len(pr.get('pass_pc', []))}")

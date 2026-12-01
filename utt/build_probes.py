"""Build tiny (~15 KB) strictly read-only Zero-Shot Probe transcript files for Colab & local monitoring.

Creates:
  1. utt/probe_hearts_readonly.npz   — 120 Standard Hearts hands played by L6-v3(N=200), seed=7777
  2. utt/probe_spades2v2_readonly.npz — 120 2v2 Spades hands played by UTT-Rollout(NoNN, N=400), seed=8888

These files store ONLY initial deals + move transcripts (~15 KB total!) and are NEVER trained on.
`load_probe_tensors()` replays them through `VecUTTEnv(1)` in ~0.2s on any OS/GPU!
"""

from __future__ import annotations

from pathlib import Path
import random
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hearts_ai.agents.nnue_bot import NNUEPV3Agent
from hearts_ai.engine import HeartsEngine
from utt.c_backend import UTTObsC, VecUTTEnv, c_utt_puct_act, rules_to_c
from utt.rules import HEARTS_RULES, SPADES_RULES, TrickRules


def build_hearts_probe_file(out_path: Path, n_hands: int = 120, seed: int = 7777) -> None:
    ckpt = torch.load(ROOT / "models" / "l6_v3.pt", map_location="cpu", weights_only=False)
    agents = [
        NNUEPV3Agent(ckpt["v_bytes"], ckpt["p_bytes"], ckpt["pass_flat"], num_iterations=200, pass_worlds=16)
        for _ in range(4)
    ]
    rng = random.Random(seed)

    hands_arr = np.zeros((n_hands, 4, 13), dtype=np.uint8)
    pass_dirs = np.zeros((n_hands,), dtype=np.uint8)
    actions_arr = np.full((n_hands, 64), 255, dtype=np.uint8)
    n_actions = np.zeros((n_hands,), dtype=np.uint8)

    for h in range(n_hands):
        pd = h & 3
        st = HeartsEngine.reset(rng=rng, pass_direction=pd)
        pass_dirs[h] = pd
        for p in range(4):
            hands_arr[h, p] = sorted(st.hands[p])

        ai = 0
        while not st.done:
            p = st.current_player
            obs = HeartsEngine.observe(st, p)
            legal = HeartsEngine.legal_cards(st)
            lm = [False] * 52
            for c in legal:
                lm[c] = True
            mv = agents[p].act(obs, lm, rng)
            actions_arr[h, ai] = mv
            ai += 1
            st, _ = HeartsEngine.step(st, mv)
        n_actions[h] = ai

    np.savez_compressed(
        out_path,
        hands=hands_arr,
        pass_dirs=pass_dirs,
        actions=actions_arr,
        n_actions=n_actions,
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {n_hands} L6-v3 Hearts hands)")


def build_spades2v2_probe_file(out_path: Path, n_hands: int = 120, seed: int = 8888) -> None:
    rng = np.random.default_rng(seed)
    hands_arr = np.zeros((n_hands, 4, 13), dtype=np.uint8)
    starters = np.zeros((n_hands,), dtype=np.uint8)
    actions_arr = np.full((n_hands, 52), 255, dtype=np.uint8)

    # Play 120 2v2 Spades hands with universal UTT-Rollout(NoNN, N=400) + Max^n@9
    env = VecUTTEnv(1)
    for h in range(n_hands):
        deck = rng.permutation(52)
        deal = [sorted(deck[p * 13 : (p + 1) * 13].tolist()) for p in range(4)]
        st_p = int(h & 3)
        for p in range(4):
            hands_arr[h, p] = deal[p]
        starters[h] = st_p
        env.reset_from_hands(SPADES_RULES, [deal], starters=[st_p])

        # Track state in Python mirrors for obs construction? Easier: use c_utt_puct_act via obs!
        # Even simpler: maintain minimal UTTObsC mirror from env debug + hands/played
        hands_m = [0, 0, 0, 0]
        for p in range(4):
            for c in deal[p]:
                hands_m[p] |= 1 << c
        played = 0
        comp = [0, 0, 0, 0]
        tw = [0, 0, 0, 0]
        voids = [0, 0, 0, 0]
        cur_tp: list[int] = []
        cur_tc: list[int] = []
        t_leader = st_p
        t_idx = 0
        broken = 0

        for ply in range(52):
            mask, pl, _, _, _, _ = env.get_meta()
            p = int(pl[0])
            leg = np.flatnonzero(mask[0])
            if len(leg) == 1:
                mv = int(leg[0])
            else:
                u = UTTObsC()
                u.rules = rules_to_c(SPADES_RULES)
                u.my_hand = hands_m[p]
                u.played = played
                for k in range(4):
                    u.completed_by[k] = comp[k]
                    u.tricks_won[k] = tw[k]
                    u.hand_sizes[k] = hands_m[k].bit_count()
                    u.voids[k] = voids[k]
                u.trick_len = len(cur_tc)
                for i in range(len(cur_tc)):
                    u.trick_players[i] = cur_tp[i]
                    u.trick_cards[i] = cur_tc[i]
                u.player = p
                u.trick_leader = t_leader
                u.starter = st_p
                u.trick_index = t_idx
                u.suit_broken = broken
                u.pinned_seat = -1
                u.phase = 0
                mv = c_utt_puct_act(
                    u, None, None, 400,
                    c_puct=1.25, fpu_reduction=0.08, endgame_trick=9, endgame_worlds=24,
                    seed=int(rng.integers(1, 1 << 60)),
                )
                if mv not in leg:
                    mv = int(leg[0])

            actions_arr[h, ply] = mv
            if cur_tc and (mv // 13) != (cur_tc[0] // 13):
                voids[p] |= 1 << (cur_tc[0] // 13)
            hands_m[p] &= ~(1 << mv)
            played |= 1 << mv
            if mv // 13 == 2:
                broken = 1
            cur_tp.append(p)
            cur_tc.append(mv)
            if len(cur_tc) == 4:
                led_su = cur_tc[0] // 13
                best_k = 0
                for k in range(1, 4):
                    ck, cb = cur_tc[k], cur_tc[best_k]
                    sk, sb = ck // 13, cb // 13
                    if sk == sb:
                        if (ck % 13) > (cb % 13):
                            best_k = k
                    elif sk == 2:
                        best_k = k
                win_p = cur_tp[best_k]
                for i in range(4):
                    comp[cur_tp[i]] |= 1 << cur_tc[i]
                tw[win_p] += 1
                t_leader = win_p
                t_idx += 1
                cur_tp.clear()
                cur_tc.clear()
            env.step([mv])

    np.savez_compressed(out_path, hands=hands_arr, starters=starters, actions=actions_arr)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {n_hands} 2v2 Spades hands)")


def replay_probe_tensors(
    npz_path: Path,
    rules_base: TrickRules,
    has_pass: bool = True,
) -> dict[str, np.ndarray]:
    """Replay a tiny probe transcript through VecUTTEnv(1) in ~0.2s to build read-only V/P tensors."""
    data = np.load(npz_path)
    hands_arr = data["hands"]
    actions_arr = data["actions"]
    n_hands = len(hands_arr)
    pass_dirs = data["pass_dirs"] if has_pass else np.zeros(n_hands, dtype=np.uint8)
    starters = data["starters"] if "starters" in data else np.zeros(n_hands, dtype=np.uint8)
    n_actions = data["n_actions"] if "n_actions" in data else np.full(n_hands, 52, dtype=np.uint8)

    env = VecUTTEnv(1)
    vc_l, vs_l, vg_l, vy_l = [], [], [], []
    pc_l, ps_l, pg_l, pm_l, pa_l = [], [], [], [], []

    for h in range(n_hands):
        r = rules_base.with_pass_dir(int(pass_dirs[h])) if has_pass else rules_base
        deal = [hands_arr[h, p].tolist() for p in range(4)]
        env.reset_from_hands(r, [deal], starters=[int(starters[h])])

        h_snaps: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
        play_ply = 0
        for ai in range(int(n_actions[h])):
            mask, pl, ph, done, _, _ = env.get_meta()
            if done[0]:
                break
            p = int(pl[0])
            mv = int(actions_arr[h, ai])
            if ph[0] == 0:
                if int(mask[0].sum()) > 1:
                    pc, ps, pg, pm = env.encode_p()
                    pc_l.append(pc[0])
                    ps_l.append(ps[0])
                    pg_l.append(pg[0])
                    pm_l.append(pm[0])
                    pa_l.append(mv)
                if play_ply in (0, 8, 16, 24, 32, 40, 44):
                    vc, vs, vg = env.encode_v()
                    h_snaps.append((vc[0], vs[0], vg[0], p))
                play_ply += 1
            env.step([mv])

        _, _, _, _, _, rew = env.get_meta()
        for vc0, vs0, vg0, ref in h_snaps:
            vc_l.append(vc0)
            vs_l.append(vs0)
            vg_l.append(vg0)
            vy_l.append([rew[0, (ref + off) & 3] for off in range(4)])

    return {
        "vc": np.asarray(vc_l, dtype=np.float32),
        "vs": np.asarray(vs_l, dtype=np.float32),
        "vg": np.asarray(vg_l, dtype=np.float32),
        "vy": np.asarray(vy_l, dtype=np.float32),
        "pc": np.asarray(pc_l, dtype=np.float32),
        "ps": np.asarray(ps_l, dtype=np.float32),
        "pg": np.asarray(pg_l, dtype=np.float32),
        "pm": np.asarray(pm_l, dtype=np.uint8),
        "pa": np.asarray(pa_l, dtype=np.int64),
    }


if __name__ == "__main__":
    build_hearts_probe_file(ROOT / "utt" / "probe_hearts_readonly.npz", n_hands=120, seed=7777)
    build_spades2v2_probe_file(ROOT / "utt" / "probe_spades2v2_readonly.npz", n_hands=120, seed=8888)
    hp = replay_probe_tensors(ROOT / "utt" / "probe_hearts_readonly.npz", HEARTS_RULES, has_pass=True)
    sp = replay_probe_tensors(ROOT / "utt" / "probe_spades2v2_readonly.npz", SPADES_RULES, has_pass=False)
    print(f"Verified replay: Hearts(V={len(hp['vc'])}, P={len(hp['pc'])}) | Spades2v2(V={len(sp['vc'])}, P={len(sp['pc'])})")

"""High-speed ctypes interface to `utt_v4_core.c` (Phase 4 Universal Engine)."""

from __future__ import annotations

import ctypes
import itertools
import platform
from pathlib import Path
import subprocess
import time
from typing import TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from hearts_ai.engine import Observation
from utt_v4.rules import HEARTS_V4, TrickRulesV4

UTT4_VC_DIM = 29
UTT4_VS_DIM = 18
UTT4_VG_DIM = 64
UTT4_CL_DIM = 24
UTT4_MAX_CLAUSES = 4
UTT4_PC_DIM = 33
UTT4_PS_DIM = 16
UTT4_PG_DIM = 64
UTT4_VAUX_DIM = 26
UTT4_MAX_BIDS = 14

_DIR = Path(__file__).resolve().parent
_SRC_PATH = _DIR / "utt_v4_core.c"
_EXT = ".dylib" if platform.system() == "Darwin" else ".so"
_LIB_PATH = _DIR / f"libutt_v4_core{_EXT}"


class UTT4ClauseC(ctypes.Structure):
    _fields_ = [
        ("card_mask", ctypes.c_uint64),
        ("value", ctypes.c_float),
        ("per_trick", ctypes.c_float),
        ("penalty_per_off", ctypes.c_float),
        ("bag_or_nil", ctypes.c_float),
        ("bag_penalty", ctypes.c_float),
        ("type", ctypes.c_uint8),
        ("threshold", ctypes.c_uint8),
        ("is_mult", ctypes.c_uint8),
        ("pad", ctypes.c_uint8 * 5),
    ]


class TrickRulesV4C(ctypes.Structure):
    _fields_ = [
        ("card_val", ctypes.c_float * 52),
        ("trick_val", ctypes.c_float),
        ("reward_scale", ctypes.c_float),
        ("neg_mass", ctypes.c_float),
        ("pos_mass", ctypes.c_float),
        ("neg_card_mask", ctypes.c_uint64),
        ("card_power", ctypes.c_uint8 * 52),
        ("trump_suit", ctypes.c_int8),
        ("broken_suit", ctypes.c_int8),
        ("forced_opening_card", ctypes.c_int8),
        ("trump_indicator_card", ctypes.c_int8),
        ("num_players", ctypes.c_uint8),
        ("hand_size", ctypes.c_uint8),
        ("must_trump_if_void", ctypes.c_uint8),
        ("must_overtrump", ctypes.c_uint8),
        ("first_trick_no_penalty", ctypes.c_uint8),
        ("team_mode", ctypes.c_uint8),
        ("moon_mode", ctypes.c_uint8),
        ("pass_count", ctypes.c_uint8),
        ("pass_direction", ctypes.c_uint8),
        ("screw_dealer", ctypes.c_uint8),
        ("has_contract", ctypes.c_uint8),
        ("has_combo_or_parity", ctypes.c_uint8),
        ("bids", ctypes.c_int8 * 4),
        ("clauses", UTT4ClauseC * UTT4_MAX_CLAUSES),
    ]


class UTT4ObsC(ctypes.Structure):
    _fields_ = [
        ("rules", TrickRulesV4C),
        ("my_hand", ctypes.c_uint64),
        ("played", ctypes.c_uint64),
        ("completed_by", ctypes.c_uint64 * 4),
        ("captured_by", ctypes.c_uint64 * 4),
        ("pending_pass", ctypes.c_uint64),
        ("passed_mask", ctypes.c_uint64),
        ("received_mask", ctypes.c_uint64),
        ("pinned_mask", ctypes.c_uint64),
        ("card_score", ctypes.c_float * 4),
        ("neg_score", ctypes.c_float * 4),
        ("pos_score", ctypes.c_float * 4),
        ("tricks_won", ctypes.c_uint8 * 4),
        ("hand_sizes", ctypes.c_uint8 * 4),
        ("voids", ctypes.c_uint8 * 4),
        ("trick_players", ctypes.c_uint8 * 4),
        ("trick_cards", ctypes.c_uint8 * 4),
        ("trick_len", ctypes.c_uint8),
        ("player", ctypes.c_uint8),
        ("trick_leader", ctypes.c_uint8),
        ("starter", ctypes.c_uint8),
        ("trick_index", ctypes.c_uint8),
        ("suit_broken", ctypes.c_uint8),
        ("phase", ctypes.c_uint8),
        ("pinned_seat", ctypes.c_int8),
        ("last_trick_winner", ctypes.c_int8),
        ("pad", ctypes.c_uint8 * 6),
        ("card_trick_idx", ctypes.c_uint8 * 52),
        ("card_flags", ctypes.c_uint8 * 52),
        ("card_trick_stakes", ctypes.c_float * 52),
    ]


def rules_v4_to_c(rules: TrickRulesV4) -> TrickRulesV4C:
    r = rules.normalized()
    rc = TrickRulesV4C()
    for c in range(52):
        rc.card_val[c] = float(r.card_val[c])
        rc.card_power[c] = int(r.card_power[c])
    rc.trick_val = float(r.trick_val)
    rc.reward_scale = float(r.reward_scale)
    rc.trump_suit = int(r.trump_suit)
    rc.broken_suit = int(r.broken_suit)
    rc.forced_opening_card = int(r.forced_opening_card)
    rc.trump_indicator_card = int(r.trump_indicator_card)
    rc.num_players = int(r.num_players)
    rc.hand_size = int(r.hand_size)
    rc.must_trump_if_void = 1 if r.must_trump_if_void else 0
    rc.must_overtrump = 1 if r.must_overtrump else 0
    rc.first_trick_no_penalty = 1 if r.first_trick_no_penalty else 0
    rc.team_mode = 1 if r.team_mode else 0
    rc.moon_mode = 1 if r.moon_mode else 0
    rc.pass_count = int(r.pass_count)
    rc.pass_direction = int(r.pass_direction)
    rc.screw_dealer = 1 if r.screw_dealer else 0
    for p in range(4):
        rc.bids[p] = int(r.bids[p])
    for k in range(UTT4_MAX_CLAUSES):
        cl = r.clauses[k]
        rc.clauses[k].card_mask = int(cl.card_mask) & ((1 << 52) - 1)
        rc.clauses[k].value = float(cl.value)
        rc.clauses[k].per_trick = float(cl.per_trick)
        rc.clauses[k].penalty_per_off = float(cl.penalty_per_off)
        rc.clauses[k].bag_or_nil = float(cl.bag_or_nil)
        rc.clauses[k].bag_penalty = float(cl.bag_penalty)
        rc.clauses[k].type = int(cl.type)
        rc.clauses[k].threshold = int(cl.threshold)
        rc.clauses[k].is_mult = 1 if cl.is_mult else 0
    return rc


def hearts_obs_to_utt4_obs(obs: Observation, rules: TrickRulesV4 | None = None) -> UTT4ObsC:
    """Convert a Hearts `Observation` into a `UTT4ObsC` WITH full chronological card-play context."""
    r_py = (HEARTS_V4 if rules is None else rules).with_pass_dir(obs.pass_direction).normalized()
    u = UTT4ObsC()
    u.rules = rules_v4_to_c(r_py)

    my_hand = 0
    for c in obs.hand:
        my_hand |= 1 << c
    played = 0
    for c in obs.played_cards:
        played |= 1 << c
    u.my_hand = my_hand
    u.played = played

    inv_sc = 1.0 / max(1e-5, float(r_py.reward_scale))
    cb = [0, 0, 0, 0]
    cap = [0, 0, 0, 0]
    tw = [0, 0, 0, 0]
    for t_idx, trick in enumerate(obs.trick_history):
        led_su = trick[0][1] // 13
        best_r = -1
        win_p = trick[0][0]
        win_c = trick[0][1]
        tmask = 0
        c_sum = 0.0
        for i, (p, c) in enumerate(trick):
            cb[p] |= 1 << c
            tmask |= 1 << c
            c_sum += float(r_py.card_val[c])
            fl = 1 if i == 0 else (2 if (c // 13) != led_su else 0)
            u.card_trick_idx[c] = t_idx + 1
            u.card_flags[c] = fl
            if c // 13 == led_su and c % 13 > best_r:
                best_r = c % 13
                win_p = p
                win_c = c
        u.card_flags[win_c] |= 4
        st_val = max(-1.0, min(1.0, (c_sum + float(r_py.trick_val)) * inv_sc))
        for _, c in trick:
            u.card_trick_stakes[c] = st_val
        cap[win_p] |= tmask
        tw[win_p] += 1

    # Also populate chronological fields for cards currently on the table
    if obs.current_trick:
        led_su = obs.current_trick[0][1] // 13
        cur_t = int(obs.trick_index) + 1
        for i, (_, c) in enumerate(obs.current_trick):
            u.card_trick_idx[c] = cur_t
            u.card_flags[c] = 1 if i == 0 else (2 if (c // 13) != led_su else 0)

    for p in range(4):
        u.completed_by[p] = cb[p]
        u.captured_by[p] = cap[p]
        u.tricks_won[p] = tw[p]
        sc = float(obs.scores[p])
        u.card_score[p] = -sc
        u.neg_score[p] = sc
        u.pos_score[p] = 0.0
        u.hand_sizes[p] = int(obs.hand_sizes[p])
        vb = 0
        for su in range(4):
            if obs.voids[p][su]:
                vb |= 1 << su
        u.voids[p] = vb

    u.trick_len = len(obs.current_trick)
    for i, (tp, tc) in enumerate(obs.current_trick):
        u.trick_players[i] = int(tp)
        u.trick_cards[i] = int(tc)
    u.player = int(obs.player)
    u.trick_leader = int(obs.trick_leader)
    u.starter = 0
    u.trick_index = int(obs.trick_index)
    u.suit_broken = 1 if obs.hearts_broken else 0
    u.phase = 1 if obs.phase == "pass" else 0
    u.last_trick_winner = -1

    pp = 0
    for c in obs.pending_pass:
        pp |= 1 << c
    u.pending_pass = pp

    pm = 0
    for c in obs.passed_cards:
        pm |= 1 << c
    u.passed_mask = pm

    rm = 0
    for c in obs.received_cards:
        rm |= 1 << c
    u.received_mask = rm

    if obs.phase == "play" and obs.passed_to is not None and pm != 0:
        u.pinned_seat = int(obs.passed_to)
        u.pinned_mask = pm
    else:
        u.pinned_seat = -1
        u.pinned_mask = 0
    return u


def _compile_lib() -> None:
    cc = "clang" if platform.system() == "Darwin" else "gcc"
    cmd = [cc, "-O3", "-Wall", "-shared", "-fPIC", "-o", str(_LIB_PATH), str(_SRC_PATH), "-lm"]
    subprocess.run(cmd, check=True)


def _load_lib() -> ctypes.CDLL:
    if (not _LIB_PATH.exists()) or (_SRC_PATH.stat().st_mtime > _LIB_PATH.stat().st_mtime):
        _compile_lib()
    lib = ctypes.CDLL(str(_LIB_PATH))

    c_vp = ctypes.c_void_p
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u64p = ctypes.POINTER(ctypes.c_uint64)
    c_f32p = ctypes.POINTER(ctypes.c_float)

    lib.c_utt4_state_sizeof.argtypes = []
    lib.c_utt4_state_sizeof.restype = ctypes.c_int
    lib.c_utt4_rules_sizeof.argtypes = []
    lib.c_utt4_rules_sizeof.restype = ctypes.c_int
    lib.c_utt4_obs_sizeof.argtypes = []
    lib.c_utt4_obs_sizeof.restype = ctypes.c_int

    lib.c_utt4_vec_reset_random.argtypes = [c_vp, ctypes.POINTER(TrickRulesV4C), ctypes.c_int, ctypes.c_uint64]
    lib.c_utt4_vec_reset_from_hands.argtypes = [c_vp, ctypes.POINTER(TrickRulesV4C), c_u64p, c_i32p, ctypes.c_int]
    lib.c_utt4_vec_step.argtypes = [c_vp, c_i32p, ctypes.c_int]
    lib.c_utt4_vec_get_meta.argtypes = [c_vp, ctypes.c_int, c_u8p, c_i32p, c_u8p, c_u8p, c_i8p, c_f32p]
    lib.c_utt4_vec_get_obs.argtypes = [c_vp, ctypes.c_int, ctypes.c_int, ctypes.POINTER(UTT4ObsC)]

    lib.c_utt4_encode_v_batch.argtypes = [c_vp, ctypes.c_int, c_f32p, c_f32p, c_f32p, c_f32p]
    lib.c_utt4_encode_p_batch.argtypes = [c_vp, ctypes.c_int, c_f32p, c_f32p, c_f32p, c_f32p, c_u8p, c_u8p]

    lib.c_utt4_pimc_maxn_act.argtypes = [ctypes.POINTER(UTT4ObsC), c_f32p, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.c_utt4_pimc_maxn_act.restype = ctypes.c_int

    lib.c_utt4_rollout_puct_act.argtypes = [
        ctypes.POINTER(UTT4ObsC), ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.c_utt4_rollout_puct_act.restype = ctypes.c_int

    lib.c_utt4_puct_batch_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.c_utt4_puct_batch_create.restype = c_vp
    lib.c_utt4_puct_batch_destroy.argtypes = [c_vp]
    lib.c_utt4_puct_batch_start.argtypes = [
        c_vp, ctypes.POINTER(UTT4ObsC), ctypes.c_int, c_i32p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, c_f32p, ctypes.c_uint64,
    ]
    lib.c_utt4_puct_batch_prepare.argtypes = [
        c_vp,
        c_f32p, c_f32p, c_f32p, c_f32p, c_i32p,
        c_f32p, c_f32p, c_f32p, c_f32p, c_u8p, c_i32p,
    ]
    lib.c_utt4_puct_batch_apply.argtypes = [c_vp, c_f32p, c_f32p, c_f32p]
    lib.c_utt4_puct_batch_get_results.argtypes = [c_vp, ctypes.c_int, c_i32p, c_f32p]

    lib.c_utt4_sp_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.c_utt4_sp_create.restype = c_vp
    lib.c_utt4_sp_destroy.argtypes = [c_vp]
    lib.c_utt4_sp_start_round.argtypes = [
        c_vp, ctypes.POINTER(TrickRulesV4C), ctypes.c_int,
        c_f32p, c_f32p, c_f32p, c_f32p, c_f32p, c_f32p, c_f32p, c_f32p, c_f32p, ctypes.c_int,
        c_f32p, c_f32p, c_f32p, c_f32p, c_u8p, c_f32p, c_u8p, ctypes.c_int,
        c_f32p, c_f32p, c_f32p, c_f32p, c_u8p, c_f32p, ctypes.c_int,
        c_f32p, c_f32p, c_f32p, c_f32p, c_u8p, c_i32p, ctypes.c_int,
    ]
    lib.c_utt4_sp_prepare.argtypes = [
        c_vp,
        c_f32p, c_f32p, c_f32p, c_f32p, c_i32p,
        c_f32p, c_f32p, c_f32p, c_f32p, c_u8p, c_i32p,
    ]
    lib.c_utt4_sp_apply.argtypes = [c_vp, c_f32p, c_f32p, c_f32p]
    lib.c_utt4_sp_run_rollout_round.argtypes = [c_vp]
    lib.c_utt4_sp_get_counts.argtypes = [c_vp, c_i32p, c_i32p, c_i32p, c_i32p, c_i32p]

    lib.c_utt4_sample_pass_worlds.argtypes = [
        ctypes.POINTER(UTT4ObsC), ctypes.c_int, ctypes.c_uint64,
        c_u64p, c_f32p, c_f32p, c_f32p, c_f32p, c_u8p,
    ]
    lib.c_utt4_sample_pass_worlds.restype = ctypes.c_int
    lib.c_utt4_encode_pass_candidates.argtypes = [
        ctypes.POINTER(UTT4ObsC), ctypes.c_int, c_u64p, c_u64p, c_u64p, ctypes.c_int,
        c_f32p, c_f32p, c_f32p, c_f32p,
    ]
    lib.c_utt4_encode_bid_batch.argtypes = [
        ctypes.POINTER(UTT4ObsC), ctypes.c_int, ctypes.c_uint64, c_i32p,
        c_f32p, c_f32p, c_f32p, c_f32p,
    ]
    lib.c_utt4_encode_bid_batch.restype = ctypes.c_int
    lib.c_utt4_sample_bid_worlds.argtypes = [
        ctypes.POINTER(UTT4ObsC), ctypes.c_int, ctypes.c_uint64,
        c_i32p, c_i32p, c_u64p, c_i32p, c_i32p,
        c_f32p, c_f32p, c_f32p, c_f32p, c_u8p,
    ]
    lib.c_utt4_sample_bid_worlds.restype = ctypes.c_int
    lib.c_utt4_encode_bid_candidates.argtypes = [
        ctypes.POINTER(UTT4ObsC), ctypes.c_int, c_u64p, c_i8p, c_i32p, ctypes.c_int,
        c_f32p, c_f32p, c_f32p, c_f32p,
    ]

    assert lib.c_utt4_rules_sizeof() == ctypes.sizeof(TrickRulesV4C), (
        f"TrickRulesV4 ABI mismatch: C={lib.c_utt4_rules_sizeof()} vs Py={ctypes.sizeof(TrickRulesV4C)}"
    )
    assert lib.c_utt4_obs_sizeof() == ctypes.sizeof(UTT4ObsC), (
        f"UTT4Obs ABI mismatch: C={lib.c_utt4_obs_sizeof()} vs Py={ctypes.sizeof(UTT4ObsC)}"
    )
    return lib


_LIB: ctypes.CDLL | None = None


def get_utt4_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


class VecUTT4Env:
    def __init__(self, n: int) -> None:
        self.lib = get_utt4_lib()
        self.n = int(n)
        self._sz = int(self.lib.c_utt4_state_sizeof())
        self._buf = np.zeros(self.n * self._sz, dtype=np.uint8)
        self._ptr = self._buf.ctypes.data

    def _pack_rules(self, rules: list[TrickRulesV4] | TrickRulesV4):
        ArrT = TrickRulesV4C * self.n
        if isinstance(rules, TrickRulesV4):
            rc = rules_v4_to_c(rules)
            return ArrT(*([rc] * self.n))
        assert len(rules) == self.n
        return ArrT(*[rules_v4_to_c(r) for r in rules])

    def reset_random(self, rules: list[TrickRulesV4] | TrickRulesV4, seed: int = 42) -> None:
        r_arr = self._pack_rules(rules)
        self.lib.c_utt4_vec_reset_random(self._ptr, r_arr, self.n, ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF))

    def reset_from_hands(
        self,
        rules: list[TrickRulesV4] | TrickRulesV4,
        deals: list[list[list[int]]],
        starters: list[int] | None = None,
    ) -> None:
        assert len(deals) == self.n
        r_arr = self._pack_rules(rules)
        hm = np.zeros((self.n, 4), dtype=np.uint64)
        for i, deal in enumerate(deals):
            for p, hand in enumerate(deal):
                m = 0
                for c in hand:
                    m |= 1 << int(c)
                hm[i, p] = m
        st = np.zeros(self.n, dtype=np.int32) if starters is None else np.asarray(starters, dtype=np.int32)
        self.lib.c_utt4_vec_reset_from_hands(
            self._ptr, r_arr,
            hm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            st.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.n,
        )

    def step(self, actions: np.ndarray | list[int]) -> None:
        a = np.ascontiguousarray(actions, dtype=np.int32)
        self.lib.c_utt4_vec_step(self._ptr, a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), self.n)

    def get_meta(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        masks = np.empty((self.n, 52), dtype=np.uint8)
        players = np.empty(self.n, dtype=np.int32)
        phases = np.empty(self.n, dtype=np.uint8)
        done = np.empty(self.n, dtype=np.uint8)
        moons = np.empty(self.n, dtype=np.int8)
        rew = np.empty((self.n, 4), dtype=np.float32)
        self.lib.c_utt4_vec_get_meta(
            self._ptr, self.n,
            masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            players.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            phases.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            done.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            moons.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return masks, players, phases, done, moons, rew

    def get_obs(self, idx: int, seat: int) -> UTT4ObsC:
        obs = UTT4ObsC()
        self.lib.c_utt4_vec_get_obs(self._ptr, int(idx), int(seat), ctypes.byref(obs))
        return obs

    def encode_v(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        vc = np.empty((self.n, 52, UTT4_VC_DIM), dtype=np.float32)
        vs = np.empty((self.n, 4, UTT4_VS_DIM), dtype=np.float32)
        vg = np.empty((self.n, UTT4_VG_DIM), dtype=np.float32)
        vcl = np.empty((self.n, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
        self.lib.c_utt4_encode_v_batch(
            self._ptr, self.n,
            vc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return vc, vs, vg, vcl

    def encode_p(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pc = np.empty((self.n, 52, UTT4_PC_DIM), dtype=np.float32)
        ps = np.empty((self.n, 4, UTT4_PS_DIM), dtype=np.float32)
        pg = np.empty((self.n, UTT4_PG_DIM), dtype=np.float32)
        pcl = np.empty((self.n, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
        pm = np.empty((self.n, 52), dtype=np.uint8)
        bel = np.empty((self.n, 52), dtype=np.uint8)
        self.lib.c_utt4_encode_p_batch(
            self._ptr, self.n,
            pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bel.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return pc, ps, pg, pcl, pm, bel


def c_utt4_rollout_puct_act(
    obs: UTT4ObsC,
    num_iterations: int = 400,
    *,
    c_puct: float = 1.25,
    fpu_reduction: float = 0.08,
    endgame_tricks_left: int = 4,
    endgame_worlds: int = 24,
    seed: int = 42,
) -> int:
    return int(
        get_utt4_lib().c_utt4_rollout_puct_act(
            ctypes.byref(obs), int(num_iterations), float(c_puct), float(fpu_reduction),
            int(endgame_tricks_left), int(endgame_worlds), ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


class VecUTT4PuctBatch:
    """Batched GPU Multi-Tree SO-ISMCTS engine with Belief-Guided Determinization."""

    def __init__(self, batch_size: int, max_iters: int = 400, *, exact: bool = False, use_belief: bool = True) -> None:
        self.lib = get_utt4_lib()
        self.batch_size = int(batch_size)
        self.max_iters = int(max_iters)
        self.exact = bool(exact)
        self.use_belief = bool(use_belief)
        self._h = self.lib.c_utt4_puct_batch_create(
            self.batch_size, self.max_iters, 1 if self.exact else 0, 1 if self.use_belief else 0
        )
        self.vc = np.empty((self.batch_size, 52, UTT4_VC_DIM), dtype=np.float32)
        self.vs = np.empty((self.batch_size, 4, UTT4_VS_DIM), dtype=np.float32)
        self.vg = np.empty((self.batch_size, UTT4_VG_DIM), dtype=np.float32)
        self.vcl = np.empty((self.batch_size, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
        self.pc = np.empty((self.batch_size, 52, UTT4_PC_DIM), dtype=np.float32)
        self.ps = np.empty((self.batch_size, 4, UTT4_PS_DIM), dtype=np.float32)
        self.pg = np.empty((self.batch_size, UTT4_PG_DIM), dtype=np.float32)
        self.pcl = np.empty((self.batch_size, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
        self.pm = np.empty((self.batch_size, 52), dtype=np.uint8)

    def close(self) -> None:
        if getattr(self, "_h", None):
            self.lib.c_utt4_puct_batch_destroy(self._h)
            self._h = None

    def __del__(self) -> None:
        self.close()

    def search(
        self,
        obs_list: list[UTT4ObsC],
        eval_v_fn,
        eval_p_fn,
        *,
        iters: int | list[int] = 400,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.08,
        dirichlet_eps: float = 0.0,
        endgame_tricks_left: int = 4,
        endgame_worlds: int = 24,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(obs_list)
        assert 1 <= n <= self.batch_size
        obs_arr = (UTT4ObsC * n)(*obs_list)
        it_arr = np.full(n, iters, dtype=np.int32) if isinstance(iters, int) else np.ascontiguousarray(iters, dtype=np.int32)

        self.lib.c_utt4_puct_batch_start(
            self._h, obs_arr, n,
            it_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            float(c_puct), float(fpu_reduction), float(dirichlet_eps),
            int(endgame_tricks_left), int(endgame_worlds),
            None, ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )

        nv_c = ctypes.c_int32(0)
        np_c = ctypes.c_int32(0)
        while True:
            self.lib.c_utt4_puct_batch_prepare(
                self._h,
                self.vc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.vg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.vcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(nv_c),
                self.pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.pcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.pm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(np_c),
            )
            nv = int(nv_c.value)
            np_ = int(np_c.value)
            if nv == 0 and np_ == 0:
                break
            v_res = (
                np.ascontiguousarray(eval_v_fn(self.vc[:nv], self.vs[:nv], self.vg[:nv], self.vcl[:nv]), dtype=np.float32)
                if nv > 0 else np.empty((0, 4), dtype=np.float32)
            )
            if np_ > 0:
                p_out = eval_p_fn(self.pc[:np_], self.ps[:np_], self.pg[:np_], self.pcl[:np_], self.pm[:np_])
                if isinstance(p_out, tuple):
                    p_res = np.ascontiguousarray(p_out[0], dtype=np.float32)
                    b_res = None if p_out[1] is None else np.ascontiguousarray(p_out[1], dtype=np.float32)
                else:
                    p_res = np.ascontiguousarray(p_out, dtype=np.float32)
                    b_res = None
            else:
                p_res = np.empty((0, 52), dtype=np.float32)
                b_res = None

            self.lib.c_utt4_puct_batch_apply(
                self._h,
                v_res.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if nv > 0 else None,
                p_res.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if np_ > 0 else None,
                b_res.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if (np_ > 0 and b_res is not None) else None,
            )

        moves = np.empty(n, dtype=np.int32)
        pis = np.empty((n, 52), dtype=np.float32)
        self.lib.c_utt4_puct_batch_get_results(
            self._h, n,
            moves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pis.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return moves, pis


class VecUTT4SelfPlayPool:
    """Continuous-refill B=1024 GPU self-play pool recording V (w/ Q_root & 26-dim vaux), P, Belief, Pass, and Bid targets."""

    def __init__(
        self,
        batch_size: int = 1024,
        *,
        full_iters: int = 200,
        fast_iters: int = 48,
        full_prob: float = 0.25,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.08,
        dirichlet_eps: float = 0.20,
        pass_cands: int = 48,
        endgame_tricks_left: int = 2,
        use_belief: bool = True,
        seed: int = 42,
    ) -> None:
        self.lib = get_utt4_lib()
        self.batch_size = int(batch_size)
        self._h = self.lib.c_utt4_sp_create(
            self.batch_size, int(full_iters), int(fast_iters), float(full_prob),
            float(c_puct), float(fpu_reduction), float(dirichlet_eps),
            int(pass_cands), int(endgame_tricks_left), 1 if use_belief else 0,
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
        self.vc = np.empty((self.batch_size, 52, UTT4_VC_DIM), dtype=np.float32)
        self.vs = np.empty((self.batch_size, 4, UTT4_VS_DIM), dtype=np.float32)
        self.vg = np.empty((self.batch_size, UTT4_VG_DIM), dtype=np.float32)
        self.vcl = np.empty((self.batch_size, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
        self.pc = np.empty((self.batch_size, 52, UTT4_PC_DIM), dtype=np.float32)
        self.ps = np.empty((self.batch_size, 4, UTT4_PS_DIM), dtype=np.float32)
        self.pg = np.empty((self.batch_size, UTT4_PG_DIM), dtype=np.float32)
        self.pcl = np.empty((self.batch_size, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
        self.pm = np.empty((self.batch_size, 52), dtype=np.uint8)

    def close(self) -> None:
        if getattr(self, "_h", None):
            self.lib.c_utt4_sp_destroy(self._h)
            self._h = None

    def __del__(self) -> None:
        self.close()

    def generate_round(
        self,
        rules_list: list[TrickRulesV4],
        eval_v_fn,
        eval_p_fn,
        *,
        progress_every: int = 0,
        tag: str = "",
    ) -> dict[str, np.ndarray | float | int]:
        n_hands = len(rules_list)
        r_arr = (TrickRulesV4C * n_hands)(*[rules_v4_to_c(r) for r in rules_list])

        max_v = n_hands * 34 + 4096
        max_p = n_hands * 18 + 4096
        max_pass = n_hands + 1024
        max_bid = n_hands * 2 + 1024

        out_vc = np.empty((max_v, 52, UTT4_VC_DIM), dtype=np.float32)
        out_vs = np.empty((max_v, 4, UTT4_VS_DIM), dtype=np.float32)
        out_vg = np.empty((max_v, UTT4_VG_DIM), dtype=np.float32)
        out_vcl = np.empty((max_v, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
        out_vy = np.empty((max_v, 4), dtype=np.float32)
        out_vmask = np.empty((max_v, 4), dtype=np.float32)
        out_vaux = np.empty((max_v, UTT4_VAUX_DIM), dtype=np.float32)
        out_vq = np.empty((max_v, 4), dtype=np.float32)
        out_vq_valid = np.empty((max_v,), dtype=np.float32)

        out_pc = np.empty((max_p, 52, UTT4_PC_DIM), dtype=np.float32)
        out_ps = np.empty((max_p, 4, UTT4_PS_DIM), dtype=np.float32)
        out_pg = np.empty((max_p, UTT4_PG_DIM), dtype=np.float32)
        out_pcl = np.empty((max_p, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
        out_pm = np.empty((max_p, 52), dtype=np.uint8)
        out_ppi = np.empty((max_p, 52), dtype=np.float32)
        out_pbel = np.empty((max_p, 52), dtype=np.uint8)

        out_pass_pc = np.empty((max_pass, 52, UTT4_PC_DIM), dtype=np.float32)
        out_pass_ps = np.empty((max_pass, 4, UTT4_PS_DIM), dtype=np.float32)
        out_pass_pg = np.empty((max_pass, UTT4_PG_DIM), dtype=np.float32)
        out_pass_pcl = np.empty((max_pass, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
        out_pass_hm = np.empty((max_pass, 52), dtype=np.uint8)
        out_pass_tgt = np.empty((max_pass, 52), dtype=np.float32)

        out_bid_pc = np.empty((max_bid, 52, UTT4_PC_DIM), dtype=np.float32)
        out_bid_ps = np.empty((max_bid, 4, UTT4_PS_DIM), dtype=np.float32)
        out_bid_pg = np.empty((max_bid, UTT4_PG_DIM), dtype=np.float32)
        out_bid_pcl = np.empty((max_bid, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
        out_bid_mask = np.empty((max_bid, UTT4_MAX_BIDS), dtype=np.uint8)
        out_bid_tgt = np.empty((max_bid,), dtype=np.int32)

        self.lib.c_utt4_sp_start_round(
            self._h, r_arr, n_hands,
            out_vc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_vg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_vcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_vy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_vmask.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_vaux.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_vq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_vq_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            max_v,
            out_pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_pcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_pm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_ppi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_pbel.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            max_p,
            out_pass_pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_pass_ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_pass_pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_pass_pcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_pass_hm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_pass_tgt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            max_pass,
            out_bid_pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_bid_ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_bid_pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_bid_pcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_bid_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_bid_tgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            max_bid,
        )

        nv_c = ctypes.c_int32(0)
        np_c = ctypes.c_int32(0)
        comp_c = ctypes.c_int32(0)
        vt_c = ctypes.c_int32(0)
        pt_c = ctypes.c_int32(0)
        past_c = ctypes.c_int32(0)
        bidt_c = ctypes.c_int32(0)

        t0 = time.perf_counter()
        total_evals = 0
        steps = 0
        next_prog = progress_every if progress_every > 0 else n_hands + 1

        if eval_v_fn is None or eval_p_fn is None:
            self.lib.c_utt4_sp_run_rollout_round(self._h)
        else:
            while True:
                self.lib.c_utt4_sp_prepare(
                    self._h,
                    self.vc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.vg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.vcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.byref(nv_c),
                    self.pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.pcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.pm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.byref(np_c),
                )
                nv = int(nv_c.value)
                np_ = int(np_c.value)
                if nv == 0 and np_ == 0:
                    break
                total_evals += nv + np_
                steps += 1

                v_res = (
                    np.ascontiguousarray(eval_v_fn(self.vc[:nv], self.vs[:nv], self.vg[:nv], self.vcl[:nv]), dtype=np.float32)
                    if nv > 0 else np.empty((0, 4), dtype=np.float32)
                )
                if np_ > 0:
                    p_out = eval_p_fn(self.pc[:np_], self.ps[:np_], self.pg[:np_], self.pcl[:np_], self.pm[:np_])
                    if isinstance(p_out, tuple):
                        p_res = np.ascontiguousarray(p_out[0], dtype=np.float32)
                        b_res = None if p_out[1] is None else np.ascontiguousarray(p_out[1], dtype=np.float32)
                    else:
                        p_res = np.ascontiguousarray(p_out, dtype=np.float32)
                        b_res = None
                else:
                    p_res = np.empty((0, 52), dtype=np.float32)
                    b_res = None

                self.lib.c_utt4_sp_apply(
                    self._h,
                    v_res.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if nv > 0 else None,
                    p_res.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if np_ > 0 else None,
                    b_res.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if (np_ > 0 and b_res is not None) else None,
                )

                if progress_every > 0 and (steps % 250 == 0):
                    self.lib.c_utt4_sp_get_counts(
                        self._h, ctypes.byref(comp_c), ctypes.byref(vt_c),
                        ctypes.byref(pt_c), ctypes.byref(past_c), ctypes.byref(bidt_c),
                    )
                    if int(comp_c.value) >= next_prog:
                        dt = time.perf_counter() - t0
                        print(
                            f"  [{tag}] {int(comp_c.value)}/{n_hands} hands | {dt:.1f}s "
                            f"({int(comp_c.value)/max(dt,1e-6):.1f} h/s, {total_evals/max(dt,1e-6)/1000:.1f}k ev/s, "
                            f"steps={steps}, pass={int(past_c.value)}, bid={int(bidt_c.value)})",
                            flush=True,
                        )
                        next_prog += progress_every

        self.lib.c_utt4_sp_get_counts(
            self._h, ctypes.byref(comp_c), ctypes.byref(vt_c),
            ctypes.byref(pt_c), ctypes.byref(past_c), ctypes.byref(bidt_c),
        )
        nv_tot, np_tot, npass_tot, nbid_tot = int(vt_c.value), int(pt_c.value), int(past_c.value), int(bidt_c.value)
        dt = time.perf_counter() - t0
        return {
            "vc": out_vc[:nv_tot].copy(),
            "vs": out_vs[:nv_tot].copy(),
            "vg": out_vg[:nv_tot].copy(),
            "vcl": out_vcl[:nv_tot].copy(),
            "vy": out_vy[:nv_tot].copy(),
            "vmask": out_vmask[:nv_tot].copy(),
            "vaux": out_vaux[:nv_tot].copy(),
            "vq": out_vq[:nv_tot].copy(),
            "vq_valid": out_vq_valid[:nv_tot].copy(),
            "pc": out_pc[:np_tot].copy(),
            "ps": out_ps[:np_tot].copy(),
            "pg": out_pg[:np_tot].copy(),
            "pcl": out_pcl[:np_tot].copy(),
            "pm": out_pm[:np_tot].copy(),
            "ppi": out_ppi[:np_tot].copy(),
            "pbel": out_pbel[:np_tot].copy(),
            "pass_pc": out_pass_pc[:npass_tot].copy(),
            "pass_ps": out_pass_ps[:npass_tot].copy(),
            "pass_pg": out_pass_pg[:npass_tot].copy(),
            "pass_pcl": out_pass_pcl[:npass_tot].copy(),
            "pass_hm": out_pass_hm[:npass_tot].copy(),
            "pass_tgt": out_pass_tgt[:npass_tot].copy(),
            "bid_pc": out_bid_pc[:nbid_tot].copy(),
            "bid_ps": out_bid_ps[:nbid_tot].copy(),
            "bid_pg": out_bid_pg[:nbid_tot].copy(),
            "bid_pcl": out_bid_pcl[:nbid_tot].copy(),
            "bid_mask": out_bid_mask[:nbid_tot].copy(),
            "bid_tgt": out_bid_tgt[:nbid_tot].copy(),
            "completed_hands": int(comp_c.value),
            "total_evals": total_evals,
            "steps": steps,
            "sec": dt,
        }


# ---- High-Level GPU Pass & Bid Planners (PassHead + BidHead + V_v4!) ----

def _sample_k_from_logits(logits: np.ndarray, mask: np.ndarray, k: int, temp: float, rng: np.random.Generator) -> int:
    leg = np.flatnonzero(mask > 0)
    if len(leg) <= k:
        m = 0
        for c in leg:
            m |= 1 << int(c)
        return m
    if temp <= 1e-4:
        top = leg[np.argsort(logits[leg])[-k:]]
    else:
        sc = logits[leg] / temp + rng.gumbel(size=len(leg))
        top = leg[np.argsort(sc)[-k:]]
    m = 0
    for c in top:
        m |= 1 << int(c)
    return m


def plan_pass_v4_gpu(
    obs: UTT4ObsC,
    eval_v_fn,
    eval_pass_fn=None,
    *,
    num_worlds: int = 16,
    opp_pass_temp: float = 0.35,
    max_candidates: int = 300,
    seed: int = 42,
) -> list[int]:
    """Universal k=1..4 Pass Planner using PassHead-modeled realistic opponent passes + V_v4 evaluation."""
    k_pass = int(obs.rules.pass_count)
    np_ = int(obs.rules.num_players)
    me = int(obs.player)
    if k_pass <= 0:
        return []
    cards = [c for c in range(52) if (int(obs.my_hand) >> c) & 1]
    if len(cards) <= k_pass:
        return cards

    lib = get_utt4_lib()
    n_opp_rows = num_worlds * (np_ - 1)
    world_hands = np.zeros((num_worlds, 4), dtype=np.uint64)
    opp_pc = np.empty((n_opp_rows, 52, UTT4_PC_DIM), dtype=np.float32)
    opp_ps = np.empty((n_opp_rows, 4, UTT4_PS_DIM), dtype=np.float32)
    opp_pg = np.empty((n_opp_rows, UTT4_PG_DIM), dtype=np.float32)
    opp_pcl = np.empty((n_opp_rows, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
    opp_hm = np.empty((n_opp_rows, 52), dtype=np.uint8)

    got = int(
        lib.c_utt4_sample_pass_worlds(
            ctypes.byref(obs), int(num_worlds), ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
            world_hands.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            opp_pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            opp_ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            opp_pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            opp_pcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            opp_hm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
    )
    if got <= 0:
        return cards[:k_pass]

    rng = np.random.default_rng(seed ^ 0xCAFEBABE)
    opp_pass = np.zeros((num_worlds, 4), dtype=np.uint64)
    if eval_pass_fn is not None:
        opp_logits = np.asarray(eval_pass_fn(opp_pc[:got], opp_ps[:got], opp_pg[:got], opp_pcl[:got], opp_hm[:got]), dtype=np.float32)
        r_idx = 0
        for w in range(num_worlds):
            for p in range(np_):
                if p == me:
                    continue
                opp_pass[w, p] = _sample_k_from_logits(opp_logits[r_idx], opp_hm[r_idx], k_pass, opp_pass_temp, rng)
                r_idx += 1
    else:
        for w in range(num_worlds):
            for p in range(np_):
                if p == me:
                    continue
                oh = [c for c in range(52) if (int(world_hands[w, p]) >> c) & 1]
                pick = rng.choice(oh, size=k_pass, replace=False)
                m = 0
                for c in pick:
                    m |= 1 << int(c)
                opp_pass[w, p] = m

    all_combos = list(itertools.combinations(cards, k_pass))
    if len(all_combos) > max_candidates:
        if eval_pass_fn is not None:
            e1 = VecUTT4Env(1)
            rot_hm = np.zeros((1, 4), dtype=np.uint64)
            for off in range(np_):
                rot_hm[0, off] = world_hands[0, (me + off) % np_]
            st_arr = np.asarray([int(obs.starter)], dtype=np.int32)
            r_arr = (TrickRulesV4C * 1)(obs.rules)
            lib.c_utt4_vec_reset_from_hands(
                e1._ptr, r_arr,
                rot_hm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                st_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                1,
            )
            my_pc, my_ps, my_pg, my_pcl, my_hm, _ = e1.encode_p()
            my_logits = np.asarray(eval_pass_fn(my_pc, my_ps, my_pg, my_pcl, my_hm), dtype=np.float32)[0]
            scores = np.array([sum(float(my_logits[c]) for c in comb) for comb in all_combos], dtype=np.float32)
            top_idx = np.argsort(scores)[-max_candidates:]
            all_combos = [all_combos[int(i)] for i in top_idx]
        else:
            all_combos = [all_combos[i] for i in rng.choice(len(all_combos), size=max_candidates, replace=False)]

    nc = len(all_combos)
    cand_masks = np.zeros(nc, dtype=np.uint64)
    for ci, comb in enumerate(all_combos):
        m = 0
        for c in comb:
            m |= 1 << c
        cand_masks[ci] = m

    tot = num_worlds * nc
    vc = np.empty((tot, 52, UTT4_VC_DIM), dtype=np.float32)
    vs = np.empty((tot, 4, UTT4_VS_DIM), dtype=np.float32)
    vg = np.empty((tot, UTT4_VG_DIM), dtype=np.float32)
    vcl = np.empty((tot, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)

    lib.c_utt4_encode_pass_candidates(
        ctypes.byref(obs), int(num_worlds),
        world_hands.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        opp_pass.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        cand_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        nc,
        vc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    vals = np.empty(tot, dtype=np.float32)
    for s in range(0, tot, 1024):
        e = min(tot, s + 1024)
        vals[s:e] = eval_v_fn(vc[s:e], vs[s:e], vg[s:e], vcl[s:e])[:, 0]
    best_ci = int(np.argmax(vals.reshape(num_worlds, nc).mean(axis=0)))
    return list(all_combos[best_ci])


def plan_bid_v4_gpu(
    obs: UTT4ObsC,
    eval_v_fn,
    eval_bid_fn=None,  # (pc, ps, pg, pcl, bmask[B,14]) -> logits[B, 14]; None -> avg fallback
    *,
    num_worlds: int = 24,
    opp_bid_temp: float = 0.35,
    seed: int = 42,
) -> int:
    """Zero-shot V-guided bidding WITH BidHead opponent & partner bid modeling."""
    lib = get_utt4_lib()
    hs = int(obs.rules.hand_size)
    np_ = int(obs.rules.num_players)

    if eval_bid_fn is None:
        max_b = hs + 1
        legal_bids = np.zeros(UTT4_MAX_BIDS, dtype=np.int32)
        vc = np.empty((num_worlds * max_b, 52, UTT4_VC_DIM), dtype=np.float32)
        vs = np.empty((num_worlds * max_b, 4, UTT4_VS_DIM), dtype=np.float32)
        vg = np.empty((num_worlds * max_b, UTT4_VG_DIM), dtype=np.float32)
        vcl = np.empty((num_worlds * max_b, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
        nb = int(
            lib.c_utt4_encode_bid_batch(
                ctypes.byref(obs), int(num_worlds), ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
                legal_bids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                vc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if nb <= 0:
            return 0
        tot = num_worlds * nb
        vals = eval_v_fn(vc[:tot], vs[:tot], vg[:tot], vcl[:tot])[:, 0]
        return int(legal_bids[int(np.argmax(vals.reshape(num_worlds, nb).mean(axis=0)))])

    legal_bids = np.zeros(UTT4_MAX_BIDS, dtype=np.int32)
    num_legal_c = ctypes.c_int32(0)
    world_hands = np.zeros((num_worlds, 4), dtype=np.uint64)
    unbid_seats = np.zeros(4, dtype=np.int32)
    num_unbid_c = ctypes.c_int32(0)
    max_opp = num_worlds * 3
    opp_pc = np.empty((max_opp, 52, UTT4_PC_DIM), dtype=np.float32)
    opp_ps = np.empty((max_opp, 4, UTT4_PS_DIM), dtype=np.float32)
    opp_pg = np.empty((max_opp, UTT4_PG_DIM), dtype=np.float32)
    opp_pcl = np.empty((max_opp, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
    opp_bm = np.empty((max_opp, UTT4_MAX_BIDS), dtype=np.uint8)

    got_w = int(
        lib.c_utt4_sample_bid_worlds(
            ctypes.byref(obs), int(num_worlds), ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
            legal_bids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(num_legal_c),
            world_hands.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            unbid_seats.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(num_unbid_c),
            opp_pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            opp_ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            opp_pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            opp_pcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            opp_bm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
    )
    nb = int(num_legal_c.value)
    nu = int(num_unbid_c.value)
    if got_w <= 0 or nb <= 0:
        return int(legal_bids[0]) if nb > 0 else 0

    world_bids = np.zeros((got_w, 4), dtype=np.int8)
    for p in range(4):
        world_bids[:, p] = int(obs.rules.bids[p]) if p < np_ else -1

    if nu > 0:
        n_rows = got_w * nu
        logits = np.asarray(
            eval_bid_fn(opp_pc[:n_rows], opp_ps[:n_rows], opp_pg[:n_rows], opp_pcl[:n_rows], opp_bm[:n_rows]),
            dtype=np.float32,
        )
        rng = np.random.default_rng(seed ^ 0xB1D0BEEF)
        row = 0
        for w in range(got_w):
            for ui in range(nu):
                seat = int(unbid_seats[ui])
                leg = np.flatnonzero(opp_bm[row] > 0)
                if opp_bid_temp <= 1e-4:
                    pick = int(leg[int(np.argmax(logits[row, leg]))])
                else:
                    sc = logits[row, leg] / opp_bid_temp + rng.gumbel(size=len(leg))
                    pick = int(leg[int(np.argmax(sc))])
                world_bids[w, seat] = pick
                row += 1

    tot = got_w * nb
    vc = np.empty((tot, 52, UTT4_VC_DIM), dtype=np.float32)
    vs = np.empty((tot, 4, UTT4_VS_DIM), dtype=np.float32)
    vg = np.empty((tot, UTT4_VG_DIM), dtype=np.float32)
    vcl = np.empty((tot, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)

    lib.c_utt4_encode_bid_candidates(
        ctypes.byref(obs), got_w,
        world_hands[:got_w].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        world_bids.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        legal_bids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nb,
        vc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    vals = eval_v_fn(vc, vs, vg, vcl)[:, 0]
    best_bi = int(np.argmax(vals.reshape(got_w, nb).mean(axis=0)))
    return int(legal_bids[best_bi])

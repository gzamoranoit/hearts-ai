"""Compiled C11 backend for the Universal Trick-Taking (UTT) engine.

Auto-compiles `utt/utt_core.c` with `clang -O3 -mcpu=native` (macOS) or `gcc -O3` (Linux/Colab),
mirroring `TrickRules`, `UTTObs`, `VecUTTEnv`, DeepSets V+P encoders/evaluators,
universal `SO-ISMCTS PUCT`, `V`-passing, and exact `Max^n` cleanly via ctypes.
"""

from __future__ import annotations

import ctypes
import platform
import subprocess
from pathlib import Path

import numpy as np

from hearts_ai.engine import Observation
from utt.rules import HEARTS_RULES, TrickRules

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "utt_core.c"
_EXT = ".dylib" if platform.system() == "Darwin" else ".so"
_LIB_PATH = _DIR / f"libutt_core{_EXT}"

UTT_VC_DIM = 20
UTT_VS_DIM = 18
UTT_VG_DIM = 44
UTT_PC_DIM = 24
UTT_PS_DIM = 16
UTT_PG_DIM = 44


class TrickRulesC(ctypes.Structure):
    """Exact mirror of C `TrickRules` struct."""

    _fields_ = [
        ("penalty_mask", ctypes.c_uint64),
        ("card_val", ctypes.c_float * 52),
        ("trick_val", ctypes.c_float),
        ("neg_mass", ctypes.c_float),
        ("card_power", ctypes.c_uint8 * 52),
        ("trump_suit", ctypes.c_int8),
        ("must_trump_if_void", ctypes.c_uint8),
        ("must_overtrump", ctypes.c_uint8),
        ("broken_suit", ctypes.c_int8),
        ("first_trick_no_penalty", ctypes.c_uint8),
        ("forced_opening_card", ctypes.c_int8),
        ("team_mode", ctypes.c_uint8),
        ("moon_mode", ctypes.c_uint8),
        ("pass_count", ctypes.c_uint8),
        ("pass_direction", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
    ]


class UTTObsC(ctypes.Structure):
    """Exact mirror of C `UTTObs` struct."""

    _fields_ = [
        ("rules", TrickRulesC),
        ("my_hand", ctypes.c_uint64),
        ("played", ctypes.c_uint64),
        ("completed_by", ctypes.c_uint64 * 4),
        ("pinned_mask", ctypes.c_uint64),
        ("pending_pass", ctypes.c_uint64),
        ("passed_mask", ctypes.c_uint64),
        ("received_mask", ctypes.c_uint64),
        ("card_score", ctypes.c_float * 4),
        ("neg_score", ctypes.c_float * 4),
        ("pos_score", ctypes.c_float * 4),
        ("tricks_won", ctypes.c_uint8 * 4),
        ("hand_sizes", ctypes.c_uint8 * 4),
        ("trick_players", ctypes.c_uint8 * 4),
        ("trick_cards", ctypes.c_uint8 * 4),
        ("voids", ctypes.c_uint8 * 4),
        ("player", ctypes.c_uint8),
        ("trick_leader", ctypes.c_uint8),
        ("starter", ctypes.c_uint8),
        ("trick_index", ctypes.c_uint8),
        ("trick_len", ctypes.c_uint8),
        ("suit_broken", ctypes.c_uint8),
        ("pinned_seat", ctypes.c_int8),
        ("phase", ctypes.c_uint8),
    ]


def rules_to_c(rules: TrickRules) -> TrickRulesC:
    r = TrickRulesC()
    pm = 0
    nm = 0.0
    for c in range(52):
        v = float(rules.card_val[c])
        r.card_val[c] = v
        r.card_power[c] = int(rules.card_power[c])
        if v < -1e-6:
            pm |= 1 << c
            nm += -v
    r.penalty_mask = pm
    r.trick_val = float(rules.trick_val)
    r.neg_mass = float(nm)
    r.trump_suit = int(rules.trump_suit)
    r.must_trump_if_void = 1 if rules.must_trump_if_void else 0
    r.must_overtrump = 1 if rules.must_overtrump else 0
    r.broken_suit = int(rules.broken_suit)
    r.first_trick_no_penalty = 1 if rules.first_trick_no_penalty else 0
    r.forced_opening_card = int(rules.forced_opening_card)
    r.team_mode = 1 if rules.team_mode else 0
    r.moon_mode = 1 if rules.moon_mode else 0
    r.pass_count = int(rules.pass_count)
    r.pass_direction = int(rules.pass_direction)
    return r


def hearts_obs_to_utt_obs(obs: Observation, rules: TrickRules | None = None) -> UTTObsC:
    """Convert a Hearts `Observation` into a `UTTObsC` for strict zero-shot evaluation!"""
    r_py = (HEARTS_RULES if rules is None else rules).with_pass_dir(obs.pass_direction)
    u = UTTObsC()
    u.rules = rules_to_c(r_py)

    my_hand = 0
    for c in obs.hand:
        my_hand |= 1 << c
    played = 0
    for c in obs.played_cards:
        played |= 1 << c
    u.my_hand = my_hand
    u.played = played

    cb = [0, 0, 0, 0]
    tw = [0, 0, 0, 0]
    for trick in obs.trick_history:
        # Winner of completed trick in Hearts (no trump, highest of led suit)
        led_su = trick[0][1] // 13
        best_r = -1
        win_p = trick[0][0]
        for p, c in trick:
            cb[p] |= 1 << c
            if c // 13 == led_su and c % 13 > best_r:
                best_r = c % 13
                win_p = p
        tw[win_p] += 1

    for p in range(4):
        u.completed_by[p] = cb[p]
        u.tricks_won[p] = tw[p]
        neg_sc = float(obs.scores[p]) / 26.0
        u.card_score[p] = -neg_sc
        u.neg_score[p] = neg_sc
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
    is_mac = platform.system() == "Darwin"
    compiler = "clang" if is_mac else "gcc"
    cmd = [compiler, "-O3", "-Wall", "-Werror", "-shared", "-fPIC"]
    cmd.append("-mcpu=native" if is_mac else "-march=native")
    cmd.extend([str(_SRC), "-o", str(_LIB_PATH), "-lm"])
    subprocess.run(cmd, check=True)


def _load_lib() -> ctypes.CDLL:
    if not _LIB_PATH.exists() or _SRC.stat().st_mtime > _LIB_PATH.stat().st_mtime:
        _compile_lib()
    lib = ctypes.CDLL(str(_LIB_PATH))

    c_vp = ctypes.c_void_p
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u64p = ctypes.POINTER(ctypes.c_uint64)
    c_f32p = ctypes.POINTER(ctypes.c_float)

    lib.c_utt_state_sizeof.argtypes = []
    lib.c_utt_state_sizeof.restype = ctypes.c_int
    lib.c_utt_rules_sizeof.argtypes = []
    lib.c_utt_rules_sizeof.restype = ctypes.c_int
    lib.c_utt_v_floats.argtypes = []
    lib.c_utt_v_floats.restype = ctypes.c_int
    lib.c_utt_p_floats.argtypes = []
    lib.c_utt_p_floats.restype = ctypes.c_int

    lib.c_utt_vec_reset_random.argtypes = [c_vp, ctypes.POINTER(TrickRulesC), ctypes.c_int, ctypes.c_uint64]
    lib.c_utt_vec_reset_random.restype = None

    lib.c_utt_vec_reset_from_hands.argtypes = [
        c_vp, ctypes.POINTER(TrickRulesC), c_u64p, c_i32p, ctypes.c_int,
    ]
    lib.c_utt_vec_reset_from_hands.restype = None

    lib.c_utt_vec_step.argtypes = [c_vp, c_i32p, ctypes.c_int]
    lib.c_utt_vec_step.restype = None

    lib.c_utt_vec_get_meta.argtypes = [c_vp, ctypes.c_int, c_u8p, c_i32p, c_u8p, c_u8p, c_i8p, c_f32p]
    lib.c_utt_vec_get_meta.restype = None

    lib.c_utt_vec_get_state_debug.argtypes = [c_vp, ctypes.c_int, c_u8p, c_u8p, c_u8p, c_u8p, c_u8p, c_u8p]
    lib.c_utt_vec_get_state_debug.restype = None

    lib.c_utt_encode_v_batch.argtypes = [c_vp, ctypes.c_int, c_f32p, c_f32p, c_f32p]
    lib.c_utt_encode_v_batch.restype = None
    lib.c_utt_encode_p_batch.argtypes = [c_vp, ctypes.c_int, c_f32p, c_f32p, c_f32p, c_u8p]
    lib.c_utt_encode_p_batch.restype = None

    lib.c_utt_eval_v_batch.argtypes = [c_vp, ctypes.c_int, c_f32p, c_f32p]
    lib.c_utt_eval_v_batch.restype = None
    lib.c_utt_eval_p_batch.argtypes = [c_vp, ctypes.c_int, c_f32p, c_f32p]
    lib.c_utt_eval_p_batch.restype = None

    lib.c_utt_pimc_maxn_act.argtypes = [ctypes.POINTER(UTTObsC), ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.c_utt_pimc_maxn_act.restype = ctypes.c_int

    lib.c_utt_pass_plan.argtypes = [ctypes.POINTER(UTTObsC), c_f32p, ctypes.c_int, c_i32p, ctypes.c_uint64]
    lib.c_utt_pass_plan.restype = ctypes.c_int

    lib.c_utt_puct_act.argtypes = [
        ctypes.POINTER(UTTObsC),
        c_f32p,
        c_f32p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.c_utt_puct_act.restype = ctypes.c_int

    lib.c_utt_generate_data.argtypes = [
        ctypes.POINTER(TrickRulesC),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        c_f32p,
        c_f32p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        c_f32p,
        c_f32p,
        c_f32p,
        c_f32p,
        c_f32p,
        c_i32p,
        c_f32p,
        c_f32p,
        c_f32p,
        c_u8p,
        c_f32p,
        c_i32p,
    ]
    lib.c_utt_generate_data.restype = None

    lib.c_utt_benchmark_random_hands.argtypes = [ctypes.POINTER(TrickRulesC), ctypes.c_int, ctypes.c_uint64]
    lib.c_utt_benchmark_random_hands.restype = ctypes.c_int64

    lib.c_utt_eval_duplicate.argtypes = [
        ctypes.POINTER(TrickRulesC),
        ctypes.c_int,
        c_f32p,
        c_f32p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_f32p,
        c_f32p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        c_f32p,
        c_f32p,
        c_f32p,
        c_i32p,
        c_i32p,
    ]
    lib.c_utt_eval_duplicate.restype = None

    lib.c_utt_puct_batch_create.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.c_utt_puct_batch_create.restype = c_vp
    lib.c_utt_puct_batch_destroy.argtypes = [c_vp]
    lib.c_utt_puct_batch_destroy.restype = None
    lib.c_utt_puct_batch_start.argtypes = [
        c_vp,
        ctypes.POINTER(UTTObsC),
        ctypes.c_int,
        c_i32p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.c_utt_puct_batch_start.restype = None
    lib.c_utt_puct_batch_prepare.argtypes = [
        c_vp,
        c_f32p, c_f32p, c_f32p, c_i32p,
        c_f32p, c_f32p, c_f32p, c_u8p, c_i32p,
    ]
    lib.c_utt_puct_batch_prepare.restype = None
    lib.c_utt_puct_batch_apply.argtypes = [c_vp, c_f32p, c_f32p]
    lib.c_utt_puct_batch_apply.restype = None
    lib.c_utt_puct_batch_get_results.argtypes = [c_vp, ctypes.c_int, c_i32p, c_f32p]
    lib.c_utt_puct_batch_get_results.restype = None

    lib.c_utt_sp_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.c_utt_sp_create.restype = c_vp
    lib.c_utt_sp_destroy.argtypes = [c_vp]
    lib.c_utt_sp_destroy.restype = None
    lib.c_utt_sp_start_round.argtypes = [
        c_vp,
        ctypes.POINTER(TrickRulesC),
        ctypes.c_int,
        c_f32p, c_f32p, c_f32p, c_f32p, c_f32p, ctypes.c_int,
        c_f32p, c_f32p, c_f32p, c_u8p, c_f32p, ctypes.c_int,
    ]
    lib.c_utt_sp_start_round.restype = None
    lib.c_utt_sp_prepare.argtypes = [
        c_vp,
        c_f32p, c_f32p, c_f32p, c_i32p,
        c_f32p, c_f32p, c_f32p, c_u8p, c_i32p,
    ]
    lib.c_utt_sp_prepare.restype = None
    lib.c_utt_sp_apply.argtypes = [c_vp, c_f32p, c_f32p]
    lib.c_utt_sp_apply.restype = None
    lib.c_utt_sp_get_counts.argtypes = [c_vp, c_i32p, c_i32p, c_i32p]
    lib.c_utt_sp_get_counts.restype = None

    lib.c_utt_encode_pass_batch.argtypes = [
        ctypes.POINTER(UTTObsC),
        ctypes.c_int,
        ctypes.c_uint64,
        c_f32p, c_f32p, c_f32p, c_i32p,
    ]
    lib.c_utt_encode_pass_batch.restype = ctypes.c_int

    assert lib.c_utt_rules_sizeof() == ctypes.sizeof(TrickRulesC), (
        f"TrickRules ABI mismatch: C={lib.c_utt_rules_sizeof()} vs Py={ctypes.sizeof(TrickRulesC)}"
    )
    return lib


_LIB: ctypes.CDLL | None = None


def get_utt_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def c_utt_v_floats() -> int:
    return int(get_utt_lib().c_utt_v_floats())


def c_utt_p_floats() -> int:
    return int(get_utt_lib().c_utt_p_floats())


class VecUTTEnv:
    """Vectorized C-backed batch of `n` independent parameterized trick-taking games."""

    def __init__(self, n: int) -> None:
        self.lib = get_utt_lib()
        self.n = int(n)
        self._env_size = int(self.lib.c_utt_state_sizeof())
        self._buf = np.zeros(self.n * self._env_size, dtype=np.uint8)
        self._ptr = self._buf.ctypes.data

    def _pack_rules_array(self, rules_list: list[TrickRules] | TrickRules):
        ArrType = TrickRulesC * self.n
        if isinstance(rules_list, TrickRules):
            rc = rules_to_c(rules_list)
            return ArrType(*([rc] * self.n))
        assert len(rules_list) == self.n
        return ArrType(*[rules_to_c(r) for r in rules_list])

    def reset_random(self, rules: list[TrickRules] | TrickRules, seed: int = 42) -> None:
        r_arr = self._pack_rules_array(rules)
        self.lib.c_utt_vec_reset_random(
            self._ptr, r_arr, self.n, ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF)
        )

    def reset_from_hands(
        self,
        rules: list[TrickRules] | TrickRules,
        hands_list: list[list[list[int]]],
        starters: list[int] | np.ndarray | None = None,
    ) -> None:
        assert len(hands_list) == self.n
        r_arr = self._pack_rules_array(rules)
        h_arr = np.zeros((self.n, 4), dtype=np.uint64)
        for i, deal in enumerate(hands_list):
            for p in range(4):
                m = 0
                for c in deal[p]:
                    m |= 1 << c
                h_arr[i, p] = m
        st_arr = None if starters is None else np.ascontiguousarray(starters, dtype=np.int32)
        st_ptr = None if st_arr is None else st_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        self.lib.c_utt_vec_reset_from_hands(
            self._ptr, r_arr, h_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), st_ptr, self.n
        )

    def step(self, actions: np.ndarray | list[int]) -> None:
        acts = np.ascontiguousarray(actions, dtype=np.int32)
        self.lib.c_utt_vec_step(self._ptr, acts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), self.n)

    def get_meta(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mask = np.empty((self.n, 52), dtype=np.uint8)
        players = np.empty(self.n, dtype=np.int32)
        phase = np.empty(self.n, dtype=np.uint8)
        done = np.empty(self.n, dtype=np.uint8)
        moon = np.empty(self.n, dtype=np.int8)
        rewards = np.empty((self.n, 4), dtype=np.float32)
        self.lib.c_utt_vec_get_meta(
            self._ptr,
            self.n,
            mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            players.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            phase.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            done.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            moon.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return mask, players, phase, done, moon, rewards

    def get_debug(self) -> dict[str, np.ndarray]:
        tidx = np.empty(self.n, dtype=np.uint8)
        tlen = np.empty(self.n, dtype=np.uint8)
        tlead = np.empty(self.n, dtype=np.uint8)
        br = np.empty(self.n, dtype=np.uint8)
        tw = np.empty((self.n, 4), dtype=np.uint8)
        vd = np.empty((self.n, 4), dtype=np.uint8)
        self.lib.c_utt_vec_get_state_debug(
            self._ptr,
            self.n,
            tidx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tlead.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            br.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            vd.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return {
            "trick_index": tidx,
            "trick_len": tlen,
            "trick_leader": tlead,
            "suit_broken": br,
            "tricks_won": tw,
            "voids": vd,
        }

    def encode_v(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vc = np.empty((self.n, 52, UTT_VC_DIM), dtype=np.float32)
        vs = np.empty((self.n, 4, UTT_VS_DIM), dtype=np.float32)
        vg = np.empty((self.n, UTT_VG_DIM), dtype=np.float32)
        self.lib.c_utt_encode_v_batch(
            self._ptr,
            self.n,
            vc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return vc, vs, vg

    def encode_p(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pc = np.empty((self.n, 52, UTT_PC_DIM), dtype=np.float32)
        ps = np.empty((self.n, 4, UTT_PS_DIM), dtype=np.float32)
        pg = np.empty((self.n, UTT_PG_DIM), dtype=np.float32)
        pm = np.empty((self.n, 52), dtype=np.uint8)
        self.lib.c_utt_encode_p_batch(
            self._ptr,
            self.n,
            pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return pc, ps, pg, pm

    def eval_v(self, wv: np.ndarray) -> np.ndarray:
        wv_a = np.ascontiguousarray(wv, dtype=np.float32)
        out = np.empty((self.n, 4), dtype=np.float32)
        self.lib.c_utt_eval_v_batch(
            self._ptr,
            self.n,
            wv_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def eval_p(self, wp: np.ndarray) -> np.ndarray:
        wp_a = np.ascontiguousarray(wp, dtype=np.float32)
        out = np.empty((self.n, 52), dtype=np.float32)
        self.lib.c_utt_eval_p_batch(
            self._ptr,
            self.n,
            wp_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out


def c_utt_pimc_maxn_act(obs: UTTObsC, *, num_worlds: int = 24, node_budget: int = 120000, seed: int = 42) -> int:
    return int(
        get_utt_lib().c_utt_pimc_maxn_act(
            ctypes.byref(obs), int(num_worlds), int(node_budget), ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF)
        )
    )


def c_utt_pass_plan(obs: UTTObsC, wv: np.ndarray | None, *, num_worlds: int = 24, seed: int = 42) -> list[int]:
    wv_a = None if wv is None else np.ascontiguousarray(wv, dtype=np.float32)
    wv_p = None if wv_a is None else wv_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    best = (ctypes.c_int32 * 3)()
    got = int(
        get_utt_lib().c_utt_pass_plan(
            ctypes.byref(obs), wv_p, int(num_worlds), best, ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF)
        )
    )
    return [int(best[i]) for i in range(got)]


def c_utt_puct_act(
    obs: UTTObsC,
    wv: np.ndarray | None,
    wp: np.ndarray | None,
    num_iterations: int,
    *,
    c_puct: float = 1.25,
    fpu_reduction: float = 0.08,
    endgame_trick: int = 9,
    endgame_worlds: int = 24,
    seed: int = 42,
) -> int:
    wv_a = None if wv is None else np.ascontiguousarray(wv, dtype=np.float32)
    wp_a = None if wp is None else np.ascontiguousarray(wp, dtype=np.float32)
    wv_p = None if wv_a is None else wv_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    wp_p = None if wp_a is None else wp_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    return int(
        get_utt_lib().c_utt_puct_act(
            ctypes.byref(obs),
            wv_p,
            wp_p,
            int(num_iterations),
            float(c_puct),
            float(fpu_reduction),
            int(endgame_trick),
            int(endgame_worlds),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


def c_utt_generate_data(
    rules_list: list[TrickRules],
    *,
    full_iters: int = 240,
    fast_iters: int = 48,
    full_prob: float = 0.25,
    wv: np.ndarray | None = None,
    wp: np.ndarray | None = None,
    c_puct: float = 1.25,
    dirichlet_eps: float = 0.20,
    pass_worlds: int = 12,
    endgame_trick: int = 9,
    seed: int = 42,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    n_hands = len(rules_list)
    ArrType = TrickRulesC * n_hands
    r_arr = ArrType(*[rules_to_c(r) for r in rules_list])

    max_v = n_hands * 34
    max_p = n_hands * 36

    vc = np.empty((max_v, 52, UTT_VC_DIM), dtype=np.float32)
    vs = np.empty((max_v, 4, UTT_VS_DIM), dtype=np.float32)
    vg = np.empty((max_v, UTT_VG_DIM), dtype=np.float32)
    vy = np.empty((max_v, 4), dtype=np.float32)
    vaux = np.empty((max_v, 8), dtype=np.float32)
    vcnt = ctypes.c_int32(0)

    pc = np.empty((max_p, 52, UTT_PC_DIM), dtype=np.float32)
    ps = np.empty((max_p, 4, UTT_PS_DIM), dtype=np.float32)
    pg = np.empty((max_p, UTT_PG_DIM), dtype=np.float32)
    pm = np.empty((max_p, 52), dtype=np.uint8)
    ppi = np.empty((max_p, 52), dtype=np.float32)
    pcnt = ctypes.c_int32(0)

    wv_a = None if wv is None else np.ascontiguousarray(wv, dtype=np.float32)
    wp_a = None if wp is None else np.ascontiguousarray(wp, dtype=np.float32)
    wv_p = None if wv_a is None else wv_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    wp_p = None if wp_a is None else wp_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    get_utt_lib().c_utt_generate_data(
        r_arr,
        n_hands,
        int(full_iters),
        int(fast_iters),
        float(full_prob),
        wv_p,
        wp_p,
        float(c_puct),
        float(dirichlet_eps),
        int(pass_worlds),
        int(endgame_trick),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        vc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vaux.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(vcnt),
        pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ppi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(pcnt),
    )

    nv = int(vcnt.value)
    np_ = int(pcnt.value)
    return (
        vc[:nv].copy(), vs[:nv].copy(), vg[:nv].copy(), vy[:nv].copy(), vaux[:nv].copy(),
        pc[:np_].copy(), ps[:np_].copy(), pg[:np_].copy(), pm[:np_].copy(), ppi[:np_].copy(),
    )


def c_utt_benchmark_random_hands(rules: TrickRules, n_hands: int = 50000, seed: int = 42) -> int:
    rc = rules_to_c(rules)
    return int(
        get_utt_lib().c_utt_benchmark_random_hands(
            ctypes.byref(rc), int(n_hands), ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF)
        )
    )


def c_utt_eval_duplicate(
    rules: TrickRules,
    num_deals: int,
    *,
    wv_c: np.ndarray | None,
    wp_c: np.ndarray | None,
    iters_c: int,
    c_puct_c: float = 1.25,
    fpu_c: float = 0.08,
    pass_worlds_c: int = 16,
    eg_trick_c: int = 9,
    eg_worlds_c: int = 24,
    wv_b: np.ndarray | None,
    wp_b: np.ndarray | None,
    iters_b: int,
    c_puct_b: float = 1.25,
    fpu_b: float = 0.08,
    pass_worlds_b: int = 16,
    eg_trick_b: int = 9,
    eg_worlds_b: int = 24,
    seed: int = 42,
) -> tuple[np.ndarray, float, float, int, int]:
    rc = rules_to_c(rules)
    wvc_a = None if wv_c is None else np.ascontiguousarray(wv_c, dtype=np.float32)
    wpc_a = None if wp_c is None else np.ascontiguousarray(wp_c, dtype=np.float32)
    wvb_a = None if wv_b is None else np.ascontiguousarray(wv_b, dtype=np.float32)
    wpb_a = None if wp_b is None else np.ascontiguousarray(wp_b, dtype=np.float32)

    wvc_p = None if wvc_a is None else wvc_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    wpc_p = None if wpc_a is None else wpc_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    wvb_p = None if wvb_a is None else wvb_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    wpb_p = None if wpb_a is None else wpb_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    diffs = np.empty(num_deals, dtype=np.float32)
    c_mean = ctypes.c_float(0.0)
    b_mean = ctypes.c_float(0.0)
    c_moons = ctypes.c_int32(0)
    b_moons = ctypes.c_int32(0)

    get_utt_lib().c_utt_eval_duplicate(
        ctypes.byref(rc),
        int(num_deals),
        wvc_p,
        wpc_p,
        int(iters_c),
        float(c_puct_c),
        float(fpu_c),
        int(pass_worlds_c),
        int(eg_trick_c),
        int(eg_worlds_c),
        wvb_p,
        wpb_p,
        int(iters_b),
        float(c_puct_b),
        float(fpu_b),
        int(pass_worlds_b),
        int(eg_trick_b),
        int(eg_worlds_b),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        diffs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(c_mean),
        ctypes.byref(b_mean),
        ctypes.byref(c_moons),
        ctypes.byref(b_moons),
    )
    return diffs, float(c_mean.value), float(b_mean.value), int(c_moons.value), int(b_moons.value)


def c_utt_encode_pass_batch(
    obs: UTTObsC,
    *,
    num_worlds: int = 16,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Encode all C(13, k_pass) x num_worlds post-pass states for 1-shot batched GPU pass planning."""
    k_pass = int(obs.rules.pass_count)
    max_combos = 286 if k_pass == 3 else 78
    total = max_combos * max(1, int(num_worlds))
    vc = np.empty((total, 52, UTT_VC_DIM), dtype=np.float32)
    vs = np.empty((total, 4, UTT_VS_DIM), dtype=np.float32)
    vg = np.empty((total, UTT_VG_DIM), dtype=np.float32)
    combos = np.empty((max_combos, 3), dtype=np.int32)
    nc = int(
        get_utt_lib().c_utt_encode_pass_batch(
            ctypes.byref(obs),
            int(num_worlds),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
            vc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            combos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    )
    rows = nc * max(1, int(num_worlds))
    return vc[:rows], vs[:rows], vg[:rows], combos[:nc], nc


class VecUTTPuctBatch:
    """Batched C Multi-Tree SO-ISMCTS engine for GPU-batched neural V+P inference."""

    def __init__(self, batch_size: int, max_iters: int = 400) -> None:
        self.lib = get_utt_lib()
        self.batch_size = int(batch_size)
        self.max_iters = int(max_iters)
        self._h = self.lib.c_utt_puct_batch_create(self.batch_size, self.max_iters)
        self.vc = np.empty((self.batch_size, 52, UTT_VC_DIM), dtype=np.float32)
        self.vs = np.empty((self.batch_size, 4, UTT_VS_DIM), dtype=np.float32)
        self.vg = np.empty((self.batch_size, UTT_VG_DIM), dtype=np.float32)
        self.pc = np.empty((self.batch_size, 52, UTT_PC_DIM), dtype=np.float32)
        self.ps = np.empty((self.batch_size, 4, UTT_PS_DIM), dtype=np.float32)
        self.pg = np.empty((self.batch_size, UTT_PG_DIM), dtype=np.float32)
        self.pm = np.empty((self.batch_size, 52), dtype=np.uint8)

    def close(self) -> None:
        if getattr(self, "_h", None):
            self.lib.c_utt_puct_batch_destroy(self._h)
            self._h = None

    def __del__(self) -> None:
        self.close()

    def search(
        self,
        obs_list: list[UTTObsC],
        eval_v_fn,
        eval_p_fn,
        *,
        iters: int | list[int] = 400,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.08,
        dirichlet_eps: float = 0.0,
        endgame_trick: int = 9,
        endgame_worlds: int = 24,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(obs_list)
        assert 1 <= n <= self.batch_size
        ArrT = UTTObsC * n
        obs_arr = ArrT(*obs_list)
        if isinstance(iters, int):
            it_arr = np.full(n, iters, dtype=np.int32)
        else:
            it_arr = np.ascontiguousarray(iters, dtype=np.int32)

        self.lib.c_utt_puct_batch_start(
            self._h,
            obs_arr,
            n,
            it_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            float(c_puct),
            float(fpu_reduction),
            float(dirichlet_eps),
            int(endgame_trick),
            int(endgame_worlds),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )

        nv_c = ctypes.c_int32(0)
        np_c = ctypes.c_int32(0)
        while True:
            self.lib.c_utt_puct_batch_prepare(
                self._h,
                self.vc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.vg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(nv_c),
                self.pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.pm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(np_c),
            )
            nv = int(nv_c.value)
            np_ = int(np_c.value)
            if nv == 0 and np_ == 0:
                break
            v_res = (
                np.ascontiguousarray(eval_v_fn(self.vc[:nv], self.vs[:nv], self.vg[:nv]), dtype=np.float32)
                if nv > 0
                else np.empty((0, 4), dtype=np.float32)
            )
            p_res = (
                np.ascontiguousarray(
                    eval_p_fn(self.pc[:np_], self.ps[:np_], self.pg[:np_], self.pm[:np_]), dtype=np.float32
                )
                if np_ > 0
                else np.empty((0, 52), dtype=np.float32)
            )
            self.lib.c_utt_puct_batch_apply(
                self._h,
                v_res.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if nv > 0 else None,
                p_res.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if np_ > 0 else None,
            )

        moves = np.empty(n, dtype=np.int32)
        pis = np.empty((n, 52), dtype=np.float32)
        self.lib.c_utt_puct_batch_get_results(
            self._h,
            n,
            moves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pis.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return moves, pis


class VecUTTSelfPlayPool:
    """Continuous-refill B-slot GPU-batched multi-game self-play data generator."""

    def __init__(
        self,
        batch_size: int = 512,
        *,
        full_iters: int = 200,
        fast_iters: int = 40,
        full_prob: float = 0.25,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.08,
        dirichlet_eps: float = 0.20,
        pass_cands: int = 24,
        endgame_trick: int = 9,
        seed: int = 42,
    ) -> None:
        self.lib = get_utt_lib()
        self.batch_size = int(batch_size)
        self._h = self.lib.c_utt_sp_create(
            self.batch_size,
            int(full_iters),
            int(fast_iters),
            float(full_prob),
            float(c_puct),
            float(fpu_reduction),
            float(dirichlet_eps),
            int(pass_cands),
            int(endgame_trick),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
        self.vc = np.empty((self.batch_size, 52, UTT_VC_DIM), dtype=np.float32)
        self.vs = np.empty((self.batch_size, 4, UTT_VS_DIM), dtype=np.float32)
        self.vg = np.empty((self.batch_size, UTT_VG_DIM), dtype=np.float32)
        self.pc = np.empty((self.batch_size, 52, UTT_PC_DIM), dtype=np.float32)
        self.ps = np.empty((self.batch_size, 4, UTT_PS_DIM), dtype=np.float32)
        self.pg = np.empty((self.batch_size, UTT_PG_DIM), dtype=np.float32)
        self.pm = np.empty((self.batch_size, 52), dtype=np.uint8)

    def close(self) -> None:
        if getattr(self, "_h", None):
            self.lib.c_utt_sp_destroy(self._h)
            self._h = None

    def __del__(self) -> None:
        self.close()

    def generate_round(
        self,
        rules_list: list[TrickRules],
        eval_v_fn,
        eval_p_fn,
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
        dict[str, int],
    ]:
        n_hands = len(rules_list)
        ArrT = TrickRulesC * n_hands
        r_arr = ArrT(*[rules_to_c(r) for r in rules_list])

        max_v = n_hands * 34
        max_p = n_hands * 36

        out_vc = np.empty((max_v, 52, UTT_VC_DIM), dtype=np.float32)
        out_vs = np.empty((max_v, 4, UTT_VS_DIM), dtype=np.float32)
        out_vg = np.empty((max_v, UTT_VG_DIM), dtype=np.float32)
        out_vy = np.empty((max_v, 4), dtype=np.float32)
        out_vaux = np.empty((max_v, 8), dtype=np.float32)

        out_pc = np.empty((max_p, 52, UTT_PC_DIM), dtype=np.float32)
        out_ps = np.empty((max_p, 4, UTT_PS_DIM), dtype=np.float32)
        out_pg = np.empty((max_p, UTT_PG_DIM), dtype=np.float32)
        out_pm = np.empty((max_p, 52), dtype=np.uint8)
        out_ppi = np.empty((max_p, 52), dtype=np.float32)

        self.lib.c_utt_sp_start_round(
            self._h,
            r_arr,
            n_hands,
            out_vc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_vg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_vy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_vaux.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            max_v,
            out_pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_pm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_ppi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            max_p,
        )

        nv_c = ctypes.c_int32(0)
        np_c = ctypes.c_int32(0)
        gpu_steps = 0
        v_evals = 0
        p_evals = 0
        while True:
            self.lib.c_utt_sp_prepare(
                self._h,
                self.vc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.vs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.vg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(nv_c),
                self.pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.pm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(np_c),
            )
            nv = int(nv_c.value)
            np_ = int(np_c.value)
            if nv == 0 and np_ == 0:
                break
            gpu_steps += 1
            v_evals += nv
            p_evals += np_
            v_res = (
                np.ascontiguousarray(eval_v_fn(self.vc[:nv], self.vs[:nv], self.vg[:nv]), dtype=np.float32)
                if nv > 0
                else np.empty((0, 4), dtype=np.float32)
            )
            p_res = (
                np.ascontiguousarray(
                    eval_p_fn(self.pc[:np_], self.ps[:np_], self.pg[:np_], self.pm[:np_]), dtype=np.float32
                )
                if np_ > 0
                else np.empty((0, 52), dtype=np.float32)
            )
            self.lib.c_utt_sp_apply(
                self._h,
                v_res.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if nv > 0 else None,
                p_res.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if np_ > 0 else None,
            )

        done_c = ctypes.c_int32(0)
        vt_c = ctypes.c_int32(0)
        pt_c = ctypes.c_int32(0)
        self.lib.c_utt_sp_get_counts(self._h, ctypes.byref(done_c), ctypes.byref(vt_c), ctypes.byref(pt_c))
        vt = int(vt_c.value)
        pt = int(pt_c.value)
        stats = {
            "completed_hands": int(done_c.value),
            "gpu_steps": gpu_steps,
            "v_evals": v_evals,
            "p_evals": p_evals,
        }
        return (
            out_vc[:vt].copy(), out_vs[:vt].copy(), out_vg[:vt].copy(), out_vy[:vt].copy(), out_vaux[:vt].copy(),
            out_pc[:pt].copy(), out_ps[:pt].copy(), out_pg[:pt].copy(), out_pm[:pt].copy(), out_ppi[:pt].copy(),
            stats,
        )

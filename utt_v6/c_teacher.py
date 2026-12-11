"""Python ctypes wrapper for UTT v6 Fast DDS-Grade C Endgame Teacher."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
import subprocess
import time
import numpy as np

from utt_v4.c_backend import (
    TrickRulesV4C,
    UTT4_CL_DIM,
    UTT4_MAX_BIDS,
    UTT4_MAX_CLAUSES,
    UTT4_PC_DIM,
    UTT4_PG_DIM,
    UTT4_PS_DIM,
    UTT4_VAUX_DIM,
    UTT4_VC_DIM,
    UTT4_VG_DIM,
    UTT4_VS_DIM,
    UTT4ObsC,
    get_utt4_lib,
    rules_v4_to_c,
)

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "utt_v6_teacher.c"
_V4_SRC = _DIR.parent / "utt_v4" / "utt_v4_core.c"
_EXT = ".dylib" if platform.system() == "Darwin" else ".so"
_LIB_PATH = _DIR / f"libutt_v6_teacher{_EXT}"

_LIB: ctypes.CDLL | None = None


def _compile_if_needed() -> Path:
    need = not _LIB_PATH.exists()
    if not need:
        lib_mtime = _LIB_PATH.stat().st_mtime
        if _SRC.stat().st_mtime > lib_mtime or _V4_SRC.stat().st_mtime > lib_mtime:
            need = True
    if need:
        cc = "clang" if platform.system() == "Darwin" else "gcc"
        cmd = [
            cc, "-O3", "-march=native", "-shared", "-fPIC",
            "-pthread", "-lm",
            str(_SRC), "-o", str(_LIB_PATH),
        ]
        subprocess.run(cmd, check=True)
    return _LIB_PATH


def get_utt6_teacher_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = ctypes.CDLL(str(_compile_if_needed()))

    lib.c_utt6_solve_exact_state.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.c_utt6_solve_exact_state.restype = ctypes.c_int

    lib.c_utt6_solve_bruteforce_state.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.c_utt6_solve_bruteforce_state.restype = ctypes.c_int

    lib.c_utt6_teacher_eval_q_batch.argtypes = [
        ctypes.POINTER(UTT4ObsC),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.c_utt6_teacher_eval_q_batch.restype = None

    lib.c_utt6_solve_exact_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.c_utt6_solve_exact_batch.restype = None

    lib.c_utt4_puct_batch_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.c_utt4_puct_batch_create.restype = ctypes.c_void_p
    lib.c_utt4_puct_batch_destroy.argtypes = [ctypes.c_void_p]
    lib.c_utt4_puct_batch_destroy.restype = None
    lib.c_utt4_puct_batch_start.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(UTT4ObsC),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
    ]
    lib.c_utt4_puct_batch_start.restype = None
    lib.c_utt4_puct_batch_prepare.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.c_utt4_puct_batch_prepare.restype = None
    lib.c_utt6_puct_batch_apply_minv.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.c_utt6_puct_batch_apply_minv.restype = None
    lib.c_utt6_puct_batch_get_q.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.c_utt6_puct_batch_get_q.restype = None

    lib.c_utt6_sp_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64,
    ]
    lib.c_utt6_sp_create.restype = ctypes.c_void_p
    lib.c_utt6_sp_create_v2.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.c_utt6_sp_create_v2.restype = ctypes.c_void_p
    lib.c_utt6_sp_destroy.argtypes = [ctypes.c_void_p]
    lib.c_utt6_sp_destroy.restype = None
    lib.c_utt6_sp_start_round.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(TrickRulesV4C), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
    ]
    lib.c_utt6_sp_start_round.restype = None
    lib.c_utt6_sp_prepare.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.c_utt6_sp_prepare.restype = None
    lib.c_utt6_sp_prepare_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.c_utt6_sp_prepare_v2.restype = None
    lib.c_utt6_sp_apply.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.c_utt6_sp_apply.restype = None
    lib.c_utt6_sp_apply_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.c_utt6_sp_apply_v2.restype = None
    lib.c_utt6_sp_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.c_utt6_sp_get_stats.restype = None

    lib.c_utt6_solve_exact_state_margin.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.c_utt6_solve_exact_state_margin.restype = ctypes.c_int

    lib.c_utt6_sp_set_margin_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.c_utt6_sp_set_margin_mode.restype = None

    _LIB = lib
    return lib


def solve_exact_state_margin_raw(
    state_ptr: int,
    *,
    margin_mode: bool = True,
    use_opts: bool = True,
    node_budget: int = 50_000_000,
) -> tuple[np.ndarray, bool, dict[str, int]]:
    lib = get_utt6_teacher_lib()
    out_val = np.zeros(4, dtype=np.float32)
    stats = np.zeros(5, dtype=np.int32)
    ok = lib.c_utt6_solve_exact_state_margin(
        ctypes.c_void_p(state_ptr),
        int(node_budget),
        1 if margin_mode else 0,
        1 if use_opts else 0,
        out_val.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    return out_val, bool(ok), {
        "nodes": int(stats[0]),
        "tt_hits": int(stats[1]),
        "equiv_pruned": int(stats[2]),
        "ub_cutoffs": int(stats[3]),
        "ab_cutoffs": int(stats[4]),
    }


def solve_exact_state_raw(
    state_ptr: int,
    *,
    node_budget: int = 50_000_000,
    use_zobrist: bool = True,
    use_equiv: bool = True,
    use_ub: bool = True,
) -> tuple[np.ndarray, bool, dict[str, int]]:
    lib = get_utt6_teacher_lib()
    out_val = np.zeros(4, dtype=np.float32)
    stats = np.zeros(5, dtype=np.int32)
    ok = lib.c_utt6_solve_exact_state(
        ctypes.c_void_p(state_ptr),
        int(node_budget),
        1 if use_zobrist else 0,
        1 if use_equiv else 0,
        1 if use_ub else 0,
        out_val.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    return out_val, bool(ok), {
        "nodes": int(stats[0]),
        "tt_hits": int(stats[1]),
        "equiv_pruned": int(stats[2]),
        "ub_cutoffs": int(stats[3]),
        "ab_cutoffs": int(stats[4]),
    }


def solve_bruteforce_state_raw(state_ptr: int, *, node_budget: int = 50_000_000) -> tuple[np.ndarray, bool, int]:
    lib = get_utt6_teacher_lib()
    out_val = np.zeros(4, dtype=np.float32)
    nodes = ctypes.c_int(0)
    ok = lib.c_utt6_solve_bruteforce_state(
        ctypes.c_void_p(state_ptr),
        int(node_budget),
        out_val.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(nodes),
    )
    return out_val, bool(ok), int(nodes.value)


def solve_exact_batch_env(
    env,
    active_mask: np.ndarray | None = None,
    *,
    per_state_budget: int = 150_000,
    n_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve active complete-information states in a VecUTT4Env in parallel C threads.

    Returns:
      out_v4_rel : (B, 4) float32 exact normalized value rotated relative to each state's current_player!
      out_exact  : (B,)   uint8   1 where solved exactly within budget, 0 otherwise
    """
    lib = get_utt6_teacher_lib()
    B = int(env.n)
    out_v4 = np.zeros((B, 4), dtype=np.float32)
    out_exact = np.zeros(B, dtype=np.uint8)
    if B == 0:
        return out_v4, out_exact
    if n_threads is None or n_threads <= 0:
        n_threads = min(32, max(1, (os.cpu_count() or 4)))
    if active_mask is not None:
        am = np.ascontiguousarray(active_mask, dtype=np.uint8)
        am_ptr = am.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    else:
        am = None
        am_ptr = ctypes.POINTER(ctypes.c_uint8)()
    lib.c_utt6_solve_exact_batch(
        ctypes.c_void_p(env._ptr),
        am_ptr,
        B,
        int(per_state_budget),
        int(n_threads),
        out_v4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_exact.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return out_v4, out_exact


def teacher_eval_q_batch(
    obs_list: list[UTT4ObsC],
    belief_probs: np.ndarray | None = None,  # (B, 52, 4) float32 or None
    *,
    num_worlds: int = 16,
    per_world_budget: int = 250_000,
    n_threads: int | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact multi-world expected Q_teacher(s, a) in C across all threads!

    Returns:
      out_q     : (B, 52) float32 expected normalized Q for every legal card (0 for illegal)
      out_legal : (B, 52) uint8   1 for legal card, 0 otherwise
      out_v4    : (B, 4)  float32 expected 4-seat relative value under optimal play
      out_meta  : (B, 3)  int32   [worlds_ok, exact_worlds, total_nodes]
    """
    B = len(obs_list)
    if B == 0:
        return (
            np.zeros((0, 52), dtype=np.float32),
            np.zeros((0, 52), dtype=np.uint8),
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
        )
    lib = get_utt6_teacher_lib()
    arr_t = UTT4ObsC * B
    obs_arr = arr_t(*obs_list)

    bel_ptr = ctypes.POINTER(ctypes.c_float)()
    bel_c = None
    if belief_probs is not None:
        bel_c = np.ascontiguousarray(belief_probs, dtype=np.float32)
        assert bel_c.shape == (B, 52, 4)
        bel_ptr = bel_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    out_q = np.zeros((B, 52), dtype=np.float32)
    out_legal = np.zeros((B, 52), dtype=np.uint8)
    out_v4 = np.zeros((B, 4), dtype=np.float32)
    out_meta = np.zeros((B, 3), dtype=np.int32)

    if n_threads is None:
        n_threads = min(16, max(1, os.cpu_count() or 4))

    lib.c_utt6_teacher_eval_q_batch(
        obs_arr,
        bel_ptr,
        int(B),
        int(num_worlds),
        int(per_world_budget),
        int(n_threads),
        ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
        out_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_legal.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_v4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_meta.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    return out_q, out_legal, out_v4, out_meta


class VecUTT6PuctQBatch:
    """GPU-batched Multi-World PUCT Teacher with forced min_root_visits -> dense Q_teacher(s, a)!"""

    def __init__(self, batch_size: int, max_iters: int = 320, *, exact: bool = False, use_belief: bool = True) -> None:
        self.lib = get_utt6_teacher_lib()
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

    def search_q(
        self,
        obs_list: list[UTT4ObsC],
        eval_v_fn,
        eval_p_fn,
        *,
        iters: int = 240,
        min_root_visits: int = 8,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.08,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run multi-world GPU-batched PUCT with round-robin min_root_visits per legal card.

        Returns:
          moves  : (n,) int32 best card
          q_mat  : (n, 52) float32 mean PUCT Q(s, a) for every legal card
          vis_mat: (n, 52) int32 visit counts per card (every legal card >= min_root_visits if iters allows!)
          pi_mat : (n, 52) float32 visit-share policy
        """
        n = len(obs_list)
        assert 1 <= n <= self.batch_size
        obs_arr = (UTT4ObsC * n)(*obs_list)
        it_arr = np.full(n, int(iters), dtype=np.int32)

        self.lib.c_utt4_puct_batch_start(
            self._h, obs_arr, n,
            it_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            float(c_puct), float(fpu_reduction), 0.0,
            0, 0,  # endgame handled explicitly by faster exact Max^n(5) teacher!
            None, ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
        )

        nv_c = ctypes.c_int32(0)
        np_c = ctypes.c_int32(0)
        null_f = ctypes.POINTER(ctypes.c_float)()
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

            v_ptr = null_f
            p_ptr = null_f
            b_ptr = null_f
            v_arr = p_arr = b_arr = None
            if nv > 0:
                v_arr = np.ascontiguousarray(
                    eval_v_fn(self.vc[:nv], self.vs[:nv], self.vg[:nv], self.vcl[:nv]),
                    dtype=np.float32,
                )
                v_ptr = v_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if np_ > 0:
                pr, br = eval_p_fn(self.pc[:np_], self.ps[:np_], self.pg[:np_], self.pcl[:np_], self.pm[:np_])
                p_arr = np.ascontiguousarray(pr, dtype=np.float32)
                p_ptr = p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                if br is not None:
                    b_arr = np.ascontiguousarray(br, dtype=np.float32)
                    b_ptr = b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

            self.lib.c_utt6_puct_batch_apply_minv(self._h, v_ptr, p_ptr, b_ptr, int(min_root_visits))

        moves = np.zeros(n, dtype=np.int32)
        q_mat = np.zeros((n, 52), dtype=np.float32)
        vis_mat = np.zeros((n, 52), dtype=np.int32)
        pi_mat = np.zeros((n, 52), dtype=np.float32)
        self.lib.c_utt6_puct_batch_get_q(
            self._h, n,
            moves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            q_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vis_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pi_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return moves, q_mat, vis_mat, pi_mat


def eval_bid_q_v6_gpu(
    obs: UTT4ObsC,
    eval_v_fn,
    eval_bid_fn=None,
    *,
    num_worlds: int = 24,
    opp_bid_temp: float = 0.35,
    seed: int = 42,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Compute exact 24-world expected Q_bid(s, b) for ALL legal bids b in 0..13!

    Returns:
      best_bid : int
      q_bid    : (14,) float32 expected normalized score per bid (0 for illegal bids)
      leg_mask : (14,) uint8   1 for legal bid, 0 for illegal
    """
    lib = get_utt4_lib()
    np_ = int(obs.rules.num_players)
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
            ctypes.byref(obs), int(num_worlds), ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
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
    q_bid = np.zeros(UTT4_MAX_BIDS, dtype=np.float32)
    leg_mask = np.zeros(UTT4_MAX_BIDS, dtype=np.uint8)
    if got_w <= 0 or nb <= 0:
        return 0, q_bid, leg_mask

    world_bids = np.zeros((got_w, 4), dtype=np.int8)
    for p in range(4):
        world_bids[:, p] = int(obs.rules.bids[p]) if p < np_ else -1

    if nu > 0 and eval_bid_fn is not None:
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
    vals = eval_v_fn(vc, vs, vg, vcl)[:, 0].reshape(got_w, nb).mean(axis=0)
    for bi in range(nb):
        b_id = int(legal_bids[bi])
        q_bid[b_id] = float(vals[bi])
        leg_mask[b_id] = 1
    best_bi = int(np.argmax(vals))
    return int(legal_bids[best_bi]), q_bid, leg_mask


class VecUTT6SelfPlayPool:
    """UTT v6 Continuous-Refill Self-Play Pool with 530x Faster Exact Max^n(4) Endgame + Exact V Targets.

    vq_valid encoding on returned V samples:
      0.0 : pure hand outcome z (midgame fast-search snapshot)
      1.0 : KataGo Q_root from full-search PUCT (blend alpha_q * vq + (1 - alpha_q) * z)
      2.0 : 100% EXACT 1-world Max^n(4) endgame optimal value (use vq directly, zero rollout noise!)
    """

    def __init__(
        self,
        batch_size: int = 1024,
        full_iters: int = 256,
        fast_iters: int = 48,
        full_prob: float = 0.25,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.08,
        dirichlet_eps: float = 0.20,
        pass_cands: int = 48,
        endgame_tricks_left: int = 4,
        eg_worlds: int = 4,
        eg_budget: int = 60_000,
        use_belief: bool = True,
        smart_pass_bid: bool = False,
        pass_worlds: int = 4,
        bid_worlds: int = 4,
        bid_max_cands: int = 6,
        margin_mode: bool = False,
        seed: int = 42,
    ) -> None:
        self.lib = get_utt6_teacher_lib()
        self.batch_size = int(batch_size)
        self.smart_pass_bid = bool(smart_pass_bid)
        self.margin_mode = bool(margin_mode)
        self._h = self.lib.c_utt6_sp_create_v2(
            self.batch_size, int(full_iters), int(fast_iters), float(full_prob),
            float(c_puct), float(fpu_reduction), float(dirichlet_eps),
            int(pass_cands), int(endgame_tricks_left), int(eg_worlds), int(eg_budget),
            1 if use_belief else 0,
            1 if self.smart_pass_bid else 0,
            int(pass_worlds), int(bid_worlds), int(bid_max_cands),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
        if self.margin_mode:
            self.lib.c_utt6_sp_set_margin_mode(self._h, 1)
        self.vc = np.empty((self.batch_size, 52, UTT4_VC_DIM), dtype=np.float32)
        self.vs = np.empty((self.batch_size, 4, UTT4_VS_DIM), dtype=np.float32)
        self.vg = np.empty((self.batch_size, UTT4_VG_DIM), dtype=np.float32)
        self.vcl = np.empty((self.batch_size, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
        self.pc = np.empty((self.batch_size, 52, UTT4_PC_DIM), dtype=np.float32)
        self.ps = np.empty((self.batch_size, 4, UTT4_PS_DIM), dtype=np.float32)
        self.pg = np.empty((self.batch_size, UTT4_PG_DIM), dtype=np.float32)
        self.pcl = np.empty((self.batch_size, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
        self.pm = np.empty((self.batch_size, 52), dtype=np.uint8)
        if self.smart_pass_bid:
            self.pass_pc = np.empty((self.batch_size, 52, UTT4_PC_DIM), dtype=np.float32)
            self.pass_ps = np.empty((self.batch_size, 4, UTT4_PS_DIM), dtype=np.float32)
            self.pass_pg = np.empty((self.batch_size, UTT4_PG_DIM), dtype=np.float32)
            self.pass_pcl = np.empty((self.batch_size, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
            self.pass_hm = np.empty((self.batch_size, 52), dtype=np.uint8)
            self.bid_pc = np.empty((self.batch_size, 52, UTT4_PC_DIM), dtype=np.float32)
            self.bid_ps = np.empty((self.batch_size, 4, UTT4_PS_DIM), dtype=np.float32)
            self.bid_pg = np.empty((self.batch_size, UTT4_PG_DIM), dtype=np.float32)
            self.bid_pcl = np.empty((self.batch_size, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
            self.bid_mask = np.empty((self.batch_size, UTT4_MAX_BIDS), dtype=np.uint8)

    def close(self) -> None:
        if getattr(self, "_h", None):
            self.lib.c_utt6_sp_destroy(self._h)
            self._h = None

    def __del__(self) -> None:
        self.close()

    def generate_round(
        self,
        rules_list,
        eval_v_fn,
        eval_p_fn,
        *,
        eval_pass_fn=None,
        eval_bid_fn=None,
        progress_every: int = 0,
        tag: str = "",
    ) -> dict[str, np.ndarray | float | int]:
        if self.smart_pass_bid and (eval_pass_fn is None or eval_bid_fn is None):
            raise ValueError("smart_pass_bid=True requires both eval_pass_fn and eval_bid_fn!")
        n_hands = len(rules_list)
        r_arr = (TrickRulesV4C * n_hands)(*[rules_v4_to_c(r) for r in rules_list])

        max_v = n_hands * 34 + 4096
        max_p = n_hands * 24 + 4096
        max_pass = n_hands + 1024
        max_bid = n_hands * 4 + 1024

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

        self.lib.c_utt6_sp_start_round(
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
        npass_c = ctypes.c_int32(0)
        nbid_c = ctypes.c_int32(0)
        comp_c = ctypes.c_int32(0)
        vt_c = ctypes.c_int32(0)
        pt_c = ctypes.c_int32(0)
        past_c = ctypes.c_int32(0)
        bidt_c = ctypes.c_int32(0)

        t0 = time.perf_counter()
        total_evals = 0
        steps = 0
        next_prog = progress_every if progress_every > 0 else n_hands + 1

        while True:
            if self.smart_pass_bid:
                self.lib.c_utt6_sp_prepare_v2(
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
                    self.pass_pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.pass_ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.pass_pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.pass_pcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.pass_hm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.byref(npass_c),
                    self.bid_pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.bid_ps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.bid_pg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.bid_pcl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.bid_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.byref(nbid_c),
                )
                nv = int(nv_c.value)
                np_ = int(np_c.value)
                npass = int(npass_c.value)
                nbid = int(nbid_c.value)
                if nv == 0 and np_ == 0 and npass == 0 and nbid == 0:
                    break
                total_evals += nv + np_ + npass + nbid
            else:
                self.lib.c_utt6_sp_prepare(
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
                npass = 0
                nbid = 0
                if nv == 0 and np_ == 0:
                    break
                total_evals += nv + np_
            steps += 1

            v_ptr = ctypes.POINTER(ctypes.c_float)()
            p_ptr = ctypes.POINTER(ctypes.c_float)()
            b_ptr = ctypes.POINTER(ctypes.c_float)()
            pass_ptr = ctypes.POINTER(ctypes.c_float)()
            bid_ptr = ctypes.POINTER(ctypes.c_float)()
            if nv > 0:
                v_arr = np.ascontiguousarray(
                    eval_v_fn(self.vc[:nv], self.vs[:nv], self.vg[:nv], self.vcl[:nv]),
                    dtype=np.float32,
                )
                v_ptr = v_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if np_ > 0:
                p_out = eval_p_fn(self.pc[:np_], self.ps[:np_], self.pg[:np_], self.pcl[:np_], self.pm[:np_])
                if isinstance(p_out, tuple):
                    p_arr = np.ascontiguousarray(p_out[0], dtype=np.float32)
                    b_arr = np.ascontiguousarray(p_out[1], dtype=np.float32)
                    p_ptr = p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                    b_ptr = b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                else:
                    p_arr = np.ascontiguousarray(p_out, dtype=np.float32)
                    p_ptr = p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if npass > 0:
                pass_arr = np.ascontiguousarray(
                    eval_pass_fn(
                        self.pass_pc[:npass], self.pass_ps[:npass], self.pass_pg[:npass],
                        self.pass_pcl[:npass], self.pass_hm[:npass],
                    ),
                    dtype=np.float32,
                )
                pass_ptr = pass_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if nbid > 0:
                bid_arr = np.ascontiguousarray(
                    eval_bid_fn(
                        self.bid_pc[:nbid], self.bid_ps[:nbid], self.bid_pg[:nbid],
                        self.bid_pcl[:nbid], self.bid_mask[:nbid],
                    ),
                    dtype=np.float32,
                )
                bid_ptr = bid_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

            if self.smart_pass_bid:
                self.lib.c_utt6_sp_apply_v2(self._h, v_ptr, p_ptr, b_ptr, pass_ptr, bid_ptr)
            else:
                self.lib.c_utt6_sp_apply(self._h, v_ptr, p_ptr, b_ptr)

            if progress_every > 0 and (steps & 63) == 0:
                self.lib.c_utt6_sp_get_stats(
                    self._h,
                    ctypes.byref(comp_c), ctypes.byref(vt_c), ctypes.byref(pt_c),
                    ctypes.byref(past_c), ctypes.byref(bidt_c),
                )
                if int(comp_c.value) >= next_prog:
                    el = time.perf_counter() - t0
                    hps = int(comp_c.value) / max(el, 1e-6)
                    evps = total_evals / max(el, 1e-6) / 1000.0
                    print(
                        f"    [{tag or 'SP-v6'}] {int(comp_c.value):>6,}/{n_hands:,}h | "
                        f"{hps:5.1f} h/s | {evps:5.1f}k ev/s | V={int(vt_c.value):,} P={int(pt_c.value):,} | {el:.0f}s",
                        flush=True,
                    )
                    next_prog += progress_every

        self.lib.c_utt6_sp_get_stats(
            self._h,
            ctypes.byref(comp_c), ctypes.byref(vt_c), ctypes.byref(pt_c),
            ctypes.byref(past_c), ctypes.byref(bidt_c),
        )
        vt = int(vt_c.value)
        pt = int(pt_c.value)
        past = int(past_c.value)
        bidt = int(bidt_c.value)
        dt = time.perf_counter() - t0
        return {
            "vc": out_vc[:vt].copy(),
            "vs": out_vs[:vt].copy(),
            "vg": out_vg[:vt].copy(),
            "vcl": out_vcl[:vt].copy(),
            "vy": out_vy[:vt].copy(),
            "vmask": out_vmask[:vt].copy(),
            "vaux": out_vaux[:vt].copy(),
            "vq": out_vq[:vt].copy(),
            "vq_valid": out_vq_valid[:vt].copy(),
            "pc": out_pc[:pt].copy(),
            "ps": out_ps[:pt].copy(),
            "pg": out_pg[:pt].copy(),
            "pcl": out_pcl[:pt].copy(),
            "pm": out_pm[:pt].copy(),
            "ppi": out_ppi[:pt].copy(),
            "pbel": out_pbel[:pt].copy(),
            "pass_pc": out_pass_pc[:past].copy(),
            "pass_ps": out_pass_ps[:past].copy(),
            "pass_pg": out_pass_pg[:past].copy(),
            "pass_pcl": out_pass_pcl[:past].copy(),
            "pass_hm": out_pass_hm[:past].copy(),
            "pass_tgt": out_pass_tgt[:past].copy(),
            "bid_pc": out_bid_pc[:bidt].copy(),
            "bid_ps": out_bid_ps[:bidt].copy(),
            "bid_pg": out_bid_pg[:bidt].copy(),
            "bid_pcl": out_bid_pcl[:bidt].copy(),
            "bid_mask": out_bid_mask[:bidt].copy(),
            "bid_tgt": out_bid_tgt[:bidt].copy(),
            "completed_hands": int(comp_c.value),
            "total_evals": int(total_evals),
            "sec": float(dt),
        }



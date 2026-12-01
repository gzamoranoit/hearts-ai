"""Compiled C11 bitboard backend (auto-compiled with clang -O3 -mcpu=native).

Provides:
- ``VecHeartsEnv``: contiguous C array of ``EnvState`` structs with single-call
  batch ``reset``, ``step``, ``encode_and_mask``, and ``encode_all_seats``.
- ``c_ismcts_act`` / ``c_flatmc_act``: pure-C arena-allocated IS-MCTS & FlatMC.
- ``c_determinize_batch``: C-speed determinizer into contiguous ``VecHeartsEnv``.
"""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
from pathlib import Path

import numpy as np

from hearts_ai.cards import NUM_CARDS
from hearts_ai.engine import NUM_PLAYERS, Observation
from hearts_ai.features import (
    NUM_CRITIC_FEATURES,
    NUM_PASS_STATE_FEATURES,
    NUM_RICH_CRITIC_FEATURES,
    NUM_RICH_STATE_FEATURES,
    NUM_STATE_FEATURES,
    NUM_VPASS_FEATURES,
)

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "hearts_core.c"
_EXT = ".dylib" if platform.system() == "Darwin" else ".so"
_LIB_PATH = _DIR / f"libhearts_core{_EXT}"


class ObsInputC(ctypes.Structure):
    """Exact mirror of C ``ObsInput`` struct."""

    _fields_ = [
        ("my_hand", ctypes.c_uint64),
        ("played", ctypes.c_uint64),
        ("completed_by", ctypes.c_uint64 * 4),
        ("pinned_mask", ctypes.c_uint64),
        ("pending_pass", ctypes.c_uint64),
        ("hand_sizes", ctypes.c_uint8 * 4),
        ("trick_players", ctypes.c_uint8 * 4),
        ("trick_cards", ctypes.c_uint8 * 4),
        ("scores", ctypes.c_uint8 * 4),
        ("voids", ctypes.c_uint8 * 4),
        ("player", ctypes.c_uint8),
        ("trick_leader", ctypes.c_uint8),
        ("trick_index", ctypes.c_uint8),
        ("trick_len", ctypes.c_uint8),
        ("hearts_broken", ctypes.c_uint8),
        ("pinned_seat", ctypes.c_int8),
        ("phase", ctypes.c_uint8),
        ("pass_direction", ctypes.c_uint8),
        ("match_scores", ctypes.c_uint16 * 4),
        ("match_target", ctypes.c_uint16),
    ]


def obs_to_c(obs: Observation, *, include_history: bool = False) -> ObsInputC:
    """Convert a Python ``Observation`` into a C ``ObsInputC`` struct."""
    my_hand = 0
    for c in obs.hand:
        my_hand |= 1 << c
    played = 0
    for c in obs.played_cards:
        played |= 1 << c

    pinned_mask = 0
    pinned_seat = -1
    if obs.phase == "play" and obs.passed_to is not None and obs.passed_cards:
        pinned_seat = obs.passed_to
        for c in obs.passed_cards:
            pinned_mask |= 1 << c

    pending_pass = 0
    for c in obs.pending_pass:
        pending_pass |= 1 << c

    completed = (ctypes.c_uint64 * 4)(0, 0, 0, 0)
    if include_history:
        cb = [0, 0, 0, 0]
        for trick in obs.trick_history:
            for p, c in trick:
                cb[p] |= 1 << c
        for p in range(4):
            completed[p] = cb[p]

    hs = (ctypes.c_uint8 * 4)(*obs.hand_sizes)
    tp = (ctypes.c_uint8 * 4)(0, 0, 0, 0)
    tc = (ctypes.c_uint8 * 4)(0, 0, 0, 0)
    for i, (p, c) in enumerate(obs.current_trick):
        tp[i] = p
        tc[i] = c
    sc = (ctypes.c_uint8 * 4)(*obs.scores)
    vd = (ctypes.c_uint8 * 4)(0, 0, 0, 0)
    for p in range(4):
        bits = 0
        for s in range(4):
            if obs.voids[p][s]:
                bits |= 1 << s
        vd[p] = bits

    ms_raw = obs.match_scores if obs.match_scores is not None else (0, 0, 0, 0)
    ms = (ctypes.c_uint16 * 4)(*[max(0, int(v)) for v in ms_raw])
    m_target = 100 if obs.match_scores is not None else 0

    return ObsInputC(
        my_hand=my_hand,
        played=played,
        completed_by=completed,
        pinned_mask=pinned_mask,
        pending_pass=pending_pass,
        hand_sizes=hs,
        trick_players=tp,
        trick_cards=tc,
        scores=sc,
        voids=vd,
        player=obs.player,
        trick_leader=obs.trick_leader,
        trick_index=obs.trick_index,
        trick_len=len(obs.current_trick),
        hearts_broken=1 if obs.hearts_broken else 0,
        pinned_seat=pinned_seat,
        phase=1 if obs.phase == "pass" else 0,
        pass_direction=obs.pass_direction,
        match_scores=ms,
        match_target=m_target,
    )


def _compile_if_needed() -> Path:
    if not _LIB_PATH.exists() or _SRC.stat().st_mtime > _LIB_PATH.stat().st_mtime:
        # Compile to a PID-unique temp file and atomically rename (safe under multiprocessing!)
        tmp_path = _LIB_PATH.with_name(f".tmp_{os.getpid()}_{_LIB_PATH.name}")
        cmd = [
            "clang",
            "-O3",
            "-mcpu=native",
            "-shared",
            "-fPIC",
            str(_SRC),
            "-o",
            str(tmp_path),
            "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            # Fallback without -mcpu=native on non-Apple/cross compilers
            cmd_fb = ["cc", "-O3", "-shared", "-fPIC", str(_SRC), "-o", str(tmp_path), "-lm"]
            res2 = subprocess.run(cmd_fb, capture_output=True, text=True)
            if res2.returncode != 0:
                raise RuntimeError(
                    f"Failed to compile hearts_core.c:\n{res.stderr}\n{res2.stderr}"
                )
        tmp_path.replace(_LIB_PATH)
    return _LIB_PATH


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_compile_if_needed()))

    c_vp = ctypes.c_void_p
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_u64p = ctypes.POINTER(ctypes.c_uint64)

    lib.hearts_env_sizeof.argtypes = []
    lib.hearts_env_sizeof.restype = ctypes.c_int

    lib.vec_reset.argtypes = [c_vp, ctypes.c_int, ctypes.c_uint64]
    lib.vec_reset.restype = None

    lib.vec_reset_from_hands.argtypes = [c_vp, c_u64p, ctypes.c_int]
    lib.vec_reset_from_hands.restype = None

    lib.vec_reset_passing.argtypes = [c_vp, c_i32p, ctypes.c_int, ctypes.c_uint64]
    lib.vec_reset_passing.restype = None

    lib.vec_reset_from_hands_passing.argtypes = [c_vp, c_u64p, c_i32p, ctypes.c_int]
    lib.vec_reset_from_hands_passing.restype = None

    lib.vec_apply_pass_masks.argtypes = [c_vp, c_u64p, ctypes.c_int]
    lib.vec_apply_pass_masks.restype = None

    lib.vec_get_hands_and_pass_meta.argtypes = [c_vp, ctypes.c_int, c_u64p, c_u8p, c_u8p]
    lib.vec_get_hands_and_pass_meta.restype = None

    lib.c_generate_flatmc_seed_data.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_uint64,
        c_f32p,
        c_i32p,
        c_f32p,
        c_f32p,
        c_f32p,
        c_i32p,
        c_i32p,
    ]
    lib.c_generate_flatmc_seed_data.restype = None

    lib.c_nnue_total_floats.argtypes = []
    lib.c_nnue_total_floats.restype = ctypes.c_int

    lib.c_nnue_eval_batch.argtypes = [c_vp, ctypes.c_int, c_f32p, c_f32p]
    lib.c_nnue_eval_batch.restype = None

    lib.c_nnue_pass_plan.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_f32p,
        ctypes.c_int,
        c_i32p,
        ctypes.c_uint64,
    ]
    lib.c_nnue_pass_plan.restype = ctypes.c_int

    lib.c_ismcts_nnue_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_f32p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.c_ismcts_nnue_act.restype = ctypes.c_int

    lib.c_generate_nnue_data.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_f32p,
        ctypes.c_double,
        ctypes.c_uint64,
        c_f32p,
        c_f32p,
        c_i32p,
    ]
    lib.c_generate_nnue_data.restype = None

    lib.c_pv_v_floats.argtypes = []
    lib.c_pv_v_floats.restype = ctypes.c_int

    lib.c_pv_p_floats.argtypes = []
    lib.c_pv_p_floats.restype = ctypes.c_int

    lib.c_pv_eval_v_batch.argtypes = [c_vp, ctypes.c_int, c_f32p, c_f32p]
    lib.c_pv_eval_v_batch.restype = None

    lib.c_pv_eval_p_batch.argtypes = [c_vp, ctypes.c_int, c_f32p, c_f32p]
    lib.c_pv_eval_p_batch.restype = None

    lib.c_pv_pass_plan.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_f32p,
        ctypes.c_int,
        c_i32p,
        ctypes.c_uint64,
    ]
    lib.c_pv_pass_plan.restype = ctypes.c_int

    lib.c_puct_nnue_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_f32p,
        c_f32p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.c_puct_nnue_act.restype = ctypes.c_int

    lib.c_generate_pv_selfplay_data.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        c_f32p,
        c_f32p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_uint64,
        c_f32p,
        c_f32p,
        c_i32p,
        c_f32p,
        c_u8p,
        c_f32p,
        c_i32p,
    ]
    lib.c_generate_pv_selfplay_data.restype = None

    lib.c_l3_pro_pass_plan.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_u64p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_i32p,
        ctypes.c_uint64,
    ]
    lib.c_l3_pro_pass_plan.restype = ctypes.c_int

    lib.c_l3_pro_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_u64p,
        c_u8p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.c_l3_pro_act.restype = ctypes.c_int

    lib.c_l3_gm_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        ctypes.c_uint8,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.c_l3_gm_act.restype = ctypes.c_int

    lib.vec_step.argtypes = [c_vp, c_i32p, ctypes.c_int]
    lib.vec_step.restype = None

    lib.vec_step_indexed.argtypes = [c_vp, c_i32p, c_i32p, ctypes.c_int]
    lib.vec_step_indexed.restype = None

    lib.vec_encode_and_mask.argtypes = [
        c_vp,
        c_i32p,
        ctypes.c_int,
        ctypes.c_int,
        c_f32p,
        c_f32p,
        c_u8p,
        c_i32p,
        c_i32p,
        c_i32p,
    ]
    lib.vec_encode_and_mask.restype = None

    lib.vec_encode_all_seats.argtypes = [
        c_vp,
        c_i32p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_f32p,
    ]
    lib.vec_encode_all_seats.restype = None

    lib.vec_get_scores_and_meta.argtypes = [
        c_vp,
        ctypes.c_int,
        c_i32p,
        c_i32p,
        c_u8p,
        c_i8p,
    ]
    lib.vec_get_scores_and_meta.restype = None

    lib.c_determinize_batch.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_vp,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.c_determinize_batch.restype = ctypes.c_int

    lib.c_benchmark_playouts.argtypes = [ctypes.c_int, ctypes.c_uint64]
    lib.c_benchmark_playouts.restype = ctypes.c_uint64

    lib.c_flatmc_act.argtypes = [ctypes.POINTER(ObsInputC), ctypes.c_int, ctypes.c_uint64]
    lib.c_flatmc_act.restype = ctypes.c_int

    lib.c_ismcts_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_uint64,
    ]
    lib.c_ismcts_act.restype = ctypes.c_int

    lib.c_ismcts_mast_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint64,
    ]
    lib.c_ismcts_mast_act.restype = ctypes.c_int

    lib.c_ismcts_pass_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_uint64,
    ]
    lib.c_ismcts_pass_act.restype = ctypes.c_int

    lib.c_pimc_maxn_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.c_pimc_maxn_act.restype = ctypes.c_int

    lib.c_ismcts_v2_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.c_ismcts_v2_act.restype = ctypes.c_int

    lib.c_iimc_paired_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.c_iimc_paired_act.restype = ctypes.c_int

    lib.c_ismcts_pass_v2_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.c_ismcts_pass_v2_act.restype = ctypes.c_int

    # Level 6 v2a (PV2: 256x128 V+Tail, 497->256x128 P w/ played_by[4], 56->128x64 P_pass)
    lib.c_pv2_v_floats.argtypes = []
    lib.c_pv2_v_floats.restype = ctypes.c_int
    lib.c_pv2_p_floats.argtypes = []
    lib.c_pv2_p_floats.restype = ctypes.c_int
    lib.c_pv2_pass_floats.argtypes = []
    lib.c_pv2_pass_floats.restype = ctypes.c_int

    lib.c_pv2_eval_v_batch.argtypes = [c_vp, ctypes.c_int, c_f32p, c_f32p, c_f32p]
    lib.c_pv2_eval_v_batch.restype = None
    lib.c_pv2_eval_p_batch.argtypes = [c_vp, ctypes.c_int, c_f32p, c_f32p]
    lib.c_pv2_eval_p_batch.restype = None
    lib.c_pv2_eval_pass_batch.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        c_i32p,
        ctypes.c_int,
        c_f32p,
        c_f32p,
    ]
    lib.c_pv2_eval_pass_batch.restype = None
    lib.c_pv2_encode_v_batch.argtypes = [c_vp, ctypes.c_int, c_f32p]
    lib.c_pv2_encode_v_batch.restype = None
    lib.c_pv2_encode_p_batch.argtypes = [c_vp, ctypes.c_int, c_f32p]
    lib.c_pv2_encode_p_batch.restype = None

    lib.c_pv2_policy_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_f32p,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.c_pv2_policy_act.restype = ctypes.c_int

    lib.c_pv2_pass_plan.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_f32p,
        c_f32p,
        ctypes.c_int,
        ctypes.c_double,
        c_i32p,
        ctypes.c_uint64,
    ]
    lib.c_pv2_pass_plan.restype = ctypes.c_int

    lib.c_puct_pv2_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_f32p,
        c_f32p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.c_puct_pv2_act.restype = ctypes.c_int

    lib.c_generate_pv2_seed_data.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_uint64,
        c_f32p,
        c_f32p,
        c_i32p,
    ]
    lib.c_generate_pv2_seed_data.restype = None

    lib.c_generate_pv2_selfplay_data.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        c_f32p,
        c_f32p,
        c_f32p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        c_f32p,
        c_f32p,
        c_i32p,
        c_f32p,
        c_u8p,
        c_f32p,
        c_i32p,
        c_f32p,
        c_u8p,
        c_f32p,
        c_i32p,
    ]
    lib.c_generate_pv2_selfplay_data.restype = None

    # Level 6 v2b (Stage 2: Pure-C Learned Belief Net + Sinkhorn Weighted Determinization)
    lib.c_pv2_b_floats.argtypes = []
    lib.c_pv2_b_floats.restype = ctypes.c_int

    lib.c_pv2_eval_b_batch.argtypes = [c_vp, ctypes.c_int, c_f32p, c_f32p]
    lib.c_pv2_eval_b_batch.restype = None

    lib.c_pv2_eval_b_obs.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_f32p,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.c_uint64,
        c_f32p,
    ]
    lib.c_pv2_eval_b_obs.restype = None

    lib.c_puct_pv2_belief_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_f32p,
        c_f32p,
        c_f32p,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.c_puct_pv2_belief_act.restype = ctypes.c_int

    lib.c_generate_pv2_belief_data.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        c_f32p,
        c_f32p,
        c_f32p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_uint64,
        c_f32p,
        c_i8p,
        c_i32p,
    ]
    lib.c_generate_pv2_belief_data.restype = None

    lib.c_pv2_sample_weighted_counts.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_f32p,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_uint64,
        c_i32p,
    ]
    lib.c_pv2_sample_weighted_counts.restype = None

    lib.c_generate_pv2_katago_data.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        c_f32p,
        c_f32p,
        c_f32p,
        c_f32p,
        c_f32p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        c_f32p,
        c_f32p,
        c_i32p,
        c_f32p,
        c_u8p,
        c_f32p,
        c_i32p,
        c_f32p,
        c_u8p,
        c_f32p,
        c_i32p,
    ]
    lib.c_generate_pv2_katago_data.restype = None

    lib.c_generate_pv2_katago_aux_data.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        c_f32p,
        c_f32p,
        c_f32p,
        c_f32p,
        c_f32p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        c_f32p,
        c_f32p,
        c_f32p,
        c_i32p,
        c_f32p,
        c_u8p,
        c_f32p,
        ctypes.POINTER(ctypes.c_int8),
        c_i32p,
        c_f32p,
        c_u8p,
        c_f32p,
        c_i32p,
    ]
    lib.c_generate_pv2_katago_aux_data.restype = None

    lib.vec_encode_pv2_and_mask.argtypes = [
        c_vp,
        ctypes.c_int,
        c_f32p,
        c_u8p,
        c_i32p,
        c_u8p,
        c_u8p,
    ]
    lib.vec_encode_pv2_and_mask.restype = None

    lib.vec_get_play_history.argtypes = [c_vp, ctypes.c_int, c_u8p, c_u8p, c_u8p]
    lib.vec_get_play_history.restype = None

    lib.c_encode_pv2_p_obs.argtypes = [
        ctypes.POINTER(ObsInputC),
        ctypes.c_uint64,
        ctypes.c_uint64,
        c_f32p,
    ]
    lib.c_encode_pv2_p_obs.restype = None

    # ---- L6 v3 Quantized INT16/INT8 SCReLU ----
    lib.c_pv3_v_bytes.argtypes = []
    lib.c_pv3_v_bytes.restype = ctypes.c_int
    lib.c_pv3_p_bytes.argtypes = []
    lib.c_pv3_p_bytes.restype = ctypes.c_int

    lib.c_pv3_encode_v_batch.argtypes = [c_vp, ctypes.c_int, c_f32p]
    lib.c_pv3_encode_v_batch.restype = None
    lib.c_pv3_encode_p_batch.argtypes = [c_vp, ctypes.c_int, c_f32p]
    lib.c_pv3_encode_p_batch.restype = None

    lib.c_pv3_eval_v_batch.argtypes = [c_vp, ctypes.c_int, c_u8p, c_f32p, c_f32p]
    lib.c_pv3_eval_v_batch.restype = None
    lib.c_pv3_eval_p_batch.argtypes = [c_vp, ctypes.c_int, c_u8p, c_f32p]
    lib.c_pv3_eval_p_batch.restype = None

    lib.c_pv3_policy_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_u8p,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.c_pv3_policy_act.restype = ctypes.c_int

    lib.c_pv3_pass_plan.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_u8p,
        c_f32p,
        ctypes.c_int,
        ctypes.c_double,
        c_i32p,
        ctypes.c_uint64,
    ]
    lib.c_pv3_pass_plan.restype = ctypes.c_int

    lib.c_puct_pv3_act.argtypes = [
        ctypes.POINTER(ObsInputC),
        c_u8p,
        c_u8p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.c_puct_pv3_act.restype = ctypes.c_int

    lib.c_generate_pv3_data.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        c_u8p,
        c_u8p,
        c_f32p,
        c_u8p,
        c_u8p,
        c_f32p,
        c_f32p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        c_f32p,
        c_f32p,
        c_f32p,
        c_i32p,
        c_f32p,
        c_u8p,
        c_f32p,
        ctypes.POINTER(ctypes.c_int8),
        c_i32p,
        c_f32p,
        c_u8p,
        c_f32p,
        c_i32p,
    ]
    lib.c_generate_pv3_data.restype = None

    return lib


_LIB: ctypes.CDLL | None = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


class VecHeartsEnv:
    """Vectorized C-backed batch of ``n`` independent Hearts environments."""

    def __init__(self, n: int) -> None:
        self.lib = get_lib()
        self.n = n
        self._env_size = self.lib.hearts_env_sizeof()
        # Contiguous byte buffer holding N EnvState structs
        self._buf = np.zeros(n * self._env_size, dtype=np.uint8)
        self._ptr = self._buf.ctypes.data

    def reset(self, seed: int = 42) -> None:
        self.lib.vec_reset(self._ptr, self.n, ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF))

    def reset_passing(
        self, pass_dirs: np.ndarray | None = None, seed: int = 42
    ) -> None:
        pd_ptr = (
            None
            if pass_dirs is None
            else np.ascontiguousarray(pass_dirs, dtype=np.int32).ctypes.data_as(
                ctypes.POINTER(ctypes.c_int32)
            )
        )
        self.lib.vec_reset_passing(
            self._ptr, pd_ptr, self.n, ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF)
        )

    def reset_from_hands_passing(
        self, hands_list: list[list[list[int]]], pass_dirs: list[int] | np.ndarray
    ) -> None:
        assert len(hands_list) == self.n
        arr = np.zeros((self.n, NUM_PLAYERS), dtype=np.uint64)
        for i, deal in enumerate(hands_list):
            for p in range(NUM_PLAYERS):
                m = 0
                for c in deal[p]:
                    m |= 1 << c
                arr[i, p] = m
        pd = np.ascontiguousarray(pass_dirs, dtype=np.int32)
        self.lib.vec_reset_from_hands_passing(
            self._ptr,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            pd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.n,
        )

    def apply_pass_masks(self, pass_masks: np.ndarray) -> None:
        """Apply (n, 4) uint64 3-card pass bitmasks simultaneously in one C call."""
        pm = np.ascontiguousarray(pass_masks, dtype=np.uint64)
        assert pm.shape == (self.n, NUM_PLAYERS)
        self.lib.vec_apply_pass_masks(
            self._ptr, pm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), self.n
        )

    def get_hands_and_pass_meta(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hands = np.empty((self.n, NUM_PLAYERS), dtype=np.uint64)
        phase = np.empty(self.n, dtype=np.uint8)
        pass_dir = np.empty(self.n, dtype=np.uint8)
        self.lib.vec_get_hands_and_pass_meta(
            self._ptr,
            self.n,
            hands.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            phase.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pass_dir.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return hands, phase, pass_dir

    def reset_from_hands(self, hands_list: list[list[list[int]]]) -> None:
        assert len(hands_list) == self.n
        arr = np.zeros((self.n, NUM_PLAYERS), dtype=np.uint64)
        for i, deal in enumerate(hands_list):
            for p in range(NUM_PLAYERS):
                m = 0
                for c in deal[p]:
                    m |= 1 << c
                arr[i, p] = m
        self.lib.vec_reset_from_hands(
            self._ptr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), self.n
        )

    def determinize_from_obs(
        self, obs: Observation, seed: int, *, include_history: bool = False
    ) -> None:
        c_obs = obs_to_c(obs, include_history=include_history)
        ok = self.lib.c_determinize_batch(
            ctypes.byref(c_obs), self._ptr, self.n, ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF)
        )
        if not ok:
            raise RuntimeError("C determinizer failed to find valid deal.")

    def replicate_for_actions(self, base_worlds: VecHeartsEnv, legal: list[int]) -> None:
        """Copy each of K base worlds len(legal) times and apply each candidate action."""
        k = base_worlds.n
        m = len(legal)
        assert self.n == k * m
        src = base_worlds._buf.reshape(k, self._env_size)
        dst = self._buf.reshape(k, m, self._env_size)
        dst[:] = src[:, None, :]
        acts = np.tile(np.asarray(legal, dtype=np.int32), k)
        self.step(acts)

    def step(self, actions: np.ndarray) -> None:
        acts = np.ascontiguousarray(actions, dtype=np.int32)
        self.lib.vec_step(
            self._ptr, acts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), self.n
        )

    def step_indexed(self, indices: np.ndarray, actions: np.ndarray) -> None:
        idx = np.ascontiguousarray(indices, dtype=np.int32)
        acts = np.ascontiguousarray(actions, dtype=np.int32)
        self.lib.vec_step_indexed(
            self._ptr,
            idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            acts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(idx.size),
        )

    def encode_and_mask(
        self,
        *,
        feature_mode: int = 0,
        indices: np.ndarray | None = None,
        out_obs: np.ndarray | None = None,
        out_cobs: np.ndarray | None = None,
        out_mask: np.ndarray | None = None,
        out_legal_counts: np.ndarray | None = None,
        out_first_legal: np.ndarray | None = None,
        out_players: np.ndarray | None = None,
    ) -> None:
        k = self.n if indices is None else int(indices.size)
        idx_ptr = (
            None
            if indices is None
            else np.ascontiguousarray(indices, dtype=np.int32).ctypes.data_as(
                ctypes.POINTER(ctypes.c_int32)
            )
        )
        obs_ptr = (
            None
            if out_obs is None
            else out_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        cobs_ptr = (
            None
            if out_cobs is None
            else out_cobs.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        mask_ptr = (
            None
            if out_mask is None
            else out_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        )
        cnt_ptr = (
            None
            if out_legal_counts is None
            else out_legal_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )
        first_ptr = (
            None
            if out_first_legal is None
            else out_first_legal.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )
        ply_ptr = (
            None
            if out_players is None
            else out_players.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )
        self.lib.vec_encode_and_mask(
            self._ptr,
            idx_ptr,
            k,
            feature_mode,
            obs_ptr,
            cobs_ptr,
            mask_ptr,
            cnt_ptr,
            first_ptr,
            ply_ptr,
        )

    def get_scores_and_meta(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        scores = np.empty((self.n, NUM_PLAYERS), dtype=np.int32)
        players = np.empty(self.n, dtype=np.int32)
        done = np.empty(self.n, dtype=np.uint8)
        moons = np.empty(self.n, dtype=np.int8)
        self.lib.vec_get_scores_and_meta(
            self._ptr,
            self.n,
            scores.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            players.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            done.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            moons.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        )
        return scores, players, done, moons

    def encode_pv2_and_mask(
        self,
        out_obs: np.ndarray,
        out_mask: np.ndarray,
        out_players: np.ndarray,
        out_phase: np.ndarray,
        out_done: np.ndarray,
    ) -> None:
        self.lib.vec_encode_pv2_and_mask(
            self._ptr,
            self.n,
            out_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_players.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_phase.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_done.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )

    def get_play_history(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hp = np.empty((self.n, NUM_CARDS), dtype=np.uint8)
        hc = np.empty((self.n, NUM_CARDS), dtype=np.uint8)
        ply = np.empty(self.n, dtype=np.uint8)
        self.lib.vec_get_play_history(
            self._ptr,
            self.n,
            hp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            hc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ply.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return hp, hc, ply


def c_ismcts_act(obs: Observation, num_iterations: int, exploration: float, seed: int) -> int:
    c_obs = obs_to_c(obs, include_history=False)
    return int(
        get_lib().c_ismcts_act(
            ctypes.byref(c_obs),
            num_iterations,
            float(exploration),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


def c_ismcts_mast_act(
    obs: Observation,
    num_iterations: int,
    exploration: float,
    mast_tau: float,
    mast_eps: float,
    seed: int,
) -> int:
    c_obs = obs_to_c(obs, include_history=False)
    return int(
        get_lib().c_ismcts_mast_act(
            ctypes.byref(c_obs),
            num_iterations,
            float(exploration),
            float(mast_tau),
            float(mast_eps),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


def c_ismcts_pass_act(
    obs: Observation, num_iterations: int, exploration: float, seed: int
) -> int:
    c_obs = obs_to_c(obs, include_history=False)
    return int(
        get_lib().c_ismcts_pass_act(
            ctypes.byref(c_obs),
            num_iterations,
            float(exploration),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


def c_pimc_maxn_act(
    obs: Observation,
    num_worlds: int = 32,
    *,
    use_match_utility: bool = False,
    node_limit: int = 60000,
    seed: int = 42,
) -> int:
    c_obs = obs_to_c(obs, include_history=False)
    return int(
        get_lib().c_pimc_maxn_act(
            ctypes.byref(c_obs),
            int(num_worlds),
            1 if use_match_utility else 0,
            int(node_limit),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


def c_ismcts_v2_act(
    obs: Observation,
    num_iterations: int,
    exploration: float,
    *,
    use_match_utility: bool = False,
    use_graph: bool = False,
    nested_k: int = 0,
    nested_plies: int = 0,
    endgame_trick: int = 13,
    endgame_worlds: int = 32,
    seed: int = 42,
) -> int:
    c_obs = obs_to_c(obs, include_history=False)
    return int(
        get_lib().c_ismcts_v2_act(
            ctypes.byref(c_obs),
            int(num_iterations),
            float(exploration),
            1 if use_match_utility else 0,
            1 if use_graph else 0,
            int(nested_k),
            int(nested_plies),
            int(endgame_trick),
            int(endgame_worlds),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


def c_iimc_paired_act(
    obs: Observation,
    num_worlds: int,
    inner_k: int = 2,
    nested_plies: int = 8,
    *,
    use_match_utility: bool = False,
    endgame_trick: int = 13,
    endgame_worlds: int = 32,
    seed: int = 42,
) -> int:
    c_obs = obs_to_c(obs, include_history=False)
    return int(
        get_lib().c_iimc_paired_act(
            ctypes.byref(c_obs),
            int(num_worlds),
            int(inner_k),
            int(nested_plies),
            1 if use_match_utility else 0,
            int(endgame_trick),
            int(endgame_worlds),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


def c_ismcts_pass_v2_act(
    obs: Observation,
    num_iterations: int,
    exploration: float,
    *,
    use_match_utility: bool = False,
    nested_k: int = 0,
    nested_plies: int = 0,
    seed: int = 42,
) -> int:
    c_obs = obs_to_c(obs, include_history=False)
    return int(
        get_lib().c_ismcts_pass_v2_act(
            ctypes.byref(c_obs),
            int(num_iterations),
            float(exploration),
            1 if use_match_utility else 0,
            int(nested_k),
            int(nested_plies),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


def c_flatmc_act(obs: Observation, num_determinizations: int, seed: int) -> int:
    c_obs = obs_to_c(obs, include_history=False)
    return int(
        get_lib().c_flatmc_act(
            ctypes.byref(c_obs),
            num_determinizations,
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


def c_benchmark_playouts(n_hands: int, seed: int = 42) -> int:
    return int(
        get_lib().c_benchmark_playouts(n_hands, ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF))
    )


def c_generate_flatmc_seed_data(
    n_hands: int,
    inner_k: int = 3,
    explore_eps: float = 0.10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate (obs_289, actions, targets_4p, vpass_x_108, vpass_y_4p) via pure-C FlatMC(k)."""
    max_steps = n_hands * 64
    max_passes = n_hands * 4
    obs = np.empty((max_steps, NUM_PASS_STATE_FEATURES), dtype=np.float32)
    actions = np.empty(max_steps, dtype=np.int32)
    targets = np.empty((max_steps, 4), dtype=np.float32)
    vpass_x = np.empty((max_passes, NUM_VPASS_FEATURES), dtype=np.float32)
    vpass_y = np.empty((max_passes, 4), dtype=np.float32)
    n_steps = ctypes.c_int32(0)
    n_passes = ctypes.c_int32(0)

    get_lib().c_generate_flatmc_seed_data(
        int(n_hands),
        int(inner_k),
        float(explore_eps),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        actions.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        targets.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vpass_x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vpass_y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(n_steps),
        ctypes.byref(n_passes),
    )
    ns = int(n_steps.value)
    np_ = int(n_passes.value)
    return (
        obs[:ns].copy(),
        actions[:ns].copy(),
        targets[:ns].copy(),
        vpass_x[:np_].copy(),
        vpass_y[:np_].copy(),
    )


NNUE_IN = 376


def c_nnue_total_floats() -> int:
    return int(get_lib().c_nnue_total_floats())


def c_nnue_eval_batch(c_env: VecHeartsEnv, weights: np.ndarray) -> np.ndarray:
    w = np.ascontiguousarray(weights, dtype=np.float32)
    out = np.empty((c_env.n, 4), dtype=np.float32)
    get_lib().c_nnue_eval_batch(
        c_env._ptr,
        c_env.n,
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def c_nnue_pass_plan(
    obs: Observation, weights: np.ndarray, num_worlds: int = 24, seed: int = 42
) -> list[int]:
    c_obs = obs_to_c(obs, include_history=False)
    w = np.ascontiguousarray(weights, dtype=np.float32)
    out3 = np.empty(3, dtype=np.int32)
    ok = int(
        get_lib().c_nnue_pass_plan(
            ctypes.byref(c_obs),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(num_worlds),
            out3.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )
    if not ok:
        return list(obs.hand[:3])
    return [int(out3[0]), int(out3[1]), int(out3[2])]


def c_ismcts_nnue_act(
    obs: Observation,
    weights: np.ndarray,
    num_iterations: int,
    exploration: float = 0.7,
    rollout_blend: float = 0.0,
    endgame_trick: int = 13,
    endgame_worlds: int = 32,
    seed: int = 42,
) -> int:
    c_obs = obs_to_c(obs, include_history=False)
    w = np.ascontiguousarray(weights, dtype=np.float32)
    return int(
        get_lib().c_ismcts_nnue_act(
            ctypes.byref(c_obs),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(num_iterations),
            float(exploration),
            float(rollout_blend),
            int(endgame_trick),
            int(endgame_worlds),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


def c_generate_nnue_data(
    n_hands: int,
    mode: int,
    param: int,
    weights: np.ndarray | None = None,
    explore_eps: float = 0.10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (X: (M, 376), Y: (M, 4)) NNUE bootstrap training data in pure C."""
    max_rows = n_hands * 64
    out_x = np.empty((max_rows, NNUE_IN), dtype=np.float32)
    out_y = np.empty((max_rows, 4), dtype=np.float32)
    cnt = ctypes.c_int32(0)
    w_arr = None if weights is None else np.ascontiguousarray(weights, dtype=np.float32)
    w_ptr = None if w_arr is None else w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    get_lib().c_generate_nnue_data(
        int(n_hands),
        int(mode),
        int(param),
        w_ptr,
        float(explore_eps),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        out_x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(cnt),
    )
    m = int(cnt.value)
    return out_x[:m].copy(), out_y[:m].copy()


def c_pv_v_floats() -> int:
    return int(get_lib().c_pv_v_floats())


def c_pv_p_floats() -> int:
    return int(get_lib().c_pv_p_floats())


def c_pv_eval_v_batch(c_env: VecHeartsEnv, wv: np.ndarray) -> np.ndarray:
    w = np.ascontiguousarray(wv, dtype=np.float32)
    out = np.empty((c_env.n, 4), dtype=np.float32)
    get_lib().c_pv_eval_v_batch(
        c_env._ptr,
        c_env.n,
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def c_pv_eval_p_batch(c_env: VecHeartsEnv, wp: np.ndarray) -> np.ndarray:
    w = np.ascontiguousarray(wp, dtype=np.float32)
    out = np.empty((c_env.n, NUM_CARDS), dtype=np.float32)
    get_lib().c_pv_eval_p_batch(
        c_env._ptr,
        c_env.n,
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def c_pv_pass_plan(
    obs: Observation, wv: np.ndarray, num_worlds: int = 24, seed: int = 42
) -> list[int]:
    c_obs = obs_to_c(obs, include_history=False)
    w = np.ascontiguousarray(wv, dtype=np.float32)
    out3 = np.empty(3, dtype=np.int32)
    ok = int(
        get_lib().c_pv_pass_plan(
            ctypes.byref(c_obs),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(num_worlds),
            out3.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )
    if not ok:
        return list(obs.hand[:3])
    return [int(out3[0]), int(out3[1]), int(out3[2])]


def c_puct_nnue_act(
    obs: Observation,
    wv: np.ndarray,
    wp: np.ndarray | None,
    num_iterations: int,
    *,
    c_puct: float = 1.25,
    fpu_reduction: float = 0.08,
    rollout_blend: float = 0.30,
    endgame_trick: int = 9,
    endgame_worlds: int = 32,
    seed: int = 42,
) -> int:
    c_obs = obs_to_c(obs, include_history=False)
    wv_arr = np.ascontiguousarray(wv, dtype=np.float32)
    wp_arr = None if wp is None else np.ascontiguousarray(wp, dtype=np.float32)
    wp_ptr = None if wp_arr is None else wp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    my_passed = 0
    for c in obs.passed_cards:
        my_passed |= 1 << c
    my_received = 0
    for c in obs.received_cards:
        my_received |= 1 << c
    return int(
        get_lib().c_puct_nnue_act(
            ctypes.byref(c_obs),
            wv_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            wp_ptr,
            int(num_iterations),
            float(c_puct),
            float(fpu_reduction),
            float(rollout_blend),
            int(endgame_trick),
            int(endgame_worlds),
            ctypes.c_uint64(my_passed),
            ctypes.c_uint64(my_received),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


def c_generate_pv_selfplay_data(
    n_hands: int,
    num_iterations: int,
    wv: np.ndarray,
    wp: np.ndarray | None = None,
    *,
    c_puct: float = 1.25,
    rollout_blend: float = 0.30,
    dirichlet_eps: float = 0.25,
    endgame_trick: int = 9,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate Value (vx, vy) + MCTS-Policy (px, pmask, ppi) AlphaZero self-play data in C."""
    max_v = n_hands * 64
    max_p = n_hands * 52
    vx = np.empty((max_v, NNUE_IN), dtype=np.float32)
    vy = np.empty((max_v, 4), dtype=np.float32)
    px = np.empty((max_p, NUM_PASS_STATE_FEATURES), dtype=np.float32)
    pmask = np.empty((max_p, NUM_CARDS), dtype=np.uint8)
    ppi = np.empty((max_p, NUM_CARDS), dtype=np.float32)
    vcnt = ctypes.c_int32(0)
    pcnt = ctypes.c_int32(0)

    wv_arr = np.ascontiguousarray(wv, dtype=np.float32)
    wp_arr = None if wp is None else np.ascontiguousarray(wp, dtype=np.float32)
    wp_ptr = None if wp_arr is None else wp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    get_lib().c_generate_pv_selfplay_data(
        int(n_hands),
        int(num_iterations),
        wv_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wp_ptr,
        float(c_puct),
        float(rollout_blend),
        float(dirichlet_eps),
        int(endgame_trick),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        vx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(vcnt),
        px.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ppi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(pcnt),
    )
    nv = int(vcnt.value)
    np_ = int(pcnt.value)
    return vx[:nv].copy(), vy[:nv].copy(), px[:np_].copy(), pmask[:np_].copy(), ppi[:np_].copy()


def c_l3_pro_pass_plan(
    obs: Observation,
    cand_masks: list[int] | np.ndarray,
    *,
    num_worlds: int = 32,
    use_late_match: bool = False,
    seed: int = 42,
) -> list[int]:
    c_obs = obs_to_c(obs, include_history=False)
    cm = np.ascontiguousarray(cand_masks, dtype=np.uint64)
    out3 = np.empty(3, dtype=np.int32)
    ok = int(
        get_lib().c_l3_pro_pass_plan(
            ctypes.byref(c_obs),
            cm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            int(cm.size),
            int(num_worlds),
            1 if use_late_match else 0,
            out3.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )
    if not ok:
        return list(obs.hand[:3])
    return [int(out3[0]), int(out3[1]), int(out3[2])]


def c_l3_pro_act(
    obs: Observation,
    unlikely_cards: np.ndarray,
    likely_voids: np.ndarray,
    num_iterations: int,
    *,
    exploration: float = 0.7,
    use_smart_rollout: bool = True,
    epistemic_k: int = 1,
    endgame_trick: int = 13,
    endgame_worlds: int = 32,
    use_fast_maxn: bool = True,
    use_late_match_moon: bool = False,
    seed: int = 42,
) -> int:
    c_obs = obs_to_c(obs, include_history=False)
    uc = np.ascontiguousarray(unlikely_cards, dtype=np.uint64)
    lv = np.ascontiguousarray(likely_voids, dtype=np.uint8)
    return int(
        get_lib().c_l3_pro_act(
            ctypes.byref(c_obs),
            uc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            lv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(num_iterations),
            float(exploration),
            1 if use_smart_rollout else 0,
            int(epistemic_k),
            int(endgame_trick),
            int(endgame_worlds),
            1 if use_fast_maxn else 0,
            1 if use_late_match_moon else 0,
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


def c_l3_gm_act(
    obs: Observation,
    unlikely_q_seats_mask: int,
    num_iterations: int,
    *,
    exploration: float = 0.7,
    eval_blend: float = 0.0,
    use_heuristic_puct: bool = False,
    use_moon_rollout: bool = False,
    use_q_filter: bool = False,
    endgame_trick: int = 13,
    endgame_worlds: int = 32,
    seed: int = 42,
) -> int:
    c_obs = obs_to_c(obs, include_history=False)
    return int(
        get_lib().c_l3_gm_act(
            ctypes.byref(c_obs),
            ctypes.c_uint8(unlikely_q_seats_mask & 0xF),
            int(num_iterations),
            float(exploration),
            float(eval_blend),
            1 if use_heuristic_puct else 0,
            1 if use_moon_rollout else 0,
            1 if use_q_filter else 0,
            int(endgame_trick),
            int(endgame_worlds),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


PV2_P_IN = NUM_PASS_STATE_FEATURES + 4 * NUM_CARDS  # 497
PV2_PASS_IN = NUM_CARDS + 4  # 56
PV2_V_OUT = 8  # 4 expected scores + 4 tail/moon logits


def c_pv2_v_floats() -> int:
    return int(get_lib().c_pv2_v_floats())


def c_pv2_p_floats() -> int:
    return int(get_lib().c_pv2_p_floats())


def c_pv2_pass_floats() -> int:
    return int(get_lib().c_pv2_pass_floats())


def c_pv2_eval_v_batch(
    c_env: VecHeartsEnv, wv: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    w = np.ascontiguousarray(wv, dtype=np.float32)
    scores = np.empty((c_env.n, 4), dtype=np.float32)
    tails = np.empty((c_env.n, 4), dtype=np.float32)
    get_lib().c_pv2_eval_v_batch(
        c_env._ptr,
        c_env.n,
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        tails.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return scores, tails


def c_pv2_eval_p_batch(c_env: VecHeartsEnv, wp: np.ndarray) -> np.ndarray:
    w = np.ascontiguousarray(wp, dtype=np.float32)
    out = np.empty((c_env.n, NUM_CARDS), dtype=np.float32)
    get_lib().c_pv2_eval_p_batch(
        c_env._ptr,
        c_env.n,
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def c_pv2_eval_pass_batch(
    hand_masks: np.ndarray, pass_dirs: np.ndarray, wpass: np.ndarray
) -> np.ndarray:
    hm = np.ascontiguousarray(hand_masks, dtype=np.uint64)
    pd = np.ascontiguousarray(pass_dirs, dtype=np.int32)
    w = np.ascontiguousarray(wpass, dtype=np.float32)
    out = np.empty((hm.size, NUM_CARDS), dtype=np.float32)
    get_lib().c_pv2_eval_pass_batch(
        hm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        pd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(hm.size),
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def c_pv2_encode_v_batch(c_env: VecHeartsEnv) -> np.ndarray:
    out = np.empty((c_env.n, NNUE_IN), dtype=np.float32)
    get_lib().c_pv2_encode_v_batch(
        c_env._ptr, c_env.n, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    )
    return out


def c_pv2_encode_p_batch(c_env: VecHeartsEnv) -> np.ndarray:
    out = np.empty((c_env.n, PV2_P_IN), dtype=np.float32)
    get_lib().c_pv2_encode_p_batch(
        c_env._ptr, c_env.n, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    )
    return out


def c_pv2_policy_act(obs: Observation, wp: np.ndarray) -> int:
    c_obs = obs_to_c(obs, include_history=True)
    wp_arr = np.ascontiguousarray(wp, dtype=np.float32)
    my_passed = 0
    for c in obs.passed_cards:
        my_passed |= 1 << c
    my_received = 0
    for c in obs.received_cards:
        my_received |= 1 << c
    return int(
        get_lib().c_pv2_policy_act(
            ctypes.byref(c_obs),
            wp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint64(my_passed),
            ctypes.c_uint64(my_received),
        )
    )


def c_pv2_pass_plan(
    obs: Observation,
    wv: np.ndarray,
    wpass: np.ndarray | None = None,
    *,
    num_worlds: int = 24,
    opp_pass_temp: float = 0.35,
    seed: int = 42,
) -> list[int]:
    c_obs = obs_to_c(obs, include_history=False)
    wv_arr = np.ascontiguousarray(wv, dtype=np.float32)
    wpass_arr = None if wpass is None else np.ascontiguousarray(wpass, dtype=np.float32)
    wpass_ptr = (
        None if wpass_arr is None else wpass_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    )
    out3 = np.empty(3, dtype=np.int32)
    ok = int(
        get_lib().c_pv2_pass_plan(
            ctypes.byref(c_obs),
            wv_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            wpass_ptr,
            int(num_worlds),
            float(opp_pass_temp),
            out3.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )
    if not ok:
        return list(obs.hand[:3])
    return [int(out3[0]), int(out3[1]), int(out3[2])]


def c_puct_pv2_act(
    obs: Observation,
    wv: np.ndarray,
    wp: np.ndarray | None,
    num_iterations: int,
    *,
    c_puct: float = 1.25,
    fpu_reduction: float = 0.08,
    rollout_blend: float = 0.0,
    endgame_trick: int = 9,
    endgame_worlds: int = 32,
    seed: int = 42,
) -> int:
    c_obs = obs_to_c(obs, include_history=True)
    wv_arr = np.ascontiguousarray(wv, dtype=np.float32)
    wp_arr = None if wp is None else np.ascontiguousarray(wp, dtype=np.float32)
    wp_ptr = None if wp_arr is None else wp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    my_passed = 0
    for c in obs.passed_cards:
        my_passed |= 1 << c
    my_received = 0
    for c in obs.received_cards:
        my_received |= 1 << c
    return int(
        get_lib().c_puct_pv2_act(
            ctypes.byref(c_obs),
            wv_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            wp_ptr,
            int(num_iterations),
            float(c_puct),
            float(fpu_reduction),
            float(rollout_blend),
            int(endgame_trick),
            int(endgame_worlds),
            ctypes.c_uint64(my_passed),
            ctypes.c_uint64(my_received),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


def c_generate_pv2_seed_data(
    n_hands: int,
    *,
    k_rollouts: int = 3,
    explore_eps: float = 0.10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    max_v = n_hands * 64
    vx = np.empty((max_v, NNUE_IN), dtype=np.float32)
    vy = np.empty((max_v, PV2_V_OUT), dtype=np.float32)
    vcnt = ctypes.c_int32(0)
    get_lib().c_generate_pv2_seed_data(
        int(n_hands),
        int(k_rollouts),
        float(explore_eps),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        vx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(vcnt),
    )
    nv = int(vcnt.value)
    return vx[:nv].copy(), vy[:nv].copy()


def c_generate_pv2_selfplay_data(
    n_hands: int,
    num_iterations: int,
    wv: np.ndarray,
    wp: np.ndarray | None = None,
    wpass: np.ndarray | None = None,
    *,
    c_puct: float = 1.25,
    rollout_blend: float = 0.0,
    dirichlet_eps: float = 0.25,
    opp_pass_temp: float = 0.35,
    pass_worlds: int = 12,
    endgame_trick: int = 9,
    seed: int = 42,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    max_v = n_hands * 64
    max_p = n_hands * 52
    max_pass = n_hands * 4
    vx = np.empty((max_v, NNUE_IN), dtype=np.float32)
    vy = np.empty((max_v, PV2_V_OUT), dtype=np.float32)
    px = np.empty((max_p, PV2_P_IN), dtype=np.float32)
    pmask = np.empty((max_p, NUM_CARDS), dtype=np.uint8)
    ppi = np.empty((max_p, NUM_CARDS), dtype=np.float32)
    pass_x = np.empty((max_pass, PV2_PASS_IN), dtype=np.float32)
    pass_m = np.empty((max_pass, NUM_CARDS), dtype=np.uint8)
    pass_y = np.empty((max_pass, NUM_CARDS), dtype=np.float32)
    vcnt = ctypes.c_int32(0)
    pcnt = ctypes.c_int32(0)
    pass_cnt = ctypes.c_int32(0)

    wv_arr = np.ascontiguousarray(wv, dtype=np.float32)
    wp_arr = None if wp is None else np.ascontiguousarray(wp, dtype=np.float32)
    wp_ptr = None if wp_arr is None else wp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    wpass_arr = None if wpass is None else np.ascontiguousarray(wpass, dtype=np.float32)
    wpass_ptr = (
        None if wpass_arr is None else wpass_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    )

    get_lib().c_generate_pv2_selfplay_data(
        int(n_hands),
        int(num_iterations),
        wv_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wp_ptr,
        wpass_ptr,
        float(c_puct),
        float(rollout_blend),
        float(dirichlet_eps),
        float(opp_pass_temp),
        int(pass_worlds),
        int(endgame_trick),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        vx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(vcnt),
        px.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ppi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(pcnt),
        pass_x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pass_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        pass_y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(pass_cnt),
    )
    nv = int(vcnt.value)
    np_ = int(pcnt.value)
    npass = int(pass_cnt.value)
    return (
        vx[:nv].copy(),
        vy[:nv].copy(),
        px[:np_].copy(),
        pmask[:np_].copy(),
        ppi[:np_].copy(),
        pass_x[:npass].copy(),
        pass_m[:npass].copy(),
        pass_y[:npass].copy(),
    )


def c_pv2_b_floats() -> int:
    return int(get_lib().c_pv2_b_floats())


def c_pv2_eval_b_batch(c_env: VecHeartsEnv, wb: np.ndarray) -> np.ndarray:
    w = np.ascontiguousarray(wb, dtype=np.float32)
    out = np.empty((c_env.n, NUM_CARDS, 3), dtype=np.float32)
    get_lib().c_pv2_eval_b_batch(
        c_env._ptr,
        c_env.n,
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def c_pv2_eval_b_obs(obs: Observation, wb: np.ndarray, *, tau: float = 1.0) -> np.ndarray:
    """Return Sinkhorn-calibrated (52, 3) belief probs [Left, Across, Right] for obs."""
    c_obs = obs_to_c(obs, include_history=True)
    w = np.ascontiguousarray(wb, dtype=np.float32)
    my_passed = 0
    for c in obs.passed_cards:
        my_passed |= 1 << c
    my_received = 0
    for c in obs.received_cards:
        my_received |= 1 << c
    out = np.empty((NUM_CARDS, 3), dtype=np.float32)
    get_lib().c_pv2_eval_b_obs(
        ctypes.byref(c_obs),
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        float(tau),
        ctypes.c_uint64(my_passed),
        ctypes.c_uint64(my_received),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def c_puct_pv2_belief_act(
    obs: Observation,
    wv: np.ndarray,
    wp: np.ndarray | None,
    wb: np.ndarray | None,
    num_iterations: int,
    *,
    belief_tau: float = 1.5,
    c_puct: float = 1.25,
    fpu_reduction: float = 0.08,
    rollout_blend: float = 0.0,
    endgame_trick: int = 9,
    endgame_worlds: int = 32,
    seed: int = 42,
) -> int:
    c_obs = obs_to_c(obs, include_history=True)
    wv_arr = np.ascontiguousarray(wv, dtype=np.float32)
    wp_arr = None if wp is None else np.ascontiguousarray(wp, dtype=np.float32)
    wp_ptr = None if wp_arr is None else wp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    wb_arr = None if wb is None else np.ascontiguousarray(wb, dtype=np.float32)
    wb_ptr = None if wb_arr is None else wb_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    my_passed = 0
    for c in obs.passed_cards:
        my_passed |= 1 << c
    my_received = 0
    for c in obs.received_cards:
        my_received |= 1 << c
    return int(
        get_lib().c_puct_pv2_belief_act(
            ctypes.byref(c_obs),
            wv_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            wp_ptr,
            wb_ptr,
            float(belief_tau),
            int(num_iterations),
            float(c_puct),
            float(fpu_reduction),
            float(rollout_blend),
            int(endgame_trick),
            int(endgame_worlds),
            ctypes.c_uint64(my_passed),
            ctypes.c_uint64(my_received),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


def c_generate_pv2_belief_data(
    n_hands: int,
    num_iterations: int,
    wv: np.ndarray,
    wp: np.ndarray | None,
    wpass: np.ndarray | None = None,
    *,
    pass_worlds: int = 12,
    opp_pass_temp: float = 0.35,
    endgame_trick: int = 9,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    max_b = n_hands * 48
    bx = np.empty((max_b, PV2_P_IN), dtype=np.float32)
    by = np.empty((max_b, NUM_CARDS), dtype=np.int8)
    bcnt = ctypes.c_int32(0)

    wv_arr = np.ascontiguousarray(wv, dtype=np.float32)
    wp_arr = None if wp is None else np.ascontiguousarray(wp, dtype=np.float32)
    wp_ptr = None if wp_arr is None else wp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    wpass_arr = None if wpass is None else np.ascontiguousarray(wpass, dtype=np.float32)
    wpass_ptr = (
        None if wpass_arr is None else wpass_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    )

    get_lib().c_generate_pv2_belief_data(
        int(n_hands),
        int(num_iterations),
        wv_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wp_ptr,
        wpass_ptr,
        int(pass_worlds),
        float(opp_pass_temp),
        int(endgame_trick),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        bx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        by.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ctypes.byref(bcnt),
    )
    nb = int(bcnt.value)
    return bx[:nb].copy(), by[:nb].copy()


def c_pv2_sample_weighted_counts(
    obs: Observation,
    wb: np.ndarray,
    *,
    tau: float = 1.0,
    num_samples: int = 200,
    seed: int = 42,
) -> np.ndarray:
    c_obs = obs_to_c(obs, include_history=True)
    w = np.ascontiguousarray(wb, dtype=np.float32)
    my_passed = 0
    for c in obs.passed_cards:
        my_passed |= 1 << c
    my_received = 0
    for c in obs.received_cards:
        my_received |= 1 << c
    out = np.empty((NUM_CARDS, 4), dtype=np.int32)
    get_lib().c_pv2_sample_weighted_counts(
        ctypes.byref(c_obs),
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        float(tau),
        ctypes.c_uint64(my_passed),
        ctypes.c_uint64(my_received),
        int(num_samples),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return out


def c_generate_pv2_katago_data(
    n_hands: int,
    full_iters: int,
    fast_iters: int,
    wv: np.ndarray,
    wp: np.ndarray,
    wpass: np.ndarray | None = None,
    *,
    full_prob: float = 0.25,
    wv_opp: np.ndarray | None = None,
    wp_opp: np.ndarray | None = None,
    league_prob: float = 0.0,
    c_puct: float = 1.25,
    dirichlet_eps: float = 0.25,
    opp_pass_temp: float = 0.35,
    pass_worlds: int = 12,
    endgame_trick: int = 9,
    seed: int = 42,
):
    max_v = n_hands * 64
    max_p = n_hands * 52
    max_pass = n_hands * 4
    vx = np.empty((max_v, NNUE_IN), dtype=np.float32)
    vy = np.empty((max_v, PV2_V_OUT), dtype=np.float32)
    px = np.empty((max_p, PV2_P_IN), dtype=np.float32)
    pmask = np.empty((max_p, NUM_CARDS), dtype=np.uint8)
    ppi = np.empty((max_p, NUM_CARDS), dtype=np.float32)
    pass_x = np.empty((max_pass, PV2_PASS_IN), dtype=np.float32)
    pass_m = np.empty((max_pass, NUM_CARDS), dtype=np.uint8)
    pass_y = np.empty((max_pass, NUM_CARDS), dtype=np.float32)
    vcnt = ctypes.c_int32(0)
    pcnt = ctypes.c_int32(0)
    pass_cnt = ctypes.c_int32(0)

    wv_arr = np.ascontiguousarray(wv, dtype=np.float32)
    wp_arr = np.ascontiguousarray(wp, dtype=np.float32)
    wpass_arr = None if wpass is None else np.ascontiguousarray(wpass, dtype=np.float32)
    wpass_ptr = (
        None if wpass_arr is None else wpass_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    )
    wvo_arr = None if wv_opp is None else np.ascontiguousarray(wv_opp, dtype=np.float32)
    wvo_ptr = None if wvo_arr is None else wvo_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    wpo_arr = None if wp_opp is None else np.ascontiguousarray(wp_opp, dtype=np.float32)
    wpo_ptr = None if wpo_arr is None else wpo_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    get_lib().c_generate_pv2_katago_data(
        int(n_hands),
        int(full_iters),
        int(fast_iters),
        float(full_prob),
        wv_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wpass_ptr,
        wvo_ptr,
        wpo_ptr,
        float(league_prob),
        float(c_puct),
        float(dirichlet_eps),
        float(opp_pass_temp),
        int(pass_worlds),
        int(endgame_trick),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        vx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(vcnt),
        px.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ppi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(pcnt),
        pass_x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pass_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        pass_y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(pass_cnt),
    )
    nv = int(vcnt.value)
    np_ = int(pcnt.value)
    npass = int(pass_cnt.value)
    return (
        vx[:nv].copy(),
        vy[:nv].copy(),
        px[:np_].copy(),
        pmask[:np_].copy(),
        ppi[:np_].copy(),
        pass_x[:npass].copy(),
        pass_m[:npass].copy(),
        pass_y[:npass].copy(),
    )


def c_generate_pv2_katago_aux_data(
    n_hands: int,
    full_iters: int,
    fast_iters: int,
    wv: np.ndarray,
    wp: np.ndarray,
    wpass: np.ndarray | None = None,
    *,
    full_prob: float = 0.25,
    wv_opp: np.ndarray | None = None,
    wp_opp: np.ndarray | None = None,
    league_prob: float = 0.0,
    c_puct: float = 1.25,
    dirichlet_eps: float = 0.25,
    opp_pass_temp: float = 0.35,
    pass_worlds: int = 12,
    endgame_trick: int = 9,
    seed: int = 42,
):
    max_v = n_hands * 64
    max_p = n_hands * 52
    max_pass = n_hands * 4
    vx = np.empty((max_v, NNUE_IN), dtype=np.float32)
    vy = np.empty((max_v, PV2_V_OUT), dtype=np.float32)
    v_aux = np.empty((max_v, 8), dtype=np.float32)
    px = np.empty((max_p, PV2_P_IN), dtype=np.float32)
    pmask = np.empty((max_p, NUM_CARDS), dtype=np.uint8)
    ppi = np.empty((max_p, NUM_CARDS), dtype=np.float32)
    p_aux = np.empty((max_p, NUM_CARDS), dtype=np.int8)
    pass_x = np.empty((max_pass, PV2_PASS_IN), dtype=np.float32)
    pass_m = np.empty((max_pass, NUM_CARDS), dtype=np.uint8)
    pass_y = np.empty((max_pass, NUM_CARDS), dtype=np.float32)
    vcnt = ctypes.c_int32(0)
    pcnt = ctypes.c_int32(0)
    pass_cnt = ctypes.c_int32(0)

    wv_arr = np.ascontiguousarray(wv, dtype=np.float32)
    wp_arr = np.ascontiguousarray(wp, dtype=np.float32)
    wpass_arr = None if wpass is None else np.ascontiguousarray(wpass, dtype=np.float32)
    wpass_ptr = (
        None if wpass_arr is None else wpass_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    )
    wvo_arr = None if wv_opp is None else np.ascontiguousarray(wv_opp, dtype=np.float32)
    wvo_ptr = None if wvo_arr is None else wvo_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    wpo_arr = None if wp_opp is None else np.ascontiguousarray(wp_opp, dtype=np.float32)
    wpo_ptr = None if wpo_arr is None else wpo_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    get_lib().c_generate_pv2_katago_aux_data(
        int(n_hands),
        int(full_iters),
        int(fast_iters),
        float(full_prob),
        wv_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        wpass_ptr,
        wvo_ptr,
        wpo_ptr,
        float(league_prob),
        float(c_puct),
        float(dirichlet_eps),
        float(opp_pass_temp),
        int(pass_worlds),
        int(endgame_trick),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        vx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        v_aux.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(vcnt),
        px.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ppi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        p_aux.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ctypes.byref(pcnt),
        pass_x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pass_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        pass_y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(pass_cnt),
    )
    nv = int(vcnt.value)
    np_ = int(pcnt.value)
    npass = int(pass_cnt.value)
    return (
        vx[:nv].copy(),
        vy[:nv].copy(),
        v_aux[:nv].copy(),
        px[:np_].copy(),
        pmask[:np_].copy(),
        ppi[:np_].copy(),
        p_aux[:np_].copy(),
        pass_x[:npass].copy(),
        pass_m[:npass].copy(),
        pass_y[:npass].copy(),
    )


def c_encode_pv2_p_obs(obs: Observation) -> np.ndarray:
    c_obs = obs_to_c(obs, include_history=True)
    my_passed = 0
    for c in obs.passed_cards:
        my_passed |= 1 << c
    my_received = 0
    for c in obs.received_cards:
        my_received |= 1 << c
    out = np.empty(PV2_P_IN, dtype=np.float32)
    get_lib().c_encode_pv2_p_obs(
        ctypes.byref(c_obs),
        ctypes.c_uint64(my_passed),
        ctypes.c_uint64(my_received),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


# ---- L6 v3 Quantized INT16/INT8 SCReLU Wrappers ----

PV3_V_IN = 484
PV3_P_IN = 644
PV3_V_OUT = 8


def c_pv3_v_bytes() -> int:
    return int(get_lib().c_pv3_v_bytes())


def c_pv3_p_bytes() -> int:
    return int(get_lib().c_pv3_p_bytes())


def c_pv3_encode_v_batch(vec_env: VecHeartsEnv) -> np.ndarray:
    out = np.empty((vec_env.n, PV3_V_IN), dtype=np.float32)
    get_lib().c_pv3_encode_v_batch(
        vec_env._ptr, vec_env.n, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    )
    return out


def c_pv3_encode_p_batch(vec_env: VecHeartsEnv) -> np.ndarray:
    out = np.empty((vec_env.n, PV3_P_IN), dtype=np.float32)
    get_lib().c_pv3_encode_p_batch(
        vec_env._ptr, vec_env.n, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    )
    return out


def c_pv3_eval_v_batch(vec_env: VecHeartsEnv, wv3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wv3_arr = np.ascontiguousarray(wv3, dtype=np.uint8)
    scores = np.empty((vec_env.n, 4), dtype=np.float32)
    tails = np.empty((vec_env.n, 4), dtype=np.float32)
    get_lib().c_pv3_eval_v_batch(
        vec_env._ptr,
        vec_env.n,
        wv3_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        tails.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return scores, tails


def c_pv3_eval_p_batch(vec_env: VecHeartsEnv, wp3: np.ndarray) -> np.ndarray:
    wp3_arr = np.ascontiguousarray(wp3, dtype=np.uint8)
    probs = np.empty((vec_env.n, NUM_CARDS), dtype=np.float32)
    get_lib().c_pv3_eval_p_batch(
        vec_env._ptr,
        vec_env.n,
        wp3_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return probs


def c_pv3_policy_act(obs: Observation, wp3: np.ndarray) -> int:
    c_obs = obs_to_c(obs, include_history=True)
    wp3_arr = np.ascontiguousarray(wp3, dtype=np.uint8)
    my_passed = 0
    for c in obs.passed_cards:
        my_passed |= 1 << c
    my_received = 0
    for c in obs.received_cards:
        my_received |= 1 << c
    return int(
        get_lib().c_pv3_policy_act(
            ctypes.byref(c_obs),
            wp3_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_uint64(my_passed),
            ctypes.c_uint64(my_received),
        )
    )


def c_pv3_pass_plan(
    obs: Observation,
    wv3: np.ndarray,
    wpass: np.ndarray | None = None,
    *,
    num_worlds: int = 32,
    opp_pass_temp: float = 0.35,
    seed: int = 42,
) -> list[int]:
    c_obs = obs_to_c(obs, include_history=False)
    wv3_arr = np.ascontiguousarray(wv3, dtype=np.uint8)
    wpass_arr = None if wpass is None else np.ascontiguousarray(wpass, dtype=np.float32)
    wpass_ptr = None if wpass_arr is None else wpass_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    best3 = (ctypes.c_int32 * 3)()
    ok = int(
        get_lib().c_pv3_pass_plan(
            ctypes.byref(c_obs),
            wv3_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            wpass_ptr,
            int(num_worlds),
            float(opp_pass_temp),
            best3,
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )
    return [int(best3[0]), int(best3[1]), int(best3[2])] if ok else []


def c_puct_pv3_act(
    obs: Observation,
    wv3: np.ndarray,
    wp3: np.ndarray | None,
    num_iterations: int,
    *,
    c_puct: float = 1.25,
    fpu_reduction: float = 0.08,
    endgame_trick: int = 9,
    endgame_worlds: int = 32,
    seed: int = 42,
) -> int:
    c_obs = obs_to_c(obs, include_history=True)
    wv3_arr = np.ascontiguousarray(wv3, dtype=np.uint8)
    wp3_arr = None if wp3 is None else np.ascontiguousarray(wp3, dtype=np.uint8)
    wp3_ptr = None if wp3_arr is None else wp3_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    my_passed = 0
    for c in obs.passed_cards:
        my_passed |= 1 << c
    my_received = 0
    for c in obs.received_cards:
        my_received |= 1 << c
    return int(
        get_lib().c_puct_pv3_act(
            ctypes.byref(c_obs),
            wv3_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            wp3_ptr,
            int(num_iterations),
            float(c_puct),
            float(fpu_reduction),
            int(endgame_trick),
            int(endgame_worlds),
            ctypes.c_uint64(my_passed),
            ctypes.c_uint64(my_received),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        )
    )


def c_generate_pv3_data(
    n_hands: int,
    *,
    teacher_mode: bool = False,
    full_iters: int = 640,
    fast_iters: int = 80,
    full_prob: float = 0.25,
    wv3: np.ndarray | None = None,
    wp3: np.ndarray | None = None,
    wpass: np.ndarray | None = None,
    wv3_opp: np.ndarray | None = None,
    wp3_opp: np.ndarray | None = None,
    wv_v2: np.ndarray | None = None,
    wp_v2: np.ndarray | None = None,
    league_prob: float = 0.15,
    c_puct: float = 1.25,
    dirichlet_eps: float = 0.20,
    opp_pass_temp: float = 0.35,
    pass_worlds: int = 16,
    endgame_trick: int = 9,
    seed: int = 42,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    max_v = n_hands * 64
    max_p = n_hands * 48
    max_pass = n_hands * 4

    vx = np.empty((max_v, PV3_V_IN), dtype=np.float32)
    vy = np.empty((max_v, PV3_V_OUT), dtype=np.float32)
    v_aux = np.empty((max_v, 8), dtype=np.float32)
    vcnt = ctypes.c_int32(0)

    px = np.empty((max_p, PV3_P_IN), dtype=np.float32)
    pmask = np.empty((max_p, NUM_CARDS), dtype=np.uint8)
    ppi = np.empty((max_p, NUM_CARDS), dtype=np.float32)
    p_aux = np.empty((max_p, NUM_CARDS), dtype=np.int8)
    pcnt = ctypes.c_int32(0)

    pass_x = np.empty((max_pass, PV2_PASS_IN), dtype=np.float32)
    pass_mask = np.empty((max_pass, NUM_CARDS), dtype=np.uint8)
    pass_y = np.empty((max_pass, NUM_CARDS), dtype=np.float32)
    pass_cnt = ctypes.c_int32(0)

    def _u8(arr):
        if arr is None:
            return None, None
        a = np.ascontiguousarray(arr, dtype=np.uint8)
        return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    def _f32(arr):
        if arr is None:
            return None, None
        a = np.ascontiguousarray(arr, dtype=np.float32)
        return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    _a1, wv3_p = _u8(wv3)
    _a2, wp3_p = _u8(wp3)
    _a3, wpass_p = _f32(wpass)
    _a4, wv3o_p = _u8(wv3_opp)
    _a5, wp3o_p = _u8(wp3_opp)
    _a6, wvv2_p = _f32(wv_v2)
    _a7, wpv2_p = _f32(wp_v2)

    get_lib().c_generate_pv3_data(
        int(n_hands),
        1 if teacher_mode else 0,
        int(full_iters),
        int(fast_iters),
        float(full_prob),
        wv3_p,
        wp3_p,
        wpass_p,
        wv3o_p,
        wp3o_p,
        wvv2_p,
        wpv2_p,
        float(league_prob),
        float(c_puct),
        float(dirichlet_eps),
        float(opp_pass_temp),
        int(pass_worlds),
        int(endgame_trick),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        vx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        v_aux.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(vcnt),
        px.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ppi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        p_aux.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ctypes.byref(pcnt),
        pass_x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pass_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        pass_y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(pass_cnt),
    )

    nv = int(vcnt.value)
    np_ = int(pcnt.value)
    npass = int(pass_cnt.value)
    return (
        vx[:nv].copy(),
        vy[:nv].copy(),
        v_aux[:nv].copy(),
        px[:np_].copy(),
        pmask[:np_].copy(),
        ppi[:np_].copy(),
        p_aux[:np_].copy(),
        pass_x[:npass].copy(),
        pass_mask[:npass].copy(),
        pass_y[:npass].copy(),
    )


__all__ = [
    "ObsInputC",
    "VecHeartsEnv",
    "NNUE_IN",
    "PV2_P_IN",
    "PV2_PASS_IN",
    "PV2_V_OUT",
    "PV3_V_IN",
    "PV3_P_IN",
    "PV3_V_OUT",
    "c_benchmark_playouts",
    "c_encode_pv2_p_obs",
    "c_flatmc_act",
    "c_generate_flatmc_seed_data",
    "c_generate_nnue_data",
    "c_generate_pv_selfplay_data",
    "c_generate_pv2_belief_data",
    "c_generate_pv2_katago_aux_data",
    "c_generate_pv2_katago_data",
    "c_generate_pv2_seed_data",
    "c_generate_pv2_selfplay_data",
    "c_generate_pv3_data",
    "c_iimc_paired_act",
    "c_ismcts_act",
    "c_ismcts_mast_act",
    "c_ismcts_nnue_act",
    "c_ismcts_pass_act",
    "c_ismcts_pass_v2_act",
    "c_ismcts_v2_act",
    "c_l3_gm_act",
    "c_l3_pro_act",
    "c_l3_pro_pass_plan",
    "c_nnue_eval_batch",
    "c_nnue_pass_plan",
    "c_nnue_total_floats",
    "c_pimc_maxn_act",
    "c_puct_nnue_act",
    "c_puct_pv2_act",
    "c_puct_pv2_belief_act",
    "c_puct_pv3_act",
    "c_pv_eval_p_batch",
    "c_pv_eval_v_batch",
    "c_pv_p_floats",
    "c_pv_pass_plan",
    "c_pv_v_floats",
    "c_pv2_b_floats",
    "c_pv2_encode_p_batch",
    "c_pv2_encode_v_batch",
    "c_pv2_eval_b_batch",
    "c_pv2_eval_b_obs",
    "c_pv2_eval_p_batch",
    "c_pv2_eval_pass_batch",
    "c_pv2_eval_v_batch",
    "c_pv2_p_floats",
    "c_pv2_pass_floats",
    "c_pv2_pass_plan",
    "c_pv2_policy_act",
    "c_pv2_sample_weighted_counts",
    "c_pv2_v_floats",
    "c_pv3_encode_p_batch",
    "c_pv3_encode_v_batch",
    "c_pv3_eval_p_batch",
    "c_pv3_eval_v_batch",
    "c_pv3_p_bytes",
    "c_pv3_pass_plan",
    "c_pv3_policy_act",
    "c_pv3_v_bytes",
    "get_lib",
    "obs_to_c",
    "NUM_CARDS",
    "NUM_STATE_FEATURES",
    "NUM_CRITIC_FEATURES",
    "NUM_RICH_STATE_FEATURES",
    "NUM_RICH_CRITIC_FEATURES",
]

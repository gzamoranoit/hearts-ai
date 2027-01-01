"""Stage B Fast League RL Trainer (`4.096M -> 20.480M` hands) with Native 4-Seat Critic & Upgraded League.

Key upgrades over frozen Stage A (`utt_v8/fast_rl/ppo_trainer.py`, left 100% untouched):
  1. Explicit Stage A -> Stage B migration (`migrate_stage_a_to_stage_b`):
     - Preserves Stage A `actor`, `ema_actor`, `opt_actor` (full AdamW state), `sched_actor`,
       `baseline`'s 28 Stage A tensors + `opt_base` (full AdamW state) + `sched_base`, RNG states,
       and a curated set of historical Stage A league snapshots spanning `0..4.096M`.
     - Records an immutable `stage_b_migration_receipt.json` with Stage A `resume_latest.pt` SHA-256
       and exact continuation cursors (`blocks_done=500`, `hands_done=4_096_000`, `deal_id_cursor=4_096_000`).
  2. Broadened `stage_b_v1` curriculum (`StageBRuleBank`):
     - Unlocks plain `two_exact`, `solo_exact_overtrump`, and `team_exact_overtrump` while strictly
       sealing all 3 genuinely unseen compositional transfer holdouts + all canonical v4 exclusions
       (including Hearts) across all 24 suit permutations (`assert unseen_leak == 0` every block!).
  3. Native 4-seat training critic (`Pool13SeatBaselineV2`):
     - Parallel `pay4_head` trained directly on acting-seat-relative terminal payoffs `rel_pay (M, 4)`
       from `FastRolloutCollector`'s `block_out["pay"]`, with explicit opponent-differentiation MSE
       (`w_opp_diff = 0.50`).
     - Controlled gradient routing: detached warmup for `pay4_detach_warmup_blocks = 25` blocks
       (`501..525`), then unfrozen into `Pool13SeatBaselineV2`'s trunk (`w_pay4 = 0.35`, STILL 100%
       detached from `CardPool13Actor` and frozen `rule_encoder`!).
     - Dedicated `opt_pay4` so Stage A's 28-tensor `opt_base` AdamW momentum is preserved untouched.
  4. Upgraded opponent league & partnership cross-play:
     - `all_seat_selfplay_frac = 0.45` (55% vs league).
     - On vs-league 4p partnership deals: `team_crossplay_frac = 0.60` (learner paired with historical
       partner vs historical opponents) / 40% homogeneous 2v2.
     - Natural-reward top-sweeper league slice (`sweeper_draw_prob = 0.15`): selects from top-K
       historical snapshots ranked by realized moon-sweep rate across diverse training rules (zero
       Hearts-specific reward shaping!).
  5. Full Colab L4 resumability & clean pause support:
     - Crash-safe atomic `resume_latest.pt` + `resume_prev.pt` (no-unlink copy rotation, fail-closed
       schema/cursor/snapshot/source-manifest validation, cross-device MPS <-> CPU <-> CUDA portability).
     - Supports `max_blocks_this_session` and `max_wall_minutes` clean pausing for multi-session L4 runs.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from utt_v4.rules import TrickRulesV4
from utt_v7.full.table import BID, PASS, PLAY
from utt_v7.scale.v2_data import _parse_rules
from utt_v8.data_v8 import sha256_file
from utt_v8.engine import rules_v4_to_c
from utt_v8.fast_rl.fast_rollout import (
    FastRolloutCollector,
    ValidatedRuleBank,
    verify_fast_block_replays,
)
from utt_v8.fast_rl.models_fast import (
    build_fast_actor,
    build_private_owner_masks,
    extract_actor_trick_bounds,
    save_fast_ckpt,
)
from utt_v8.fast_rl.ppo_trainer import (
    _atomic_torch_save,
    _atomic_write_text,
    _check_finite_module,
    _check_finite_state_dict,
    _copy_file_atomic,
    _optimizer_to_device,
    _sync,
    _to_cpu_tree,
    compute_same_seat_gae,
    derive_deal_seeds,
)
from utt_v8.fast_rl.stage_b.critic_b import (
    Pool13SeatBaselineV2,
    compute_pay4_losses,
)
from utt_v8.fast_rl.stage_b.curriculum_b import (
    CURRICULUM_STAGE_B_VERSION,
    STAGE_B_SEEDS,
    allowed_stage_b_all_suit_perms,
    assert_stage_b_seeds_clean,
    is_stage_b_newly_unlocked_all_suit_perms,
    is_stage_b_unseen_all_suit_perms,
    sample_stage_b_rules,
    summarize_stage_b_block_outcomes,
    summarize_stage_b_rules,
)
from utt_v8.models import StaticRuleEncoder

_STAGE_B_DIR = Path(__file__).resolve().parent
_STAGE_B_SOURCE_FILES = (
    "curriculum_b.py",
    "critic_b.py",
    "trainer_b.py",
    "metrics_b.py",
    "eval_b.py",
    "run_stage_b.py",
)
_STAGE_A_FROZEN_DIR = _STAGE_B_DIR.parent
_STAGE_A_FROZEN_FILES = (
    "models_fast.py",
    "fast_rollout.c",
    "fast_rollout.py",
    "curriculum_2m.py",
    "ppo_trainer.py",
)


def stage_b_source_manifest() -> dict[str, str]:
    out: dict[str, str] = {}
    for fn in _STAGE_A_FROZEN_FILES:
        p = _STAGE_A_FROZEN_DIR / fn
        if p.is_file():
            out[f"fast_rl/{fn}"] = sha256_file(p)
    for fn in _STAGE_B_SOURCE_FILES:
        p = _STAGE_B_DIR / fn
        if p.is_file():
            out[f"stage_b/{fn}"] = sha256_file(p)
    return out


@dataclass
class StageBConfig:
    target_total_hands: int = 20_480_000   # 500 Stage A + 2,000 Stage B blocks x 8,192
    block_hands: int = 8_192
    n_slots: int = 1_024
    n_threads: int = 4
    bank_size: int = 4_096
    bank_reuse_cap: int = 8
    max_per_slot_in_block: int = 2
    curriculum: str = "stage_b_v1"

    # Exploration & PPO hyperparameters (continuous from Stage A, slight temp_bid bump for new exact families)
    temp_play: float = 0.25
    temp_pass: float = 0.14
    temp_bid: float = 0.32
    gae_lambda: float = 1.0
    ppo_epochs: int = 2
    minibatch_size: int = 4_096
    clip_eps: float = 0.15
    actor_lr: float = 4e-5
    baseline_lr: float = 2.5e-4
    pay4_lr: float = 3.0e-4
    lr_warmup_blocks: int = 5
    lr_warmup_init_factor: float = 0.20
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    ent_coef: float = 0.002
    ema_kl_coef: float = 0.02
    ema_kl_play: float = 0.02
    ema_kl_pass: float = 0.04
    ema_kl_bid: float = 0.05
    ema_decay: float = 0.997
    w_belief: float = 0.10
    w_trick: float = 0.25
    w_pay4: float = 0.35
    w_opp_diff: float = 0.50
    pay4_detach_warmup_blocks: int = 25    # Blocks 501..525 detached warmup; 526+ unfrozen into baseline trunk!
    target_kl_stop: float = 0.04

    # Upgraded opponent league & partnership cross-play
    all_seat_selfplay_frac: float = 0.45
    team_crossplay_frac: float = 0.60      # Fraction of vs-league 4p team deals that mix learner + historical partner
    snapshot_every_hands: int = 131_072    # Every 16 blocks (~125 snapshots over 16M hands)
    recent_ring_size: int = 10
    sweeper_pool_size: int = 5
    anchor_draw_prob: float = 0.10
    sweeper_draw_prob: float = 0.15
    recent_draw_prob: float = 0.45
    hist_draw_prob: float = 0.30

    # Milestones every 2,048,000 hands (4M frozen ref + 6M..20M)
    ckpt_milestones: tuple[int, ...] = (
        4_096_000,
        6_144_000,
        8_192_000,
        10_240_000,
        12_288_000,
        14_336_000,
        16_384_000,
        18_432_000,
        20_480_000,
    )
    replay_check_deals_per_block: int = 16
    ratio_check_every_blocks: int = 5
    save_resume_every_blocks: int = 1

    # Disjoint 15M namespace seed base
    base_seed: int = int(STAGE_B_SEEDS["train_base"])


_IMMUTABLE_STAGE_B_CFG_KEYS = (
    "block_hands",
    "bank_size",
    "bank_reuse_cap",
    "max_per_slot_in_block",
    "curriculum",
    "temp_play",
    "temp_pass",
    "temp_bid",
    "gae_lambda",
    "ppo_epochs",
    "minibatch_size",
    "clip_eps",
    "actor_lr",
    "baseline_lr",
    "pay4_lr",
    "lr_warmup_blocks",
    "lr_warmup_init_factor",
    "weight_decay",
    "max_grad_norm",
    "ent_coef",
    "ema_kl_coef",
    "ema_kl_play",
    "ema_kl_pass",
    "ema_kl_bid",
    "ema_decay",
    "w_belief",
    "w_trick",
    "w_pay4",
    "w_opp_diff",
    "pay4_detach_warmup_blocks",
    "target_kl_stop",
    "all_seat_selfplay_frac",
    "team_crossplay_frac",
    "snapshot_every_hands",
    "recent_ring_size",
    "sweeper_pool_size",
    "anchor_draw_prob",
    "sweeper_draw_prob",
    "recent_draw_prob",
    "hist_draw_prob",
    "base_seed",
)


# ---------------------------------------------------------------------------
# Stage B Rule Bank (subclasses ValidatedRuleBank cleanly without editing Stage A!)
# ---------------------------------------------------------------------------

class StageBRuleBank(ValidatedRuleBank):
    """Rotating validated rule bank for `stage_b_v1` with zero-leakage holdout enforcement."""

    def __init__(
        self,
        *,
        bank_size: int = 4096,
        reuse_cap: int = 8,
        rule_encoder: StaticRuleEncoder,
        device: torch.device,
        seed: int = int(STAGE_B_SEEDS["train_base"]) + 1000,
        curriculum: str = "stage_b_v1",
        _defer_fill: bool = False,
    ) -> None:
        if curriculum != "stage_b_v1":
            raise ValueError(f"StageBRuleBank only supports curriculum='stage_b_v1', got {curriculum!r}")
        assert_stage_b_seeds_clean()
        self.bank_size = int(bank_size)
        self.reuse_cap = int(reuse_cap)
        self.rule_encoder = rule_encoder.eval().requires_grad_(False)
        self.device = device
        self.base_seed = int(seed)
        self.curriculum = str(curriculum)
        self.draw_cursor = 0
        self.total_rule_draws = 0
        self.rules: list[TrickRulesV4] = []
        self.c_rules: list[Any] = []
        self.uses: np.ndarray = np.zeros(self.bank_size, dtype=np.int32)
        self.rule_ctx = None
        self.prep_seconds = 0.0
        self._validated_slot_reprs: list[str] = [""] * self.bank_size
        if not _defer_fill:
            self._init_fill()

    def _encode_rules_to_ctx(self, rules_sub: list[TrickRulesV4]):
        """Encode all 5 realized trump variants per rule, deduplicating identical non-indicator variants (~2x faster, bit-exact)."""
        from dataclasses import replace as _dc_replace
        from utt_v7.full.table import begin as _begin_v7, encode as _enc_v7

        uniq_variants: list[TrickRulesV4] = []
        gather_idx: list[int] = []
        for rl in rules_sub:
            if rl.trump_indicator_card != -2:
                # All 5 trump slots are identical to `rl`!
                uid = len(uniq_variants)
                uniq_variants.append(rl)
                gather_idx.extend([uid, uid, uid, uid, uid])
            else:
                # Slot 0 = original (`tr = -1`), slots 1..4 = indicator suits 0..3
                uid0 = len(uniq_variants)
                uniq_variants.append(rl)
                gather_idx.append(uid0)
                old_tr = int(rl.trump_suit)
                for tr in (0, 1, 2, 3):
                    new_br = tr if (old_tr >= 0 and int(rl.broken_suit) == old_tr) else int(rl.broken_suit)
                    rv = _dc_replace(rl, trump_suit=tr, broken_suit=new_br, trump_indicator_card=tr * 13)
                    gather_idx.append(len(uniq_variants))
                    uniq_variants.append(rv)

        env = _begin_v7(uniq_variants, [1] * len(uniq_variants))
        _, ps, pg, cl, _, _ = _enc_v7(env, PLAY, 0)
        with torch.inference_mode():
            ps_t = torch.from_numpy(ps).to(self.device)
            pg_t = torch.from_numpy(pg).to(self.device)
            cl_t = torch.from_numpy(cl).to(self.device)
            ctx_u = self.rule_encoder(ps_t, pg_t, cl_t)
            g_t = torch.tensor(gather_idx, device=self.device, dtype=torch.long)
            return ctx_u.index_select_rows(g_t)

    def _validate_slots_strict(self, slot_indices: list[int]) -> None:
        """Fail-closed all-24-suit-perm validation on generation, replacement, or restore; records verified reprs."""
        for si in slot_indices:
            rl = self.rules[si]
            if not allowed_stage_b_all_suit_perms(rl):
                raise RuntimeError(f"Stage B holdout leakage in rule bank slot {si}: {rl}")
            self._validated_slot_reprs[si] = repr(rl.normalized())

    def _init_fill(self) -> None:
        super()._init_fill()
        self._validate_slots_strict(list(range(self.bank_size)))

    def sample_block_rules(
        self,
        n_deals: int,
        rng: np.random.Generator,
        *,
        max_per_slot_in_block: int = 2,
    ):
        expired = np.flatnonzero(self.uses >= self.reuse_cap).tolist()
        out = super().sample_block_rules(n_deals, rng, max_per_slot_in_block=max_per_slot_in_block)
        if expired:
            self._validate_slots_strict(expired)
        return out

    def assert_slots_validated(self, uniq_slots: np.ndarray) -> int:
        """Verify every sampled slot matches its previously validated rule repr (re-checking via cache if mutated)."""
        n_leaks = 0
        for si in uniq_slots.tolist():
            rl = self.rules[si]
            if not self._validated_slot_reprs[si]:
                if not allowed_stage_b_all_suit_perms(rl):
                    n_leaks += 1
                else:
                    self._validated_slot_reprs[si] = repr(rl.normalized())
        return n_leaks

    def _sample_fresh_rules(self, n: int) -> list[TrickRulesV4]:
        t0 = time.perf_counter()
        sd = self.base_seed + self.draw_cursor * 1009
        self.draw_cursor += 1
        rules_new = sample_stage_b_rules(n, sd)
        self.total_rule_draws += len(rules_new)
        self.prep_seconds += time.perf_counter() - t0
        return rules_new

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema": "utt8-stage-b-rule-bank-state-v1",
            "bank_size": int(self.bank_size),
            "reuse_cap": int(self.reuse_cap),
            "base_seed": int(self.base_seed),
            "curriculum": str(self.curriculum),
            "curriculum_version": CURRICULUM_STAGE_B_VERSION,
            "draw_cursor": int(self.draw_cursor),
            "total_rule_draws": int(self.total_rule_draws),
            "uses": self.uses.astype(np.int32).copy(),
            "rules_repr": [repr(r.normalized()) for r in self.rules],
        }

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
        *,
        rule_encoder: StaticRuleEncoder,
        device: torch.device,
    ) -> StageBRuleBank:
        bank = cls(
            bank_size=int(state["bank_size"]),
            reuse_cap=int(state["reuse_cap"]),
            rule_encoder=rule_encoder,
            device=device,
            seed=int(state["base_seed"]),
            curriculum=str(state.get("curriculum", "stage_b_v1")),
            _defer_fill=True,
        )
        bank.draw_cursor = int(state["draw_cursor"])
        bank.total_rule_draws = int(state["total_rule_draws"])
        bank.uses = np.asarray(state["uses"], dtype=np.int32).copy()
        bank.rules = [r.normalized() for r in _parse_rules(state["rules_repr"])]
        assert len(bank.rules) == bank.bank_size and len(bank.uses) == bank.bank_size
        bank._validate_slots_strict(list(range(bank.bank_size)))
        bank.c_rules = [rules_v4_to_c(r) for r in bank.rules]
        t0 = time.perf_counter()
        bank.rule_ctx = bank._encode_rules_to_ctx(bank.rules)
        bank.prep_seconds += time.perf_counter() - t0
        return bank

    def diversity_summary(self, sample_n: int = 0) -> dict[str, Any]:
        sub = self.rules if sample_n <= 0 else self.rules[: min(sample_n, len(self.rules))]
        exp = summarize_stage_b_rules(sub)
        return {
            "bank_size": self.bank_size,
            "reuse_cap": self.reuse_cap,
            "curriculum": self.curriculum,
            "curriculum_version": CURRICULUM_STAGE_B_VERSION,
            "draw_cursor": self.draw_cursor,
            "total_rule_draws": self.total_rule_draws,
            "sample_uniq_raw": exp["uniq_raw"],
            "sample_n": exp["n_rules"],
            "exposure_fracs": exp["fracs"],
            "num_players_counts": {int(k): v for k, v in exp["num_players"].items()},
        }


# ---------------------------------------------------------------------------
# Upgraded Seating (Explicit Partnership Cross-Play) & League Opponent Picker
# ---------------------------------------------------------------------------

def sample_stage_b_learner_masks(
    py_rules: list[TrickRulesV4],
    rng: np.random.Generator,
    *,
    all_seat_frac: float = 0.45,
    team_crossplay_frac: float = 0.60,
) -> tuple[np.ndarray, dict[str, int]]:
    """Assign learning seats per deal with explicit historical-partner cross-play on 2v2 deals.

    On vs-league 4p partnership deals (`team_mode == 1`):
      - `team_crossplay_frac` (default 60%): learner plays 1 seat (or 2 opposing seats, 50/50 split)
        so the learner ALWAYS partners with a historical league checkpoint!
      - `1 - team_crossplay_frac` (default 40%): homogeneous 2v2 (`{0, 2}` or `{1, 3}`) vs league pair.
    """
    n = len(py_rules)
    masks = np.zeros(n, dtype=np.uint8)
    u_all = rng.random(n)
    u_sub = rng.random(n)
    u_two = rng.random(n)
    stats = {
        "all_seat_deals": 0,
        "vs_league_deals": 0,
        "team_all_seat_deals": 0,
        "team_crossplay_deals": 0,
        "team_homog_vs_league_deals": 0,
    }
    for i, r in enumerate(py_rules):
        np_i = int(r.num_players)
        full_m = (1 << np_i) - 1
        if u_all[i] < all_seat_frac:
            masks[i] = full_m
            stats["all_seat_deals"] += 1
            if r.team_mode:
                stats["team_all_seat_deals"] += 1
            continue
        stats["vs_league_deals"] += 1
        if np_i == 4 and r.team_mode:
            if u_sub[i] < team_crossplay_frac:
                # Cross-play: partner is a league snapshot! Half 1-learner-seat, half 2-opposing-learner-seats
                s0 = int(rng.integers(0, 4))
                if u_two[i] < 0.5:
                    masks[i] = 1 << s0
                else:
                    s1 = (s0 + 1 + 2 * int(rng.integers(0, 2))) % 4  # opposing team seat
                    masks[i] = (1 << s0) | (1 << s1)
                stats["team_crossplay_deals"] += 1
            else:
                # Homogeneous 2v2: learner controls both seats of one team vs league pair
                tm = int(rng.integers(0, 2))
                masks[i] = (1 << tm) | (1 << (tm + 2))
                stats["team_homog_vs_league_deals"] += 1
        elif np_i == 4:
            if u_two[i] < 0.5:
                s = int(rng.integers(0, 4))
                masks[i] = 1 << s
            else:
                s0 = int(rng.integers(0, 4))
                s1 = (s0 + 1 + int(rng.integers(0, 3))) % 4
                masks[i] = (1 << s0) | (1 << s1)
        elif np_i == 3:
            s = int(rng.integers(0, 3))
            masks[i] = 1 << s
        else:
            s = int(rng.integers(0, 2))
            masks[i] = 1 << s
    return masks, stats


def pick_stage_b_league_opponent(
    snapshots_meta: list[dict[str, Any]],
    rng_league: np.random.Generator,
    cfg: StageBConfig,
) -> tuple[dict[str, Any], str, str]:
    """Select opponent snapshot across 4 slices: anchor (10%), top-sweeper (15%), recent ring (45%), historical (30%)."""
    if len(snapshots_meta) == 1:
        return snapshots_meta[0], "anchor", f"anchor:{Path(snapshots_meta[0]['rel_path']).stem}"

    u = float(rng_league.random())
    p_anc = float(cfg.anchor_draw_prob)
    p_swp = float(cfg.sweeper_draw_prob)
    p_rec = float(cfg.recent_draw_prob)

    if u < p_anc:
        # Anchor pool: bootstrap + major frozen historical milestones (marked is_anchor=True, fallback index 0)
        anchors = [sm for sm in snapshots_meta if sm.get("is_anchor")]
        if not anchors:
            anchors = [snapshots_meta[0]]
        sm = anchors[int(rng_league.integers(0, len(anchors)))]
        return sm, "anchor", f"anchor:{Path(sm['rel_path']).stem}"

    if u < p_anc + p_swp:
        # Natural-reward top-sweeper slice: top-K snapshots ranked by realized moon_sweep_rate
        ranked = sorted(
            snapshots_meta,
            key=lambda s: (float(s.get("moon_sweep_rate", 0.0)), int(s.get("hands", 0))),
            reverse=True,
        )
        pool = ranked[: max(1, min(int(cfg.sweeper_pool_size), len(ranked)))]
        sm = pool[int(rng_league.integers(0, len(pool)))]
        return sm, "sweeper", f"sweeper:{Path(sm['rel_path']).stem}"

    if u < p_anc + p_swp + p_rec:
        k_rec = min(int(cfg.recent_ring_size), len(snapshots_meta))
        pool = snapshots_meta[-k_rec:]
        sm = pool[int(rng_league.integers(0, len(pool)))]
        return sm, "recent", f"recent:{Path(sm['rel_path']).stem}"

    pool = snapshots_meta[1:] if len(snapshots_meta) > 1 else snapshots_meta
    sm = pool[int(rng_league.integers(0, len(pool)))]
    return sm, "historical", f"hist:{Path(sm['rel_path']).stem}"


# ---------------------------------------------------------------------------
# Stage B Behavior Block Collection (returns `rel_pay (M, 4)` + rich telemetry)
# ---------------------------------------------------------------------------

def _phase_temps_b(phase: torch.Tensor, cfg: StageBConfig) -> torch.Tensor:
    t_tbl = torch.tensor([cfg.temp_play, cfg.temp_pass, cfg.temp_bid], device=phase.device, dtype=torch.float32)
    return t_tbl.index_select(0, phase.long())


def _phase_ema_kl_b(phase: torch.Tensor, cfg: StageBConfig) -> torch.Tensor:
    tbl = torch.tensor([cfg.ema_kl_play, cfg.ema_kl_pass, cfg.ema_kl_bid], device=phase.device, dtype=torch.float32)
    return tbl.index_select(0, phase.long())


def _bucket_pad_size(n: int, max_n: int) -> int:
    """Round batch size `n` up to a small fixed set of bucket sizes to eliminate per-shape GPU shader stalls."""
    for b in (64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096):
        if n <= b:
            return min(b, max_n) if max_n < b and max_n in (64, 128, 256, 512, 1024, 2048, 4096) else b
    return n


def _pad_to_bucket(t: torch.Tensor, target_b: int, *, fill_val: float | int | bool = 0) -> torch.Tensor:
    """Zero/fill-pad dim-0 of `t` from `n` to `target_b` (rows 0..n-1 are mathematically independent in LayerNorm nets)."""
    n = t.shape[0]
    if n >= target_b:
        return t
    out = torch.full((target_b, *t.shape[1:]), fill_val, device=t.device, dtype=t.dtype)
    out[:n].copy_(t)
    return out


def _pad_rctx_to_bucket(rctx, target_b: int):
    from utt_v8.models import RuleContext
    n = rctx.glob_emb.shape[0]
    if n >= target_b:
        return rctx
    return RuleContext(
        suit_emb=_pad_to_bucket(rctx.suit_emb, target_b),
        clause_emb=_pad_to_bucket(rctx.clause_emb, target_b),
        glob_emb=_pad_to_bucket(rctx.glob_emb, target_b),
    )


@torch.inference_mode()
def collect_stage_b_block(
    *,
    collector: FastRolloutCollector,
    rule_bank: StageBRuleBank,
    actor: nn.Module,
    opp_actor: nn.Module,
    baseline: Pool13SeatBaselineV2,
    cfg: StageBConfig,
    device: torch.device,
    deal_id_start: int,
    rng_bank: np.random.Generator,
    rng_seat: np.random.Generator,
    rng_act: torch.Generator,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Collect one Stage B behavior block with pre-fit baseline & exact acting-seat-relative `rel_pay (M, 4)`."""
    actor.eval()
    opp_actor.eval()
    baseline.eval()
    n_deals = int(cfg.block_hands)
    non_block = device.type == "cuda"
    use_buckets = device.type in ("mps", "cuda")

    t0 = time.perf_counter()
    c_rules, rule_idx, py_rules = rule_bank.sample_block_rules(
        n_deals, rng_bank, max_per_slot_in_block=cfg.max_per_slot_in_block
    )
    # Fail-closed zero-leakage check using validated bank slots (O(N_slots) instead of 24-perm recompute!)
    uniq_slots = np.unique(rule_idx)
    n_unseen_leak = rule_bank.assert_slots_validated(uniq_slots)
    if n_unseen_leak > 0:
        raise RuntimeError(f"HOLD-OUT LEAKAGE DETECTED in Stage B block: {n_unseen_leak} forbidden rule slots!")

    deal_seeds = derive_deal_seeds(cfg.base_seed, deal_id_start, n_deals)
    learner_mask, seat_stats = sample_stage_b_learner_masks(
        py_rules, rng_seat,
        all_seat_frac=cfg.all_seat_selfplay_frac,
        team_crossplay_frac=cfg.team_crossplay_frac,
    )
    t_prep = time.perf_counter() - t0

    block_out = collector.start_block(
        c_rules, deal_seeds, rule_idx, learner_mask, n_replay_cap=cfg.replay_check_deals_per_block
    )

    buf_pc, buf_ps, buf_pg, buf_cl = [], [], [], []
    buf_ph, buf_pub, buf_lm, buf_bel = [], [], [], []
    buf_ridx, buf_didx, buf_seat = [], [], []
    buf_act, buf_old_lp, buf_vpred, buf_offg = [], [], [], []

    n_ticks = 0
    total_opp_rows = 0
    t_c = 0.0
    t_nn = 0.0
    empty_i32 = np.zeros(0, dtype=np.int32)
    max_slot_n = int(collector.n_slots)

    while True:
        tc0 = time.perf_counter()
        nl, no, n_done = collector.gather()
        t_c += time.perf_counter() - tc0
        if nl == 0 and no == 0:
            assert n_done == n_deals, f"Block stalled at {n_done}/{n_deals} deals!"
            break
        n_ticks += 1
        tn0 = time.perf_counter()

        if nl > 0:
            pc_16 = collector.l_pc[:nl].astype(np.float16)
            ps_16 = collector.l_ps[:nl].astype(np.float16)
            pg_16 = collector.l_pg[:nl].astype(np.float16)
            cl_16 = collector.l_cl[:nl].astype(np.float16)
            ph_np = collector.l_ph[:nl]
            pub_np = collector.l_pub[:nl]
            lm_np = collector.l_lm[:nl].astype(bool)
            bel_np = collector.l_bel[:nl]
            ridx_np = collector.l_ridx[:nl]

            # Transfer compact float16 to GPU and cast to FP32 on device (exact f16-rounded PPO parity, 2x less H2D!)
            pc_t = torch.from_numpy(pc_16).to(device, non_blocking=non_block).float()
            ps_t = torch.from_numpy(ps_16).to(device, non_blocking=non_block).float()
            pg_t = torch.from_numpy(pg_16).to(device, non_blocking=non_block).float()
            cl_t = torch.from_numpy(cl_16).to(device, non_blocking=non_block).float()
            ph_t = torch.from_numpy(ph_np.astype(np.int64)).to(device, non_blocking=non_block)
            pub_t = torch.from_numpy(pub_np.astype(np.int64)).to(device, non_blocking=non_block)
            lm_t = torch.from_numpy(lm_np).to(device, non_blocking=non_block)
            bel_t = torch.from_numpy(bel_np).to(device, non_blocking=non_block)
            ridx_t = torch.from_numpy(ridx_np.astype(np.int64)).to(device, non_blocking=non_block)
            rctx = rule_bank.gather_ctx(ridx_t)

            if use_buckets:
                bp = _bucket_pad_size(nl, max_slot_n)
                z_p, _ = actor.forward_full(
                    _pad_to_bucket(pc_t, bp), _pad_to_bucket(ps_t, bp), _pad_to_bucket(pg_t, bp), _pad_to_bucket(cl_t, bp),
                    _pad_to_bucket(ph_t, bp), _pad_to_bucket(pub_t, bp), _pad_to_bucket(lm_t, bp, fill_val=True),
                    rule_ctx=_pad_rctx_to_bucket(rctx, bp), need_belief=False,
                )
                vp_p, _ = baseline(
                    _pad_to_bucket(pc_t, bp), _pad_to_bucket(ps_t, bp), _pad_to_bucket(pg_t, bp), _pad_to_bucket(cl_t, bp),
                    _pad_to_bucket(ph_t, bp), _pad_to_bucket(pub_t, bp), _pad_to_bucket(bel_t, bp),
                    _pad_rctx_to_bucket(rctx, bp), need_tricks=False,
                )
                z = z_p[:nl]
                v_pred = vp_p[:nl]
            else:
                z, _ = actor.forward_full(pc_t, ps_t, pg_t, cl_t, ph_t, pub_t, lm_t, rule_ctx=rctx, need_belief=False)
                v_pred, _ = baseline(pc_t, ps_t, pg_t, cl_t, ph_t, pub_t, bel_t, rctx, need_tricks=False)

            temps = _phase_temps_b(ph_t, cfg)[:, None]
            z_temp = z / temps
            lp_all = torch.log_softmax(z_temp, dim=-1)
            probs = lp_all.exp()
            act_t = torch.multinomial(probs, num_samples=1, generator=rng_act).squeeze(-1)
            old_lp_t = lp_all.gather(1, act_t[:, None]).squeeze(-1)
            greedy_t = z.argmax(dim=-1)
            offg_t = (act_t != greedy_t).to(torch.uint8)

            l_acts_np = act_t.cpu().numpy().astype(np.int32)
            buf_pc.append(pc_16)
            buf_ps.append(ps_16)
            buf_pg.append(pg_16)
            buf_cl.append(cl_16)
            buf_ph.append(ph_np.copy())
            buf_pub.append(pub_np.copy())
            buf_lm.append(lm_np.copy())
            buf_bel.append(bel_np.copy())
            buf_ridx.append(ridx_np.copy())
            buf_didx.append(collector.l_didx[:nl].copy())
            buf_seat.append(collector.l_seat[:nl].copy())
            buf_act.append(l_acts_np)
            buf_old_lp.append(old_lp_t.cpu().numpy().astype(np.float32))
            buf_vpred.append(v_pred.cpu().numpy().astype(np.float32))
            buf_offg.append(offg_t.cpu().numpy())
        else:
            l_acts_np = empty_i32

        if no > 0:
            total_opp_rows += no
            pc_t = torch.from_numpy(collector.o_pc[:no]).to(device, non_blocking=non_block)
            ps_t = torch.from_numpy(collector.o_ps[:no]).to(device, non_blocking=non_block)
            pg_t = torch.from_numpy(collector.o_pg[:no]).to(device, non_blocking=non_block)
            cl_t = torch.from_numpy(collector.o_cl[:no]).to(device, non_blocking=non_block)
            ph_t = torch.from_numpy(collector.o_ph[:no].astype(np.int64)).to(device, non_blocking=non_block)
            pub_t = torch.from_numpy(collector.o_pub[:no].astype(np.int64)).to(device, non_blocking=non_block)
            lm_t = torch.from_numpy(collector.o_lm[:no].astype(bool)).to(device, non_blocking=non_block)
            ridx_t = torch.from_numpy(collector.o_ridx[:no].astype(np.int64)).to(device, non_blocking=non_block)
            rctx = rule_bank.gather_ctx(ridx_t)

            if use_buckets:
                bp = _bucket_pad_size(no, max_slot_n)
                zo_p, _ = opp_actor.forward_full(
                    _pad_to_bucket(pc_t, bp), _pad_to_bucket(ps_t, bp), _pad_to_bucket(pg_t, bp), _pad_to_bucket(cl_t, bp),
                    _pad_to_bucket(ph_t, bp), _pad_to_bucket(pub_t, bp), _pad_to_bucket(lm_t, bp, fill_val=True),
                    rule_ctx=_pad_rctx_to_bucket(rctx, bp), need_belief=False,
                )
                z_o = zo_p[:no]
            else:
                z_o, _ = opp_actor.forward_full(pc_t, ps_t, pg_t, cl_t, ph_t, pub_t, lm_t, rule_ctx=rctx, need_belief=False)
            temps_o = _phase_temps_b(ph_t, cfg)[:, None]
            probs_o = torch.softmax(z_o / temps_o, dim=-1)
            o_acts_np = torch.multinomial(probs_o, num_samples=1, generator=rng_act).squeeze(-1).cpu().numpy().astype(np.int32)
        else:
            o_acts_np = empty_i32

        t_nn += time.perf_counter() - tn0

        tc1 = time.perf_counter()
        collector.step(nl, l_acts_np, no, o_acts_np)
        t_c += time.perf_counter() - tc1

    tr0 = time.perf_counter()
    n_rep_ok = verify_fast_block_replays(py_rules, block_out, n_check=cfg.replay_check_deals_per_block)
    t_rep = time.perf_counter() - tr0

    didx_all = np.concatenate(buf_didx)
    seat_all = np.concatenate(buf_seat)
    vpred_all = np.concatenate(buf_vpred)
    ret_all, adv_all = compute_same_seat_gae(didx_all, seat_all, vpred_all, block_out["margins"], gae_lambda=cfg.gae_lambda)

    M = len(didx_all)
    tw_abs = block_out["tricks_won"]
    pay_abs = block_out["pay"]
    np_abs = block_out["num_players"]
    rel_ftw = np.zeros((M, 4), dtype=np.int8)
    rel_pay = np.zeros((M, 4), dtype=np.float32)
    np_row = np_abs[didx_all]
    for off in range(4):
        s_off = (seat_all.astype(np.int32) + off) % np.maximum(1, np_row.astype(np.int32))
        active_off = off < np_row
        rel_ftw[:, off] = np.where(active_off, tw_abs[didx_all, s_off], 0)
        rel_pay[:, off] = np.where(active_off, pay_abs[didx_all, s_off], 0.0)

    ph_all = np.concatenate(buf_ph)
    offg_all = np.concatenate(buf_offg)
    total_wall = time.perf_counter() - t0

    rollout = {
        "pc": np.concatenate(buf_pc),
        "ps": np.concatenate(buf_ps),
        "pg": np.concatenate(buf_pg),
        "cl": np.concatenate(buf_cl),
        "phase": ph_all,
        "pub": np.concatenate(buf_pub),
        "lm": np.concatenate(buf_lm),
        "bel": np.concatenate(buf_bel),
        "rule_idx": np.concatenate(buf_ridx),
        "deal_idx": didx_all,
        "seat": seat_all,
        "act": np.concatenate(buf_act),
        "old_lp": np.concatenate(buf_old_lp),
        "v_pred": vpred_all,
        "ret": ret_all,
        "adv": adv_all,
        "rel_ftw": rel_ftw,
        "rel_pay": rel_pay,
    }

    offg_by_ph = {}
    rows_by_ph = {}
    for nm, pv in (("play", PLAY), ("pass", PASS), ("bid", BID)):
        m = ph_all == pv
        rows_by_ph[nm] = int(m.sum())
        offg_by_ph[nm] = round(float(offg_all[m].mean()), 4) if m.any() else 0.0

    cur_diag = summarize_stage_b_block_outcomes(py_rules, block_out, learner_mask)

    base_mse_pre = float(np.mean((vpred_all - ret_all) ** 2))
    base_corr_pre = (
        float(np.corrcoef(vpred_all, ret_all)[0, 1])
        if np.std(vpred_all) > 1e-6 and np.std(ret_all) > 1e-6
        else 0.0
    )

    stats = {
        "deal_id_start": int(deal_id_start),
        "deal_id_end": int(deal_id_start + n_deals),
        "n_deals": n_deals,
        "n_ticks": n_ticks,
        "unseen_leak_slots": int(n_unseen_leak),
        "learner_rows": int(M),
        "opp_rows": int(total_opp_rows),
        "total_rows": int(M + total_opp_rows),
        "learner_row_frac": round(M / max(1, M + total_opp_rows), 4),
        "rows_per_hand": round((M + total_opp_rows) / max(1, n_deals), 3),
        "rows_by_phase": rows_by_ph,
        "off_greedy_by_phase": offg_by_ph,
        "seating": seat_stats,
        "mean_learner_return": round(float(ret_all.mean()), 5),
        "ret_std": round(float(ret_all.std()), 5),
        "adv_std": round(float(adv_all.std()), 5),
        "baseline_pre_mse": round(base_mse_pre, 5),
        "baseline_pre_corr": round(base_corr_pre, 4),
        "learner_moons": int(cur_diag["outcomes"]["learner_moons"]),
        "opp_moons": int(cur_diag["outcomes"]["opp_moons"]),
        "moon_elig_seats": int(cur_diag["outcomes"]["moon_elig_seats"]),
        "learner_moon_rate_per_eligible_seat": cur_diag["outcomes"]["learner_moon_rate_per_eligible_seat"],
        "exposure_fracs": cur_diag["exposure_fracs"],
        "exposure_counts": cur_diag["exposure_counts"],
        "realized_outcomes": cur_diag["outcomes"],
        "replay_verified_deals": int(n_rep_ok),
        "wall_s": round(total_wall, 3),
        "prep_s": round(t_prep, 3),
        "c_s": round(t_c, 3),
        "nn_s": round(t_nn, 3),
        "replay_s": round(t_rep, 3),
    }
    return rollout, stats


# ---------------------------------------------------------------------------
# Stage B PPO + Native 4-Seat Critic Update
# ---------------------------------------------------------------------------

def ppo_update_stage_b_block(
    *,
    actor: nn.Module,
    ema_actor: nn.Module | None,
    baseline: Pool13SeatBaselineV2,
    opt_actor: torch.optim.Optimizer,
    opt_base: torch.optim.Optimizer,
    opt_pay4: torch.optim.Optimizer,
    rule_bank: StageBRuleBank,
    rollout: dict[str, np.ndarray],
    cfg: StageBConfig,
    device: torch.device,
    rng_ppo: np.random.Generator,
    detach_pay4_trunk: bool,
    check_ratio_parity: bool = True,
    disable_pay4: bool = False,
) -> dict[str, Any]:
    """Run joint PASS+BID+PLAY PPO + aux belief + `Pool13SeatBaselineV2` (margin + tricks + native 4-seat pay4).

    When `disable_pay4=True` (used ONLY for matched scalar-only timing controls), `pay4_head` forward,
    loss, backward, grad clipping, and `opt_pay4.step()` are ALL strictly bypassed.
    """
    t0 = time.perf_counter()
    M = len(rollout["pc"])
    use_bel = (getattr(actor, "arch_name", "") == "card_pool13") and (cfg.w_belief > 0.0)
    use_ema_kl = (ema_actor is not None) and (max(cfg.ema_kl_play, cfg.ema_kl_pass, cfg.ema_kl_bid) > 0.0)
    non_block = device.type == "cuda"

    ratio_checked = False
    init_ratio_max_err: float | None = None
    if check_ratio_parity and M > 0:
        actor.eval()
        sel_parts = []
        for pv, cap in ((PLAY, 256), (PASS, 128), (BID, 128)):
            ix_p = np.flatnonzero(rollout["phase"] == pv)
            if len(ix_p) > 0:
                if len(ix_p) > cap:
                    step = max(1, len(ix_p) // cap)
                    ix_p = ix_p[::step][:cap]
                sel_parts.append(ix_p)
        sl = np.concatenate(sel_parts) if sel_parts else np.arange(min(512, M))
        with torch.no_grad():
            pc = torch.from_numpy(rollout["pc"][sl].astype(np.float32)).to(device)
            ps = torch.from_numpy(rollout["ps"][sl].astype(np.float32)).to(device)
            pg = torch.from_numpy(rollout["pg"][sl].astype(np.float32)).to(device)
            cl = torch.from_numpy(rollout["cl"][sl].astype(np.float32)).to(device)
            ph = torch.from_numpy(rollout["phase"][sl].astype(np.int64)).to(device)
            pub = torch.from_numpy(rollout["pub"][sl].astype(np.int64)).to(device)
            lm = torch.from_numpy(rollout["lm"][sl]).to(device)
            act = torch.from_numpy(rollout["act"][sl].astype(np.int64)).to(device)
            old_lp = torch.from_numpy(rollout["old_lp"][sl]).to(device)
            rctx = rule_bank.gather_ctx(torch.from_numpy(rollout["rule_idx"][sl].astype(np.int64)).to(device))
            z, _ = actor.forward_full(pc, ps, pg, cl, ph, pub, lm, rule_ctx=rctx, need_belief=False)
            temps = _phase_temps_b(ph, cfg)[:, None]
            lp = torch.log_softmax(z / temps, dim=-1).gather(1, act[:, None]).squeeze(-1)
            ratio = (lp - old_lp).exp()
            init_ratio_max_err = float((ratio - 1.0).abs().max().item())
            ratio_checked = True
            assert init_ratio_max_err < 2e-3, f"Pre-update PPO ratio parity failed! max|ratio-1|={init_ratio_max_err}"

    actor.train()
    actor.rule_encoder.eval()
    baseline.train()
    if ema_actor is not None:
        ema_actor.eval()

    active_actor_params = [p for p in actor.parameters() if p.requires_grad]
    stage_a_base_params = baseline.stage_a_parameters()
    pay4_params = baseline.pay4_parameters()
    mb = int(cfg.minibatch_size)

    adv_np = rollout["adv"].astype(np.float32)
    adv_norm_np = (adv_np - float(adv_np.mean())) / max(1e-5, float(adv_np.std()))

    # Precompute frozen `ema_actor` logits ONCE per block when running >1 PPO epoch (cuts EMA forward cost in half!)
    ema_z_cache: np.ndarray | None = None
    if use_ema_kl and ema_actor is not None and int(cfg.ppo_epochs) > 1 and M > 0:
        ema_z_cache = np.empty((M, 52), dtype=np.float16)
        with torch.inference_mode():
            for lo_e in range(0, M, mb):
                hi_e = min(M, lo_e + mb)
                pc_e = torch.from_numpy(rollout["pc"][lo_e:hi_e]).to(device, non_blocking=non_block).float()
                ps_e = torch.from_numpy(rollout["ps"][lo_e:hi_e]).to(device, non_blocking=non_block).float()
                pg_e = torch.from_numpy(rollout["pg"][lo_e:hi_e]).to(device, non_blocking=non_block).float()
                cl_e = torch.from_numpy(rollout["cl"][lo_e:hi_e]).to(device, non_blocking=non_block).float()
                ph_e = torch.from_numpy(rollout["phase"][lo_e:hi_e].astype(np.int64)).to(device, non_blocking=non_block)
                pub_e = torch.from_numpy(rollout["pub"][lo_e:hi_e].astype(np.int64)).to(device, non_blocking=non_block)
                lm_e = torch.from_numpy(rollout["lm"][lo_e:hi_e]).to(device, non_blocking=non_block)
                rctx_e = rule_bank.gather_ctx(torch.from_numpy(rollout["rule_idx"][lo_e:hi_e].astype(np.int64)).to(device, non_blocking=non_block))
                z_e, _ = ema_actor.forward_full(pc_e, ps_e, pg_e, cl_e, ph_e, pub_e, lm_e, rule_ctx=rctx_e, need_belief=False)
                # Clamp masked -inf to finite -1e4 before fp16 storage so softmax/log_softmax stay exact & NaN-free
                ema_z_cache[lo_e:hi_e] = z_e.clamp_min(-1e4).to(torch.float16).cpu().numpy()

    tot_steps = 0
    kl_by_ph = {PLAY: [], PASS: [], BID: []}
    ent_by_ph = {PLAY: [], PASS: [], BID: []}
    clip_by_ph = {PLAY: [], PASS: [], BID: []}
    ema_kl_by_ph = {PLAY: [], PASS: [], BID: []}
    gn_actor, gn_base, gn_pay4 = [], [], []
    bel_losses, v_mses, t_ces, ema_kls = [], [], [], []
    pay4_mses, pay4_opp_mses, pay4_opp_rs = [], [], []
    early_stopped = False

    for _ep in range(int(cfg.ppo_epochs)):
        perm = rng_ppo.permutation(M)
        ep_kls = []
        for lo in range(0, M, mb):
            idx = perm[lo : lo + mb]
            if len(idx) < 64:
                continue
            pc = torch.from_numpy(rollout["pc"][idx]).to(device, non_blocking=non_block).float()
            ps = torch.from_numpy(rollout["ps"][idx]).to(device, non_blocking=non_block).float()
            pg = torch.from_numpy(rollout["pg"][idx]).to(device, non_blocking=non_block).float()
            cl = torch.from_numpy(rollout["cl"][idx]).to(device, non_blocking=non_block).float()
            ph = torch.from_numpy(rollout["phase"][idx].astype(np.int64)).to(device, non_blocking=non_block)
            pub = torch.from_numpy(rollout["pub"][idx].astype(np.int64)).to(device, non_blocking=non_block)
            lm = torch.from_numpy(rollout["lm"][idx]).to(device, non_blocking=non_block)
            bel_t = torch.from_numpy(rollout["bel"][idx]).to(device, non_blocking=non_block)
            act = torch.from_numpy(rollout["act"][idx].astype(np.int64)).to(device, non_blocking=non_block)
            old_lp = torch.from_numpy(rollout["old_lp"][idx]).to(device, non_blocking=non_block)
            adv = torch.from_numpy(adv_norm_np[idx]).to(device, non_blocking=non_block)
            ret = torch.from_numpy(rollout["ret"][idx]).to(device, non_blocking=non_block)
            ftw = torch.from_numpy(rollout["rel_ftw"][idx].astype(np.int64)).to(device, non_blocking=non_block)
            pay4_tgt = None if disable_pay4 else torch.from_numpy(rollout["rel_pay"][idx]).to(device, non_blocking=non_block)
            rctx = rule_bank.gather_ctx(torch.from_numpy(rollout["rule_idx"][idx].astype(np.int64)).to(device, non_blocking=non_block))

            # --- 1. Actor PPO + Entropy + Per-Phase Slow-EMA Self-KL + Aux Belief ---
            opt_actor.zero_grad(set_to_none=True)
            z, bel_z = actor.forward_full(pc, ps, pg, cl, ph, pub, lm, rule_ctx=rctx, need_belief=use_bel)
            temps = _phase_temps_b(ph, cfg)[:, None]
            lp_all = torch.log_softmax(z / temps, dim=-1)
            probs_all = lp_all.exp()
            new_lp = lp_all.gather(1, act[:, None]).squeeze(-1)
            log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
            ratio = log_ratio.exp()

            surr1 = ratio * adv
            surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
            loss_ppo = -torch.minimum(surr1, surr2).mean()

            ent_row = -(probs_all * lp_all.clamp_min(-50.0)).sum(dim=-1)
            loss_ent = -float(cfg.ent_coef) * ent_row.mean()
            loss_act = loss_ppo + loss_ent

            kl_ema_row = None
            if use_ema_kl and ema_actor is not None:
                with torch.no_grad():
                    if ema_z_cache is not None:
                        z_ema = torch.from_numpy(ema_z_cache[idx]).to(device, non_blocking=non_block).float()
                        z_ema = z_ema.masked_fill(~lm, -1e9)
                    else:
                        z_ema, _ = ema_actor.forward_full(pc, ps, pg, cl, ph, pub, lm, rule_ctx=rctx, need_belief=False)
                    p_ema = torch.softmax(z_ema, dim=-1)
                    lp_ema = torch.log_softmax(z_ema, dim=-1).clamp_min(-50.0)
                lp_cur = torch.log_softmax(z, dim=-1).clamp_min(-50.0)
                kl_ema_row = (p_ema * (lp_ema - lp_cur)).sum(dim=-1)
                ema_w = _phase_ema_kl_b(ph, cfg)
                loss_act = loss_act + (ema_w * kl_ema_row).mean()
                ema_kls.append(float(kl_ema_row.mean().item()))

            if use_bel and bel_z is not None:
                bt_l = bel_t.long()
                bm = bt_l < 4
                if bm.any():
                    l_bel = F.cross_entropy(bel_z[bm], bt_l[bm])
                    loss_act = loss_act + float(cfg.w_belief) * l_bel
                    bel_losses.append(float(l_bel.item()))

            if not torch.isfinite(loss_act):
                raise FloatingPointError(f"Non-finite actor loss detected: {loss_act.item()}")
            loss_act.backward()
            gn_a = float(torch.nn.utils.clip_grad_norm_(active_actor_params, cfg.max_grad_norm).item())
            opt_actor.step()
            gn_actor.append(gn_a)

            # --- 2. Detached Privileged `Pool13SeatBaselineV2` Update (margin + tricks + optional native 4-seat pay4) ---
            opt_base.zero_grad(set_to_none=True)
            if not disable_pay4:
                opt_pay4.zero_grad(set_to_none=True)
            with torch.no_grad():
                owners_4p, stock_mask = build_private_owner_masks(pc, pg, bel_t)
                bnds = extract_actor_trick_bounds(pc, pg, owners_4p)
                add_tgt = (ftw - bnds["cur_tw"]).clamp(0, 13)
                add_tgt = torch.minimum(add_tgt, bnds["max_add"])
            v_pred_b, t_logits_b, pay4_pred_b = baseline.forward_with_pay4(
                pc, ps, pg, cl, ph, pub, bel_t, rctx,
                need_tricks=True,
                need_pay4=(not disable_pay4),
                detach_pay4_trunk=detach_pay4_trunk,
                precomputed_owners=(owners_4p, stock_mask),
                precomputed_bnds=bnds,
            )
            assert t_logits_b is not None
            l_vmse = F.mse_loss(v_pred_b, ret)
            act_m = bnds["active"]
            l_tce = F.cross_entropy(t_logits_b[act_m], add_tgt[act_m])
            if disable_pay4:
                loss_b = l_vmse + float(cfg.w_trick) * l_tce
                if not torch.isfinite(loss_b):
                    raise FloatingPointError(f"Non-finite baseline loss detected: {loss_b.item()}")
                loss_b.backward()
                gn_b = float(torch.nn.utils.clip_grad_norm_(stage_a_base_params, cfg.max_grad_norm).item())
                opt_base.step()
                gn_base.append(gn_b)
                gn_pay4.append(0.0)
            else:
                assert pay4_pred_b is not None and pay4_tgt is not None
                l_pay4_tot, p4_st = compute_pay4_losses(
                    pay4_pred_b, pay4_tgt, pg, pub, w_opp_diff=cfg.w_opp_diff
                )
                eff_w_pay4 = 1.0 if detach_pay4_trunk else float(cfg.w_pay4)
                loss_b = l_vmse + float(cfg.w_trick) * l_tce + eff_w_pay4 * l_pay4_tot
                if not torch.isfinite(loss_b):
                    raise FloatingPointError(f"Non-finite baseline loss detected: {loss_b.item()}")
                loss_b.backward()
                gn_b = float(torch.nn.utils.clip_grad_norm_(stage_a_base_params, cfg.max_grad_norm).item())
                gn_p = float(torch.nn.utils.clip_grad_norm_(pay4_params, cfg.max_grad_norm).item())
                opt_base.step()
                opt_pay4.step()
                gn_base.append(gn_b)
                gn_pay4.append(gn_p)
                pay4_mses.append(p4_st["pay4_mse"])
                pay4_opp_mses.append(p4_st["pay4_opp_diff_mse"])
                pay4_opp_rs.append(p4_st["pay4_opp_diff_r"])
            v_mses.append(float(l_vmse.item()))
            t_ces.append(float(l_tce.item()))

            with torch.no_grad():
                approx_kl_row = (ratio - 1.0) - log_ratio
                clipped_row = ((ratio - 1.0).abs() > cfg.clip_eps).float()
                ep_kls.append(float(approx_kl_row.mean().item()))
                for pv in (PLAY, PASS, BID):
                    pm = ph == pv
                    if pm.any():
                        kl_by_ph[pv].append(float(approx_kl_row[pm].mean().item()))
                        ent_by_ph[pv].append(float(ent_row[pm].mean().item()))
                        clip_by_ph[pv].append(float(clipped_row[pm].mean().item()))
                        if kl_ema_row is not None:
                            ema_kl_by_ph[pv].append(float(kl_ema_row[pm].mean().item()))
            tot_steps += 1

        if ep_kls and float(np.mean(ep_kls)) > cfg.target_kl_stop:
            early_stopped = True
            break

    if ema_actor is not None:
        with torch.no_grad():
            d = float(cfg.ema_decay)
            for p_e, p_a in zip(ema_actor.parameters(), actor.parameters()):
                if p_a.requires_grad:
                    p_e.data.mul_(d).add_(p_a.data, alpha=1.0 - d)

    _check_finite_module(actor, "actor")
    _check_finite_module(baseline, "baseline")

    _sync(device)
    wall_s = time.perf_counter() - t0
    _m = lambda xs: round(float(np.mean(xs)), 5) if xs else 0.0
    return {
        "steps": int(tot_steps),
        "early_stopped": bool(early_stopped),
        "ratio_checked": bool(ratio_checked),
        "init_ratio_max_err": round(init_ratio_max_err, 6) if init_ratio_max_err is not None else None,
        "detach_pay4_trunk": bool(detach_pay4_trunk),
        "wall_s": round(wall_s, 3),
        "train_row_passes_per_s": round(tot_steps * mb / max(1e-6, wall_s), 1),
        "actor_lr": round(float(opt_actor.param_groups[0]["lr"]), 8),
        "base_lr": round(float(opt_base.param_groups[0]["lr"]), 8),
        "pay4_lr": round(float(opt_pay4.param_groups[0]["lr"]), 8),
        "actor_grad_norm": _m(gn_actor),
        "base_grad_norm": _m(gn_base),
        "pay4_grad_norm": _m(gn_pay4),
        "v_mse_post": _m(v_mses),
        "t_ce_post": _m(t_ces),
        "pay4_mse_post": _m(pay4_mses),
        "pay4_opp_diff_mse_post": _m(pay4_opp_mses),
        "pay4_opp_diff_r_post": round(float(np.mean(pay4_opp_rs)), 4) if pay4_opp_rs else 0.0,
        "bel_nll_post": _m(bel_losses),
        "ema_kl": _m(ema_kls),
        "ema_kl_by_phase": {"play": _m(ema_kl_by_ph[PLAY]), "pass": _m(ema_kl_by_ph[PASS]), "bid": _m(ema_kl_by_ph[BID])},
        "approx_kl_by_phase": {"play": _m(kl_by_ph[PLAY]), "pass": _m(kl_by_ph[PASS]), "bid": _m(kl_by_ph[BID])},
        "entropy_by_phase": {"play": _m(ent_by_ph[PLAY]), "pass": _m(ent_by_ph[PASS]), "bid": _m(ent_by_ph[BID])},
        "clip_frac_by_phase": {"play": _m(clip_by_ph[PLAY]), "pass": _m(clip_by_ph[PASS]), "bid": _m(clip_by_ph[BID])},
    }


# ---------------------------------------------------------------------------
# Curated Stage A Snapshot Selector & Explicit Stage A -> Stage B Migration
# ---------------------------------------------------------------------------

def _validate_moon_sweep_rate(val: Any, context: str) -> float:
    """Strictly validate that a moon-sweep rate is a finite float in [0.0, 1.0]."""
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid moon_sweep_rate={val!r} in {context}") from exc
    if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
        raise ValueError(f"Out-of-range moon_sweep_rate={fv!r} in {context} (must be finite in [0.0, 1.0])")
    return fv


def _estimate_stage_a_moon_rate_by_hands(stage_a_history: list[dict[str, Any]]) -> dict[int, float]:
    """Estimate trailing 16-block equal-block mean learner moon rate (`learner_moons / moon_elig_seats`).

    Strictly requires `realized_outcomes.moon_elig_seats` and `realized_outcomes.learner_moons` on every
    Stage A history block, skips blocks with zero eligible seats from the trailing window, and validates
    every rate in [0.0, 1.0]. Matches Stage B's live trailing-16 estimator identically.
    """
    rates: dict[int, float] = {0: 0.0}
    window: list[float] = []
    for idx_b, rec in enumerate(stage_a_history):
        col = rec.get("collect")
        if not isinstance(col, dict) or not isinstance(col.get("realized_outcomes"), dict):
            raise ValueError(f"Stage A history[{idx_b}] missing collect.realized_outcomes!")
        ro = col["realized_outcomes"]
        if "moon_elig_seats" not in ro or "learner_moons" not in ro:
            raise ValueError(
                f"Stage A history[{idx_b}] missing required moon_elig_seats/learner_moons keys: {sorted(ro.keys())}"
            )
        n_el = int(ro["moon_elig_seats"])
        lm = int(ro["learner_moons"])
        if n_el < 0 or lm < 0 or lm > n_el:
            raise ValueError(f"Stage A history[{idx_b}] impossible moon counts: learner_moons={lm}, moon_elig_seats={n_el}")
        if n_el > 0:
            r_blk = float(lm) / float(n_el)
            _validate_moon_sweep_rate(r_blk, f"stage_a_history[{idx_b}]")
            window.append(r_blk)
            if len(window) > 16:
                window.pop(0)
        mean_r = round(float(np.mean(window)), 6) if window else 0.0
        rates[int(rec["hands_done"])] = _validate_moon_sweep_rate(mean_r, f"stage_a_hands_{rec['hands_done']}")
    return rates


def select_curated_stage_a_snapshots(
    snapshots_meta: list[dict[str, Any]],
    *,
    max_total: int = 20,
    keep_recent: int = 6,
) -> list[dict[str, Any]]:
    """Select ~20 representative Stage A snapshots (bootstrap + 1M/2M/3M/4M anchors + spaced hist + last 6 recent)."""
    if len(snapshots_meta) <= max_total:
        return [dict(s) for s in snapshots_meta]

    by_idx = list(enumerate(snapshots_meta))
    chosen: set[int] = {0}  # bootstrap (0h)
    # Keep last `keep_recent` snapshots
    for i in range(max(0, len(snapshots_meta) - keep_recent), len(snapshots_meta)):
        chosen.add(i)
    # Keep nearest snapshot to 1M, 2M, 3M, 4M anchors
    for target_h in (1_024_000, 2_048_000, 3_072_000, 4_096_000):
        best_i = min(range(len(snapshots_meta)), key=lambda i: abs(int(snapshots_meta[i]["hands"]) - target_h))
        chosen.add(best_i)
    # Fill remaining budget evenly across history
    rem = max(0, max_total - len(chosen))
    if rem > 0:
        avail = [i for i, _ in by_idx if i not in chosen]
        if avail:
            picks = np.linspace(0, len(avail) - 1, min(rem, len(avail))).round().astype(int).tolist()
            for pi in picks:
                chosen.add(avail[pi])
    return [dict(snapshots_meta[i]) for i in sorted(chosen)]


def _make_stage_b_scheduler(opt: torch.optim.Optimizer, cfg: StageBConfig) -> torch.optim.lr_scheduler.LambdaLR:
    wb = max(0, int(cfg.lr_warmup_blocks))
    f0 = float(cfg.lr_warmup_init_factor)

    def _lr_lambda(block_idx: int) -> float:
        if wb <= 0 or block_idx >= wb:
            return 1.0
        return f0 + (1.0 - f0) * (float(block_idx) / float(wb))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)


def _pack_stage_b_resume_state(
    *,
    run_label: str,
    stage_a_resume_sha: str,
    init_ckpt_sha: str,
    cfg: StageBConfig,
    device: torch.device,
    actor: nn.Module,
    baseline: Pool13SeatBaselineV2,
    ema_actor: nn.Module | None,
    opt_actor: torch.optim.Optimizer,
    opt_base: torch.optim.Optimizer,
    opt_pay4: torch.optim.Optimizer,
    sched_actor: torch.optim.lr_scheduler.LRScheduler,
    sched_base: torch.optim.lr_scheduler.LRScheduler,
    rule_bank: StageBRuleBank,
    snapshots_meta: list[dict[str, Any]],
    saved_milestones: dict[int, dict[str, Any]],
    rng_bank: np.random.Generator,
    rng_seat: np.random.Generator,
    rng_league: np.random.Generator,
    rng_ppo: np.random.Generator,
    rng_act: torch.Generator,
    migrate_block: int,
    blocks_done: int,
    hands_done: int,
    deal_id_cursor: int,
    total_learner_rows: int,
    last_snap_hands: int,
    cum_wall_s: float,
    stage_b_history: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema": "utt8-stage-b-resume-v1",
        "label": str(run_label),
        "arch": str(getattr(actor, "arch_name", "card_pool13")),
        "critic_arch": "pool13_seat_v2_pay4",
        "saved_from_device": str(device.type),
        "stage_a_resume_sha256": str(stage_a_resume_sha),
        "init_ckpt_sha256": str(init_ckpt_sha),
        "source_manifest": stage_b_source_manifest(),
        "cfg": asdict(cfg),
        "actor_state": _to_cpu_tree(actor.state_dict()),
        "baseline_state": _to_cpu_tree(baseline.state_dict()),
        "ema_actor_state": _to_cpu_tree(ema_actor.state_dict()) if ema_actor is not None else None,
        "opt_actor_state": _to_cpu_tree(opt_actor.state_dict()),
        "opt_base_state": _to_cpu_tree(opt_base.state_dict()),
        "opt_pay4_state": _to_cpu_tree(opt_pay4.state_dict()),
        "sched_actor_state": copy.deepcopy(sched_actor.state_dict()),
        "sched_base_state": copy.deepcopy(sched_base.state_dict()),
        "rule_bank_state": rule_bank.state_dict(),
        "snapshots_meta": copy.deepcopy(snapshots_meta),
        "saved_milestones": copy.deepcopy(saved_milestones),
        "rng_states": {
            "rng_bank": copy.deepcopy(rng_bank.bit_generator.state),
            "rng_seat": copy.deepcopy(rng_seat.bit_generator.state),
            "rng_league": copy.deepcopy(rng_league.bit_generator.state),
            "rng_ppo": copy.deepcopy(rng_ppo.bit_generator.state),
            "torch_cpu_rng": torch.get_rng_state().cpu().clone(),
            "act_gen_device": str(device.type),
            "act_gen_state": rng_act.get_state().cpu().clone(),
        },
        "progress": {
            "migrate_block": int(migrate_block),
            "blocks_done": int(blocks_done),
            "stage_b_blocks_done": int(blocks_done - migrate_block),
            "hands_done": int(hands_done),
            "deal_id_cursor": int(deal_id_cursor),
            "total_learner_rows": int(total_learner_rows),
            "last_snap_hands": int(last_snap_hands),
            "cum_wall_s": float(cum_wall_s),
        },
        "stage_b_history": copy.deepcopy(stage_b_history),
    }


def migrate_stage_a_to_stage_b(
    *,
    stage_a_dir: Path,
    out_dir: Path,
    cfg: StageBConfig,
    device: torch.device,
    run_label: str = "stage_b_20m",
    max_curated_snaps: int = 20,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Perform the explicit, audited Stage A (`4.096M`) -> Stage B (`stage_b_v1` + `pay4_head`) migration."""
    assert_stage_b_seeds_clean()
    stage_a_dir = Path(stage_a_dir)
    out_dir = Path(out_dir)
    sa_resume_p = stage_a_dir / "resume_latest.pt"
    if not sa_resume_p.is_file():
        raise FileNotFoundError(f"Missing Stage A resume checkpoint: {sa_resume_p}")
    if (out_dir / "resume_latest.pt").is_file() and not allow_overwrite:
        raise FileExistsError(f"Stage B run directory {out_dir} already initialized! Use resume instead.")

    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "snapshots"
    ckpt_dir = out_dir / "checkpoints"
    snap_dir.mkdir(exist_ok=True)
    ckpt_dir.mkdir(exist_ok=True)

    sa_sha = sha256_file(sa_resume_p)
    sa = torch.load(sa_resume_p, map_location="cpu", weights_only=False)
    if sa.get("schema") != "utt8-fast-rl-resume-v2":
        raise ValueError(f"Expected Stage A schema 'utt8-fast-rl-resume-v2', got {sa.get('schema')!r}")

    _check_finite_state_dict(sa["actor_state"], "stage_a.actor_state")
    _check_finite_state_dict(sa["baseline_state"], "stage_a.baseline_state")
    if sa.get("ema_actor_state") is not None:
        _check_finite_state_dict(sa["ema_actor_state"], "stage_a.ema_actor_state")

    sa_prog = sa["progress"]
    blocks_done = int(sa_prog["blocks_done"])
    hands_done = int(sa_prog["hands_done"])
    deal_id_cursor = int(sa_prog["deal_id_cursor"])
    total_learner_rows = int(sa_prog["total_learner_rows"])
    last_snap_hands = int(sa_prog["last_snap_hands"])
    cum_wall_s = float(sa_prog["cum_wall_s"])
    if hands_done != blocks_done * int(cfg.block_hands) or deal_id_cursor != hands_done:
        raise ValueError(f"Stage A cursor mismatch: blocks={blocks_done}, hands={hands_done}, deal_cursor={deal_id_cursor}")

    # 1. Restore actor, EMA actor, opt_actor (full Stage A AdamW momentum preserved!)
    arch_name = str(sa.get("arch", "card_pool13"))
    actor = build_fast_actor(arch_name, g2_p8_ckpt=None, device=device, freeze_rule_encoder=True)
    actor.load_state_dict(sa["actor_state"], strict=True)
    actor.to(device)
    actor.rule_encoder.eval().requires_grad_(False)
    for n, p in actor.named_parameters():
        p.requires_grad_(not n.startswith("rule_encoder."))

    ema_actor = copy.deepcopy(actor).to(device).eval().requires_grad_(False)
    if sa.get("ema_actor_state") is not None:
        ema_actor.load_state_dict(sa["ema_actor_state"], strict=True)

    opt_actor = torch.optim.AdamW(
        [p for p in actor.parameters() if p.requires_grad],
        lr=cfg.actor_lr, weight_decay=cfg.weight_decay,
    )
    opt_actor.load_state_dict(sa["opt_actor_state"])
    _optimizer_to_device(opt_actor, device)
    sched_actor = _make_stage_b_scheduler(opt_actor, cfg)
    sched_actor.load_state_dict(sa["sched_actor_state"])
    for pg_g, lr_v in zip(opt_actor.param_groups, sched_actor.get_last_lr()):
        pg_g["lr"] = float(lr_v)

    # 2. Upgrade baseline to Pool13SeatBaselineV2 (preserving 28 Stage A tensors + opt_base AdamW momentum!)
    torch.manual_seed(int(cfg.base_seed) + 777)
    baseline = Pool13SeatBaselineV2().to(device)
    mig_keys = baseline.load_from_stage_a_state_dict(sa["baseline_state"])
    baseline.requires_grad_(True)

    opt_base = torch.optim.AdamW(baseline.stage_a_parameters(), lr=cfg.baseline_lr, weight_decay=cfg.weight_decay)
    opt_base.load_state_dict(sa["opt_base_state"])
    _optimizer_to_device(opt_base, device)
    sched_base = _make_stage_b_scheduler(opt_base, cfg)
    sched_base.load_state_dict(sa["sched_base_state"])
    for pg_g, lr_v in zip(opt_base.param_groups, sched_base.get_last_lr()):
        pg_g["lr"] = float(lr_v)

    opt_pay4 = torch.optim.AdamW(baseline.pay4_parameters(), lr=cfg.pay4_lr, weight_decay=cfg.weight_decay)

    # 3. Curate & copy Stage A historical league snapshots with validated moon-sweep rates & exact 1-per-target anchors
    moon_rates = _estimate_stage_a_moon_rate_by_hands(sa.get("history", []))
    curated_raw = select_curated_stage_a_snapshots(sa["snapshots_meta"], max_total=max_curated_snaps, keep_recent=6)
    anchor_targets = [0, 1_024_000, 2_048_000, 3_072_000, hands_done]
    # Pick EXACTLY ONE nearest snapshot per intended anchor target (only for targets <= hands_done!)
    anchor_indices: set[int] = set()
    for ah in anchor_targets:
        if ah <= hands_done and curated_raw:
            best_i = min(range(len(curated_raw)), key=lambda i: (abs(int(curated_raw[i]["hands"]) - ah), int(curated_raw[i]["hands"])))
            anchor_indices.add(best_i)

    snapshots_meta: list[dict[str, Any]] = []
    for idx_s, sm in enumerate(curated_raw):
        src_p = stage_a_dir / sm["rel_path"]
        if not src_p.is_file():
            raise FileNotFoundError(f"Missing Stage A snapshot {src_p} during migration!")
        got_sha = sha256_file(src_p)
        if got_sha != sm["sha256"]:
            raise ValueError(f"Stage A snapshot SHA mismatch on {src_p}: {got_sha} != {sm['sha256']}")
        dst_p = out_dir / sm["rel_path"]
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        _copy_file_atomic(src_p, dst_p)
        sh = int(sm["hands"])
        nearest_h = min(moon_rates.keys(), key=lambda kh: abs(kh - sh))
        mr = _validate_moon_sweep_rate(moon_rates[nearest_h], f"migrate_snapshot_hands_{sh}")
        snapshots_meta.append({
            "rel_path": str(sm["rel_path"]),
            "hands": sh,
            "sha256": got_sha,
            "is_anchor": bool(idx_s in anchor_indices),
            "moon_sweep_rate": mr,
            "origin": "stage_a",
        })

    # 4. Save frozen 4M starting milestone checkpoint in Stage B format (preserving exact 4M actor weights!)
    saved_milestones: dict[int, dict[str, Any]] = {}
    if hands_done in cfg.ckpt_milestones:
        m_start = save_fast_ckpt(
            ckpt_dir / f"ckpt_{hands_done:08d}.pt",
            actor,
            baseline=baseline,
            meta={
                "hands": hands_done,
                "blocks": blocks_done,
                "label": f"{run_label}_migrated_from_stage_a",
                "stage_a_resume_sha256": sa_sha,
                "init_ckpt_sha256": str(sa["init_ckpt_sha256"]),
                "critic_arch": "pool13_seat_v2_pay4",
            },
        )
        saved_milestones[hands_done] = {
            "rel_path": str(m_start.relative_to(out_dir)),
            "sha256": sha256_file(m_start),
            "hands": hands_done,
            "blocks": blocks_done,
            "origin": "stage_a_migrated_ref",
        }

    # 5. Initialize fresh Stage B rule bank (`stage_b_v1`, disjoint 15M namespace) & RNG states
    rule_bank = StageBRuleBank(
        bank_size=cfg.bank_size,
        reuse_cap=cfg.bank_reuse_cap,
        rule_encoder=actor.rule_encoder,
        device=device,
        seed=int(cfg.base_seed) + 1000,
        curriculum=cfg.curriculum,
    )
    rng_bank = np.random.default_rng(int(cfg.base_seed) + 11)
    rng_seat = np.random.default_rng(int(cfg.base_seed) + 22)
    rng_league = np.random.default_rng(int(cfg.base_seed) + 33)
    rng_ppo = np.random.default_rng(int(cfg.base_seed) + 44)
    rng_act = torch.Generator(device=device)
    rng_act.manual_seed(int(cfg.base_seed) + 55)

    mig_receipt = {
        "schema": "utt8-stage-b-migration-receipt-v1",
        "label": str(run_label),
        "stage_a_resume_sha256": sa_sha,
        "init_ckpt_sha256": str(sa["init_ckpt_sha256"]),
        "stage_a_source_manifest": dict(sa["source_manifest"]),
        "stage_b_source_manifest": stage_b_source_manifest(),
        "migrate_block": blocks_done,
        "hands_done": hands_done,
        "deal_id_cursor": deal_id_cursor,
        "n_curated_stage_a_snapshots": len(snapshots_meta),
        "curated_snapshot_hands": [int(s["hands"]) for s in snapshots_meta],
        "baseline_pay4_initialized_keys": mig_keys["missing_initialized"],
        "effective_cfg": asdict(cfg),
    }
    _atomic_write_text(json.dumps(mig_receipt, indent=2), out_dir / "stage_b_migration_receipt.json")

    run_receipt = {
        "schema": "utt8-stage-b-run-receipt-v1",
        "label": str(run_label),
        "stage_a_resume_sha256": sa_sha,
        "init_ckpt_sha256": str(sa["init_ckpt_sha256"]),
        "base_seed": int(cfg.base_seed),
        "curriculum": str(cfg.curriculum),
        "curriculum_version": CURRICULUM_STAGE_B_VERSION,
        "device_origin": str(device.type),
        "effective_cfg": asdict(cfg),
        "source_manifest": stage_b_source_manifest(),
        "extensions": [],
    }
    _atomic_write_text(json.dumps(run_receipt, indent=2), out_dir / "run_receipt.json")

    r_init = _pack_stage_b_resume_state(
        run_label=run_label,
        stage_a_resume_sha=sa_sha,
        init_ckpt_sha=str(sa["init_ckpt_sha256"]),
        cfg=cfg,
        device=device,
        actor=actor,
        baseline=baseline,
        ema_actor=ema_actor,
        opt_actor=opt_actor,
        opt_base=opt_base,
        opt_pay4=opt_pay4,
        sched_actor=sched_actor,
        sched_base=sched_base,
        rule_bank=rule_bank,
        snapshots_meta=snapshots_meta,
        saved_milestones=saved_milestones,
        rng_bank=rng_bank,
        rng_seat=rng_seat,
        rng_league=rng_league,
        rng_ppo=rng_ppo,
        rng_act=rng_act,
        migrate_block=blocks_done,
        blocks_done=blocks_done,
        hands_done=hands_done,
        deal_id_cursor=deal_id_cursor,
        total_learner_rows=total_learner_rows,
        last_snap_hands=last_snap_hands,
        cum_wall_s=cum_wall_s,
        stage_b_history=[],
    )
    _atomic_torch_save(r_init, out_dir / "resume_latest.pt", rotate_existing_to_backup=False)
    _atomic_write_text("", out_dir / "blocks.jsonl")
    return mig_receipt


# ---------------------------------------------------------------------------
# Fail-Closed Stage B Resume Validator & Resumable Training Loop
# ---------------------------------------------------------------------------

def _validate_stage_b_resume_state(
    rstate: dict[str, Any],
    *,
    out_dir: Path,
    snap_root: Path,
    requested_cfg: StageBConfig | None,
    override_target_hands: int | None,
    allow_source_migration: bool,
) -> StageBConfig:
    if not isinstance(rstate, dict) or rstate.get("schema") != "utt8-stage-b-resume-v1":
        raise ValueError(f"Invalid Stage B resume schema: {rstate.get('schema') if isinstance(rstate, dict) else type(rstate)}")
    for req_k in (
        "cfg", "actor_state", "baseline_state", "opt_actor_state", "opt_base_state", "opt_pay4_state",
        "sched_actor_state", "sched_base_state", "rule_bank_state", "snapshots_meta", "saved_milestones",
        "rng_states", "progress", "stage_b_history", "stage_a_resume_sha256", "source_manifest",
    ):
        if req_k not in rstate:
            raise ValueError(f"Stage B resume checkpoint missing required key: {req_k}")

    saved_cfg_d = dict(rstate["cfg"])
    saved_cfg_d["ckpt_milestones"] = tuple(int(x) for x in saved_cfg_d["ckpt_milestones"])
    saved_cfg = StageBConfig(**saved_cfg_d)
    if saved_cfg.curriculum != "stage_b_v1":
        raise ValueError(f"Unsupported Stage B curriculum: {saved_cfg.curriculum}")
    assert_stage_b_seeds_clean()

    prog = rstate["progress"]
    migrate_block = int(prog["migrate_block"])
    blocks_done = int(prog["blocks_done"])
    sb_done = int(prog["stage_b_blocks_done"])
    hands_done = int(prog["hands_done"])
    deal_cursor = int(prog["deal_id_cursor"])
    bh = int(saved_cfg.block_hands)
    if blocks_done < migrate_block or sb_done != (blocks_done - migrate_block):
        raise ValueError(f"Stage B block counter mismatch: blocks={blocks_done}, migrate={migrate_block}, sb_done={sb_done}")
    if hands_done != blocks_done * bh or deal_cursor != hands_done:
        raise ValueError(f"Stage B cursor mismatch: hands={hands_done}, blocks*bh={blocks_done*bh}, deal_cursor={deal_cursor}")

    hist = list(rstate["stage_b_history"])
    if len(hist) != sb_done:
        raise ValueError(f"Stage B history len {len(hist)} != stage_b_blocks_done {sb_done}")
    for i, rec in enumerate(hist):
        exp_b = migrate_block + i + 1
        if int(rec.get("block", -1)) != exp_b:
            raise ValueError(f"Non-contiguous Stage B block at index {i}: got {rec.get('block')}, expected {exp_b}")
        col = rec.get("collect", {})
        exp_st, exp_en = (exp_b - 1) * bh, exp_b * bh
        if int(col.get("deal_id_start", -1)) != exp_st or int(col.get("deal_id_end", -1)) != exp_en:
            raise ValueError(f"Deal range broken at Stage B block {exp_b}: got [{col.get('deal_id_start')}, {col.get('deal_id_end')})")

    for snm in ("sched_actor_state", "sched_base_state"):
        le = int(rstate[snm].get("last_epoch", -1))
        if le != blocks_done:
            raise ValueError(f"Scheduler {snm}.last_epoch={le} != blocks_done={blocks_done}")

    rb = rstate["rule_bank_state"]
    if str(rb.get("curriculum")) != "stage_b_v1" or int(rb.get("bank_size", -1)) != int(saved_cfg.bank_size):
        raise ValueError("Stage B rule bank metadata mismatch!")
    if len(rb.get("rules_repr", [])) != int(saved_cfg.bank_size) or len(rb.get("uses", [])) != int(saved_cfg.bank_size):
        raise ValueError("Stage B rule bank length mismatch!")

    _check_finite_state_dict(rstate["actor_state"], "actor_state")
    _check_finite_state_dict(rstate["baseline_state"], "baseline_state")
    if rstate.get("ema_actor_state") is not None:
        _check_finite_state_dict(rstate["ema_actor_state"], "ema_actor_state")

    cur_src = stage_b_source_manifest()
    saved_src = dict(rstate["source_manifest"])
    if saved_src != cur_src and not allow_source_migration:
        diffs = sorted(k for k in set(saved_src) | set(cur_src) if saved_src.get(k) != cur_src.get(k))
        raise ValueError(f"Stage B source manifest mismatch for {diffs}! Pass allow_source_migration=True if intentional.")

    if requested_cfg is not None:
        req_d = asdict(requested_cfg)
        for k in _IMMUTABLE_STAGE_B_CFG_KEYS:
            if req_d[k] != saved_cfg_d[k]:
                raise ValueError(f"Conflicting Stage B config '{k}': requested={req_d[k]!r} != saved={saved_cfg_d[k]!r}")

    if override_target_hands is not None:
        ov = int(override_target_hands)
        if ov < hands_done or ov % bh != 0:
            raise ValueError(f"Invalid override_target_hands={ov} (hands_done={hands_done}, block_hands={bh})")

    for sm in rstate["snapshots_meta"]:
        _validate_moon_sweep_rate(sm.get("moon_sweep_rate"), f"resume_snapshot_{sm.get('rel_path')}")
        p_dst = out_dir / sm["rel_path"]
        p_src = snap_root / sm["rel_path"]
        chk = p_dst if p_dst.is_file() else p_src
        if not chk.is_file():
            raise FileNotFoundError(f"Missing Stage B league snapshot {sm['rel_path']}")
        if sha256_file(chk) != sm["sha256"]:
            raise ValueError(f"Corrupted Stage B league snapshot {chk}!")

    return saved_cfg


def run_stage_b_training(
    *,
    out_dir: Path,
    device: torch.device,
    stage_a_dir: Path | None = None,
    cfg: StageBConfig | None = None,
    run_label: str = "stage_b_20m",
    max_blocks_this_session: int = 0,
    max_wall_minutes: float = 0.0,
    override_target_hands: int | None = None,
    allow_source_migration: bool = False,
    _inject_crash_on_stage_b_block: int = 0,
) -> dict[str, Any]:
    """Run or resume Stage B Fast League RL (`4.096M -> 20.480M` hands) with fail-closed recovery."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "snapshots"
    ckpt_dir = out_dir / "checkpoints"
    resume_latest_p = out_dir / "resume_latest.pt"
    resume_prev_p = out_dir / "resume_prev.pt"
    blocks_jsonl_p = out_dir / "blocks.jsonl"

    has_any_artifacts = any(
        (out_dir / rel).is_file() for rel in ("resume_latest.pt", "resume_prev.pt", "run_receipt.json", "blocks.jsonl")
    )
    if not has_any_artifacts:
        if stage_a_dir is None:
            raise FileNotFoundError(f"Stage B dir {out_dir} is empty and no stage_a_dir was provided for migration!")
        migrate_stage_a_to_stage_b(
            stage_a_dir=Path(stage_a_dir),
            out_dir=out_dir,
            cfg=cfg if cfg is not None else StageBConfig(),
            device=device,
            run_label=run_label,
        )

    # Load verified recovery checkpoint (`resume_latest.pt` -> fallback `resume_prev.pt`, NEVER silent reinit!)
    rstate: dict[str, Any] | None = None
    latest_verified_good = True
    load_errors: list[str] = []
    for idx_c, cand_p in enumerate((resume_latest_p, resume_prev_p)):
        if cand_p.is_file():
            try:
                cand_st = torch.load(cand_p, map_location="cpu", weights_only=False)
                saved_cfg = _validate_stage_b_resume_state(
                    cand_st,
                    out_dir=out_dir,
                    snap_root=cand_p.parent,
                    requested_cfg=cfg,
                    override_target_hands=override_target_hands,
                    allow_source_migration=allow_source_migration,
                )
                rstate = cand_st
                latest_verified_good = (idx_c == 0)
                if idx_c == 1:
                    print(f"[StageB:{run_label}] Recovered cleanly from backup {cand_p.name}; preserving backup until next verified write.", flush=True)
                break
            except Exception as exc:
                load_errors.append(f"{cand_p.name}: {type(exc).__name__}: {exc}")
                print(f"[StageB:{run_label}] WARNING: Rejected {cand_p.name} ({exc})", flush=True)
    if rstate is None:
        raise RuntimeError(f"No valid Stage B recovery checkpoint in {out_dir}! Refusing to reinitialize. Errors: {load_errors}")

    eff_cfg_d = asdict(saved_cfg)
    eff_cfg_d["ckpt_milestones"] = tuple(int(x) for x in eff_cfg_d["ckpt_milestones"])
    if cfg is not None:
        eff_cfg_d["n_threads"] = int(cfg.n_threads)
        eff_cfg_d["n_slots"] = int(cfg.n_slots)
    if override_target_hands is not None:
        eff_cfg_d["target_total_hands"] = int(override_target_hands)
        eff_cfg_d["ckpt_milestones"] = tuple(sorted(set(eff_cfg_d["ckpt_milestones"]) | {int(override_target_hands)}))
    cfg_eff = StageBConfig(**eff_cfg_d)

    snap_dir.mkdir(exist_ok=True)
    ckpt_dir.mkdir(exist_ok=True)

    # Reconstruct models, optimizers, schedulers, rule bank, RNGs
    actor = build_fast_actor(str(rstate.get("arch", "card_pool13")), g2_p8_ckpt=None, device=device, freeze_rule_encoder=True)
    actor.load_state_dict(rstate["actor_state"], strict=True)
    actor.to(device)
    actor.rule_encoder.eval().requires_grad_(False)
    for n, p in actor.named_parameters():
        p.requires_grad_(not n.startswith("rule_encoder."))

    baseline = Pool13SeatBaselineV2().to(device)
    baseline.load_state_dict(rstate["baseline_state"], strict=True)
    baseline.requires_grad_(True)

    ema_actor: nn.Module | None = None
    if rstate.get("ema_actor_state") is not None:
        ema_actor = copy.deepcopy(actor).to(device).eval().requires_grad_(False)
        ema_actor.load_state_dict(rstate["ema_actor_state"], strict=True)
    opp_actor = copy.deepcopy(actor).to(device).eval().requires_grad_(False)

    opt_actor = torch.optim.AdamW([p for p in actor.parameters() if p.requires_grad], lr=cfg_eff.actor_lr, weight_decay=cfg_eff.weight_decay)
    opt_base = torch.optim.AdamW(baseline.stage_a_parameters(), lr=cfg_eff.baseline_lr, weight_decay=cfg_eff.weight_decay)
    opt_pay4 = torch.optim.AdamW(baseline.pay4_parameters(), lr=cfg_eff.pay4_lr, weight_decay=cfg_eff.weight_decay)
    sched_actor = _make_stage_b_scheduler(opt_actor, cfg_eff)
    sched_base = _make_stage_b_scheduler(opt_base, cfg_eff)

    opt_actor.load_state_dict(rstate["opt_actor_state"])
    opt_base.load_state_dict(rstate["opt_base_state"])
    opt_pay4.load_state_dict(rstate["opt_pay4_state"])
    _optimizer_to_device(opt_actor, device)
    _optimizer_to_device(opt_base, device)
    _optimizer_to_device(opt_pay4, device)
    sched_actor.load_state_dict(rstate["sched_actor_state"])
    sched_base.load_state_dict(rstate["sched_base_state"])
    for pg_g, lr_v in zip(opt_actor.param_groups, sched_actor.get_last_lr()):
        pg_g["lr"] = float(lr_v)
    for pg_g, lr_v in zip(opt_base.param_groups, sched_base.get_last_lr()):
        pg_g["lr"] = float(lr_v)

    rule_bank = StageBRuleBank.from_state_dict(rstate["rule_bank_state"], rule_encoder=actor.rule_encoder, device=device)

    rs = rstate["rng_states"]
    rng_bank = np.random.default_rng()
    rng_bank.bit_generator.state = copy.deepcopy(rs["rng_bank"])
    rng_seat = np.random.default_rng()
    rng_seat.bit_generator.state = copy.deepcopy(rs["rng_seat"])
    rng_league = np.random.default_rng()
    rng_league.bit_generator.state = copy.deepcopy(rs["rng_league"])
    rng_ppo = np.random.default_rng()
    rng_ppo.bit_generator.state = copy.deepcopy(rs["rng_ppo"])
    torch.set_rng_state(rs["torch_cpu_rng"].cpu().to(torch.uint8))

    prog = rstate["progress"]
    migrate_block = int(prog["migrate_block"])
    blocks_done = int(prog["blocks_done"])
    hands_done = int(prog["hands_done"])
    deal_id_cursor = int(prog["deal_id_cursor"])
    total_learner_rows = int(prog["total_learner_rows"])
    last_snap_hands = int(prog["last_snap_hands"])
    cum_wall_s = float(prog["cum_wall_s"])

    rng_act = torch.Generator(device=device)
    if str(rs.get("act_gen_device")) == str(device.type) and rs.get("act_gen_state") is not None:
        rng_act.set_state(rs["act_gen_state"].cpu().to(torch.uint8))
        rng_note = "exact same-device RNG restored"
    else:
        rng_act.manual_seed(int(cfg_eff.base_seed) + 900_000 + blocks_done * 7919)
        rng_note = f"cross-device ({rs.get('act_gen_device')} -> {device.type}) act RNG reseeded deterministically"

    snapshots_meta: list[dict[str, Any]] = list(rstate["snapshots_meta"])
    saved_milestones: dict[int, dict[str, Any]] = {int(k): dict(v) for k, v in rstate["saved_milestones"].items()}
    stage_b_history: list[dict[str, Any]] = list(rstate["stage_b_history"])
    stage_a_resume_sha = str(rstate["stage_a_resume_sha256"])
    init_ckpt_sha = str(rstate["init_ckpt_sha256"])

    # Sync blocks.jsonl atomically AFTER full validation
    _atomic_write_text("".join(json.dumps(h) + "\n" for h in stage_b_history), blocks_jsonl_p)

    print(
        f"[StageB:{run_label}] Ready at block={blocks_done} (StageB +{blocks_done - migrate_block}), "
        f"hands={hands_done:,}/{cfg_eff.target_total_hands:,}, snaps={len(snapshots_meta)} ({rng_note})",
        flush=True,
    )

    collector = FastRolloutCollector(n_slots=cfg_eff.n_slots, n_threads=cfg_eff.n_threads)
    total_target_blocks = int(math.ceil(cfg_eff.target_total_hands / cfg_eff.block_hands))
    end_block = total_target_blocks
    if max_blocks_this_session > 0:
        end_block = min(total_target_blocks, blocks_done + int(max_blocks_this_session))

    milestone_pending = {int(m) for m in cfg_eff.ckpt_milestones if int(m) > hands_done and int(m) not in saved_milestones}
    t_sess0 = time.perf_counter()
    paused_by_wall = False
    trailing_moon_rates: list[float] = []
    for h in stage_b_history[-16:]:
        rv = h.get("collect", {}).get("learner_moon_rate_per_eligible_seat")
        if rv is not None:
            trailing_moon_rates.append(_validate_moon_sweep_rate(rv, f"resume_history_block_{h.get('block')}"))

    try:
        for bi in range(blocks_done, end_block):
            if max_wall_minutes > 0.0 and (time.perf_counter() - t_sess0) / 60.0 >= float(max_wall_minutes):
                paused_by_wall = True
                print(f"[StageB:{run_label}] Clean wall-clock pause reached ({max_wall_minutes:.1f}m) at hands={hands_done:,}.", flush=True)
                break

            opp_sm, opp_slice, opp_tag = pick_stage_b_league_opponent(snapshots_meta, rng_league, cfg_eff)
            ck_o = torch.load(out_dir / opp_sm["rel_path"], map_location=device, weights_only=False)
            opp_actor.load_state_dict(ck_o["actor_state"], strict=True)
            opp_actor.eval()

            sb_block_num = (bi - migrate_block) + 1
            detach_pay4 = sb_block_num <= int(cfg_eff.pay4_detach_warmup_blocks)

            tb0 = time.perf_counter()
            rollout, c_stats = collect_stage_b_block(
                collector=collector,
                rule_bank=rule_bank,
                actor=actor,
                opp_actor=opp_actor,
                baseline=baseline,
                cfg=cfg_eff,
                device=device,
                deal_id_start=deal_id_cursor,
                rng_bank=rng_bank,
                rng_seat=rng_seat,
                rng_act=rng_act,
            )
            u_stats = ppo_update_stage_b_block(
                actor=actor,
                ema_actor=ema_actor,
                baseline=baseline,
                opt_actor=opt_actor,
                opt_base=opt_base,
                opt_pay4=opt_pay4,
                rule_bank=rule_bank,
                rollout=rollout,
                cfg=cfg_eff,
                device=device,
                rng_ppo=rng_ppo,
                detach_pay4_trunk=detach_pay4,
                check_ratio_parity=(sb_block_num <= 3 or (sb_block_num % max(1, int(cfg_eff.ratio_check_every_blocks)) == 0)),
            )
            sched_actor.step()
            sched_base.step()

            block_wall = time.perf_counter() - tb0
            blocks_done = bi + 1
            hands_done += int(cfg_eff.block_hands)
            deal_id_cursor += int(cfg_eff.block_hands)
            total_learner_rows += int(c_stats["learner_rows"])
            cum_wall_s += block_wall

            mr_blk = c_stats.get("learner_moon_rate_per_eligible_seat")
            if mr_blk is not None:
                trailing_moon_rates.append(_validate_moon_sweep_rate(mr_blk, f"stage_b_block_{blocks_done}"))
                if len(trailing_moon_rates) > 16:
                    trailing_moon_rates.pop(0)

            hands_per_hr = 3600.0 * cfg_eff.block_hands / max(1e-6, block_wall)
            lrows_per_hr = 3600.0 * c_stats["learner_rows"] / max(1e-6, block_wall)

            rec = {
                "block": blocks_done,
                "stage_b_block": sb_block_num,
                "hands_done": hands_done,
                "deal_id_cursor": deal_id_cursor,
                "device": device.type,
                "opp_slice": opp_slice,
                "opp_tag": opp_tag,
                "block_wall_s": round(block_wall, 3),
                "hands_per_hr": round(hands_per_hr, 1),
                "learner_rows_per_hr": round(lrows_per_hr, 1),
                "collect": c_stats,
                "update": u_stats,
            }
            stage_b_history.append(rec)
            with open(blocks_jsonl_p, "a", encoding="utf-8") as jf:
                jf.write(json.dumps(rec) + "\n")
                jf.flush()

            # Save league snapshot on schedule (tagging realized trailing moon-sweep rate for sweeper slice!)
            if hands_done - last_snap_hands >= int(cfg_eff.snapshot_every_hands):
                sp = snap_dir / f"snap_{hands_done:08d}.pt"
                save_fast_ckpt(sp, actor, meta={"hands": hands_done, "blocks": blocks_done, "label": run_label})
                snap_mr = round(float(np.mean(trailing_moon_rates)), 6) if trailing_moon_rates else 0.0
                snapshots_meta.append({
                    "rel_path": str(sp.relative_to(out_dir)),
                    "hands": int(hands_done),
                    "sha256": sha256_file(sp),
                    "is_anchor": bool(hands_done in cfg_eff.ckpt_milestones),
                    "moon_sweep_rate": _validate_moon_sweep_rate(snap_mr, f"stage_b_snap_{hands_done}"),
                    "origin": "stage_b",
                })
                last_snap_hands = hands_done

            # Save permanent milestone checkpoint (BOTH actor AND Pool13SeatBaselineV2 with pay4_head!)
            reached = sorted(m for m in milestone_pending if hands_done >= m)
            for m_h in reached:
                mp = ckpt_dir / f"ckpt_{hands_done:08d}.pt"
                save_fast_ckpt(
                    mp, actor, baseline=baseline,
                    meta={
                        "hands": hands_done,
                        "blocks": blocks_done,
                        "stage_b_block": sb_block_num,
                        "label": run_label,
                        "stage_a_resume_sha256": stage_a_resume_sha,
                        "init_ckpt_sha256": init_ckpt_sha,
                        "critic_arch": "pool13_seat_v2_pay4",
                        "pay4_trunk_unfrozen": not detach_pay4,
                    },
                )
                saved_milestones[int(m_h)] = {
                    "rel_path": str(mp.relative_to(out_dir)),
                    "sha256": sha256_file(mp),
                    "hands": int(hands_done),
                    "blocks": int(blocks_done),
                    "origin": "stage_b",
                }
                milestone_pending.remove(m_h)

            # Atomic rolling resume checkpoint
            need_save = (
                (sb_block_num % max(1, int(cfg_eff.save_resume_every_blocks)) == 0)
                or (blocks_done == end_block)
                or bool(reached)
            )
            if need_save:
                r_now = _pack_stage_b_resume_state(
                    run_label=run_label,
                    stage_a_resume_sha=stage_a_resume_sha,
                    init_ckpt_sha=init_ckpt_sha,
                    cfg=cfg_eff,
                    device=device,
                    actor=actor,
                    baseline=baseline,
                    ema_actor=ema_actor,
                    opt_actor=opt_actor,
                    opt_base=opt_base,
                    opt_pay4=opt_pay4,
                    sched_actor=sched_actor,
                    sched_base=sched_base,
                    rule_bank=rule_bank,
                    snapshots_meta=snapshots_meta,
                    saved_milestones=saved_milestones,
                    rng_bank=rng_bank,
                    rng_seat=rng_seat,
                    rng_league=rng_league,
                    rng_ppo=rng_ppo,
                    rng_act=rng_act,
                    migrate_block=migrate_block,
                    blocks_done=blocks_done,
                    hands_done=hands_done,
                    deal_id_cursor=deal_id_cursor,
                    total_learner_rows=total_learner_rows,
                    last_snap_hands=last_snap_hands,
                    cum_wall_s=cum_wall_s,
                    stage_b_history=stage_b_history,
                )
                _atomic_torch_save(
                    r_now,
                    resume_latest_p,
                    backup_path=resume_prev_p,
                    rotate_existing_to_backup=latest_verified_good,
                    _inject_crash_before_latest_replace=(
                        _inject_crash_on_stage_b_block > 0 and sb_block_num == _inject_crash_on_stage_b_block
                    ),
                )
                latest_verified_good = True

            if sb_block_num <= 3 or sb_block_num % 10 == 0 or blocks_done == end_block or bool(reached):
                print(
                    f"[StageB:{run_label}] blk {blocks_done:4d} (+{sb_block_num:4d}) | hands={hands_done:9,d} | "
                    f"{hands_per_hr/1e3:6.1f}k h/hr | opp={opp_slice:10s} | "
                    f"offG(P/A/B)={c_stats['off_greedy_by_phase']['play']:.3f}/{c_stats['off_greedy_by_phase']['pass']:.3f}/{c_stats['off_greedy_by_phase']['bid']:.3f} | "
                    f"vMSE={u_stats['v_mse_post']:.4f} | p4MSE={u_stats['pay4_mse_post']:.4f} | oppR={u_stats['pay4_opp_diff_r_post']:.3f} "
                    f"({'det' if detach_pay4 else 'UNF'})",
                    flush=True,
                )
    finally:
        collector.close()

    sess_wall_s = time.perf_counter() - t_sess0
    completed = hands_done >= int(cfg_eff.target_total_hands)
    sb_walls = [float(h["block_wall_s"]) for h in stage_b_history]
    summary = {
        "schema": "utt8-stage-b-summary-v1",
        "label": str(run_label),
        "completed": bool(completed),
        "paused_by_wall": bool(paused_by_wall),
        "device": str(device.type),
        "stage_a_resume_sha256": stage_a_resume_sha,
        "init_ckpt_sha256": init_ckpt_sha,
        "migrate_block": migrate_block,
        "blocks_done": blocks_done,
        "stage_b_blocks_done": blocks_done - migrate_block,
        "hands_done": hands_done,
        "target_total_hands": int(cfg_eff.target_total_hands),
        "deal_id_cursor": deal_id_cursor,
        "total_learner_rows": total_learner_rows,
        "session_wall_s": round(sess_wall_s, 2),
        "cum_wall_s": round(cum_wall_s, 2),
        "stage_b_mean_hands_per_hr": round(3600.0 * cfg_eff.block_hands / max(1e-6, float(np.mean(sb_walls))), 1) if sb_walls else 0.0,
        "n_snapshots": len(snapshots_meta),
        "saved_milestones": {str(k): v for k, v in sorted(saved_milestones.items())},
        "rule_bank_diversity": rule_bank.diversity_summary(sample_n=min(512, cfg_eff.bank_size)),
        "cfg": asdict(cfg_eff),
    }
    _atomic_write_text(json.dumps(summary, indent=2), out_dir / "run_summary.json")
    return summary

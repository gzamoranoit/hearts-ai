"""Stage B Broadened Curriculum, Genuinely Unseen Replacement Holdouts & Disjoint 15M Seed Registry.

Design & Historical Exposure Guarantees:
  1. Unlocks three previously excluded structural families in their clean base forms:
       - `stage_b_two_exact`             : 2p exact contracts (pass_count=0, standard card_power, no parity/set_bonus)
       - `stage_b_solo_exact_overtrump`  : 3p/4p individual exact + mandatory overtrumping (pass_count=0, std card_power, no parity/set_bonus)
       - `stage_b_team_exact_overtrump`  : 4p partnership exact + mandatory overtrumping (pass_count=0, std card_power, no parity/set_bonus)
  2. BEFORE unlocking, reserves three genuinely unseen compositional replacement holdout families
     strictly inside the historically 0%-exposed `held_out_r4` boundary (proven 0 hits across all
     R1/R2/R3/R4/R6/v8A/v8B/Stage A training distributions AND 0 hits across Stage B, verified
     under ALL 24 suit permutations):
       - `unseen_two_exact_pass_rev`              : 2p exact + (passing OR nonstandard card_power OR parity/set_bonus)
       - `unseen_solo_exact_overtrump_pass_rev`   : 3p/4p solo exact + mandatory overtrump + (passing OR nonstandard card_power OR parity/set_bonus)
       - `unseen_team_exact_overtrump_partner_pass`: 4p team exact + mandatory overtrump + (partner passing OR nonstandard card_power OR parity/set_bonus)
  3. Retains ALL canonical v4 exclusions (`is_held_out_v4`, including Hearts, Spades, Whist, Oh Hell,
     Duel, Euchre) and `is_partner_exact_any_perm` across all 24 suit permutations.
  4. Preserves strong moon-eligible (~24%), nil-eligible (~23%), 2-player (~16%), partnership (~28%),
     and passing (~45%) exposure, with rich realized-outcome telemetry per block.
  5. Enforces a fail-closed disjoint 15,000,000 seed registry separate from all historical & reserved seeds.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import itertools
from typing import Any

import numpy as np

from utt_v4 import rules as r
from utt_v7.full import games as full_games
from utt_v7.scale import games as scale_games
from utt_v7.scale.curricula import CURRICULUM_D, _draw_common_3p4p, _draw_min_contract
from utt_v7.scale.r4_curriculum import (
    _draw_2p_no_contract,
    _draw_ordinary_team_exact,
    _maybe_enable_overtrump_non_exact,
    held_out_r4,
)
from utt_v7.scale.v2_data import allowed_r6_all_suit_perms, is_partner_exact_any_perm
from utt_v8.data_v8 import (
    PRIOR_EVAL_SEEDS,
    RESERVED_SEEDS,
    V8A_HISTORICAL_SHARD_SEEDS,
    assert_v8_seed_allowed,
)
from utt_v8.fast_rl.critic_crossover import CRITIC_AUDIT_SEEDS
from utt_v8.fast_rl.curriculum_2m import (
    FAST_RL_2M_SEEDS,
    PILOT_11M_SEEDS,
    _draw_min_nil_bag_rule,
    _draw_moon_and_threshold_rule,
    _draw_solo_exact_non_overtrump,
    summarize_block_outcomes,
    summarize_rules_exposure,
)
from utt_v8.fast_rl.tournament import STAGE_A_13M_SEEDS, TOURNAMENT_SEEDS

# Inline immutable historical Hearts specialist seeds so Colab bundle has ZERO `hearts_ai` dependency!
HEARTS_L6V3_5K_SEEDS: dict[str, int] = {
    "smoke": 14_109_000,
    "full_5000": 14_110_000,
}
PRIOR_HEARTS_SPECIALIST_SEEDS = frozenset({
    8_290_000,
    8_291_000,
    196_142_030,
    196_145_100,
    196_145_200,
})

CURRICULUM_STAGE_B_VERSION = "stage_b_broad_v1"
STAGE_B_GUARD_VERSION = "stage_b_guard_v1"
_ALLOWED_ALL_PERMS_CACHE: dict[tuple[str, str], bool] = {}

# Disjoint 15M seed namespace for Stage B (4.096M -> ~20.48M hands)
STAGE_B_SEEDS: dict[str, int] = {
    # Training stream (bank + deals; deal_id_cursor starts monotonically at 4,096,000)
    "train_base": 15_100_000,
    "preflight_cal": 15_010_000,
    # Lightweight in-Colab milestone dev suites (Practiced / Newly Unlocked / Genuinely Unseen)
    "dev_practiced": 15_021_000,
    "dev_unlocked": 15_023_000,
    "dev_unseen": 15_025_000,
    "dev_suite7": 15_027_000,
    "dev_hearts": 15_029_000,
    "dev_critic_leaves": 15_031_000,
    "dev_search_unlocked": 15_033_000,
    "dev_search_unseen": 15_035_000,
    # Fresh locked confirmation suites (never touched during training!)
    "confirm_practiced": 15_041_000,
    "confirm_unlocked": 15_043_000,
    "confirm_unseen": 15_045_000,
    "confirm_suite7": 15_047_000,
    "confirm_hearts_5k": 15_049_000,
    "confirm_search_cal": 15_051_000,
    "confirm_search_unseen": 15_053_000,
    "confirm_search_unlocked": 15_055_000,
    "confirm_search_suite7": 15_057_000,
    "confirm_direct_champ": 15_061_000,
    # Isolated smoke / recovery tests
    "smoke_train_base": 15_900_000,
}

_STANDARD_SUIT_POWER = tuple(range(13))


def assert_stage_b_seeds_clean(extra_seeds: dict[str, int] | None = None) -> dict[str, int]:
    """Fail-closed disjointness check across Stage B 15M seeds and every historical/reserved seed."""
    all_named = dict(STAGE_B_SEEDS)
    if extra_seeds:
        all_named.update(extra_seeds)
    forbidden = (
        set(RESERVED_SEEDS)
        | set(V8A_HISTORICAL_SHARD_SEEDS)
        | set(PRIOR_EVAL_SEEDS)
        | set(PILOT_11M_SEEDS)
        | set(FAST_RL_2M_SEEDS.values())
        | set(STAGE_A_13M_SEEDS)
        | set(TOURNAMENT_SEEDS.values())
        | set(CRITIC_AUDIT_SEEDS.values())
        | set(HEARTS_L6V3_5K_SEEDS.values())
        | set(PRIOR_HEARTS_SPECIALIST_SEEDS)
    )
    items = list(all_named.items())
    for i, (ki, si) in enumerate(items):
        si = int(si)
        assert_v8_seed_allowed(si)
        for bad in forbidden:
            if abs(si - int(bad)) < 500:
                raise ValueError(f"Stage B seed {ki}={si} collides within +-500 of protected seed {bad}!")
        for kj, sj in items[i + 1 :]:
            if abs(si - int(sj)) < 500:
                raise ValueError(f"Stage B seeds {ki}={si} and {kj}={sj} collide within +-500!")
    return all_named


# ---------------------------------------------------------------------------
# Strict Stage B Compositional Holdout Guard (All 24 Suit Permutations)
# ---------------------------------------------------------------------------

def has_nonstandard_card_power(rule: r.TrickRulesV4) -> bool:
    """True iff any suit deviates from ascending 0..12 rank power (e.g., reversed/Euchre/Pinochle)."""
    cp = rule.card_power
    for su in range(4):
        if tuple(int(x) for x in cp[su * 13 : (su + 1) * 13]) != _STANDARD_SUIT_POWER:
            return True
    return False


def is_stage_b_unseen_compositional(rule: r.TrickRulesV4) -> bool:
    """True iff `rule` belongs to Stage B's 3 genuinely unseen compositional holdout families.

    Every rule matching this predicate ALSO satisfies `held_out_r4(rule) == True` (so it had
    exact 0% historical exposure across R1/R2/R3/R4/R6/v8A/v8B/Stage A) AND is strictly
    excluded from Stage B training across all 24 suit permutations.
    """
    rn = rule.normalized()
    has_exact = full_games.has(rn, r.CLAUSE_CONTRACT_EXACT)
    if not has_exact:
        return False
    in_newly_unlocked_envelope = (int(rn.num_players) == 2) or bool(rn.must_overtrump)
    if not in_newly_unlocked_envelope:
        return False
    # Compositional holdout trigger: passing OR nonstandard card power OR trick_parity/set_bonus
    has_pass = int(rn.pass_count) > 0
    nonstd_pow = has_nonstandard_card_power(rn)
    has_par_or_set = any(
        int(c.type) in (r.CLAUSE_TRICK_PARITY, r.CLAUSE_SET_BONUS) for c in rn.clauses
    )
    return bool(has_pass or nonstd_pow or has_par_or_set)


def held_out_stage_b(rule: r.TrickRulesV4) -> bool:
    """True iff `rule` is forbidden from Stage B training (v4 canonical, partner_exact, or Stage B unseen)."""
    rn = rule.normalized()
    if r.is_held_out_v4(rn):
        return True
    if is_partner_exact_any_perm(rn):
        return True
    if is_stage_b_unseen_compositional(rn):
        return True
    return False


def allowed_stage_b_all_suit_perms_uncached(rule: r.TrickRulesV4) -> bool:
    """Uncached reference check: active and passes `held_out_stage_b` across ALL 24 suit permutations."""
    rn = rule.normalized()
    if not scale_games.active(rn):
        return False
    for perm in itertools.permutations(range(4)):
        if held_out_stage_b(rn.permute_suits(perm)):
            return False
    return True


def allowed_stage_b_all_suit_perms(rule: r.TrickRulesV4) -> bool:
    """Strict Stage B allow filter verified across ALL 24 suit permutations, cached by `(repr, guard_version)`."""
    rn = rule.normalized()
    key = (repr(rn), STAGE_B_GUARD_VERSION)
    hit = _ALLOWED_ALL_PERMS_CACHE.get(key)
    if hit is not None:
        return hit
    ok = allowed_stage_b_all_suit_perms_uncached(rn)
    if len(_ALLOWED_ALL_PERMS_CACHE) > 200_000:
        _ALLOWED_ALL_PERMS_CACHE.clear()
    _ALLOWED_ALL_PERMS_CACHE[key] = ok
    return ok


def is_stage_b_unseen_all_suit_perms(rule: r.TrickRulesV4) -> bool:
    """Verify `rule` is active and strictly held out by Stage B's unseen guard under ALL 24 suit perms."""
    rn = rule.normalized()
    if not scale_games.active(rn):
        return False
    for perm in itertools.permutations(range(4)):
        rp = rn.permute_suits(perm)
        if not is_stage_b_unseen_compositional(rp):
            return False
        if not held_out_r4(rp):
            return False
    return True


def is_stage_b_newly_unlocked_all_suit_perms(rule: r.TrickRulesV4) -> bool:
    """Verify `rule` is allowed in Stage B AND was strictly excluded in Stage A (`held_out_r4`)."""
    rn = rule.normalized()
    if not allowed_stage_b_all_suit_perms(rn):
        return False
    for perm in itertools.permutations(range(4)):
        if not held_out_r4(rn.permute_suits(perm)):
            return False
    return True


# ---------------------------------------------------------------------------
# Newly Unlocked Stage B Rule Samplers (Plain Base Forms Only!)
# ---------------------------------------------------------------------------

def _draw_unlocked_two_exact(rng: np.random.Generator) -> r.TrickRulesV4:
    """Plain 2p exact contract (pass=0, standard card_power, no parity/set_bonus, non-Duel)."""
    for _ in range(1000):
        hs = int(rng.choice([7, 8, 9, 10, 11, 12, 13]))
        suit = int(rng.integers(4)) if rng.random() < 0.85 else -1
        clauses = [
            r.ClauseV4(
                type=r.CLAUSE_CONTRACT_EXACT,
                value=float(rng.integers(4, 13)),
                per_trick=float(rng.integers(1, 4)),
                penalty_per_off=float(rng.integers(1, 6)),
            )
        ]
        if rng.random() < 0.35:
            clauses.append(r._sample_last_trick_clause(rng))
        rule = r.TrickRulesV4(
            name="sb_two_exact",
            num_players=2,
            hand_size=hs,
            team_mode=False,
            card_power=tuple(r.STANDARD_POWER),
            trump_suit=suit,
            trump_indicator_card=-2 if (suit >= 0 and 2 * hs < 52 and rng.random() < 0.45) else -1,
            must_trump_if_void=bool(suit >= 0 and rng.integers(2)),
            must_overtrump=bool(suit >= 0 and rng.random() < 0.35),
            trick_val=0.0,
            broken_suit=suit if (suit >= 0 and rng.random() < 0.25) else -1,
            pass_count=0,
            pass_direction=0,
            screw_dealer=False,
            clauses=tuple(clauses),
        ).normalized()
        rule = replace(rule, reward_scale=0.0).normalized()
        if is_stage_b_newly_unlocked_all_suit_perms(rule):
            rule = rule.permute_suits(tuple(map(int, rng.permutation(4))))
            if is_stage_b_newly_unlocked_all_suit_perms(rule):
                return rule
    raise RuntimeError("Failed to sample sb_two_exact rule")


def _draw_unlocked_solo_exact_overtrump(rng: np.random.Generator) -> r.TrickRulesV4:
    """Plain 3p/4p individual exact + mandatory overtrump (pass=0, standard card_power, no parity/set_bonus)."""
    for _ in range(1000):
        np_ = int(rng.choice([4, 3], p=[0.65, 0.35]))
        hs = int(rng.integers(5, 14))
        suit = int(rng.integers(4))
        clauses = [
            r.ClauseV4(
                type=r.CLAUSE_CONTRACT_EXACT,
                value=float(rng.integers(4, 13)),
                per_trick=float(rng.integers(1, 4)),
                penalty_per_off=float(rng.integers(1, 6)),
            )
        ]
        if rng.random() < 0.35:
            clauses.append(r._sample_last_trick_clause(rng))
        rule = r.TrickRulesV4(
            name="sb_solo_exact_overtrump",
            num_players=np_,
            hand_size=hs,
            team_mode=False,
            card_power=tuple(r.STANDARD_POWER),
            trump_suit=suit,
            trump_indicator_card=-2 if (np_ * hs < 52 and rng.random() < 0.40) else -1,
            must_trump_if_void=True,
            must_overtrump=True,
            trick_val=0.0,
            broken_suit=suit if rng.random() < 0.25 else -1,
            pass_count=0,
            pass_direction=0,
            screw_dealer=bool(rng.random() < 0.45),
            clauses=tuple(clauses),
        ).normalized()
        rule = replace(rule, reward_scale=0.0).normalized()
        if is_stage_b_newly_unlocked_all_suit_perms(rule):
            rule = rule.permute_suits(tuple(map(int, rng.permutation(4))))
            if is_stage_b_newly_unlocked_all_suit_perms(rule):
                return rule
    raise RuntimeError("Failed to sample sb_solo_exact_overtrump rule")


def _draw_unlocked_team_exact_overtrump(rng: np.random.Generator) -> r.TrickRulesV4:
    """Plain 4p partnership exact + mandatory overtrump (pass=0, standard card_power, no parity/set_bonus)."""
    for _ in range(1000):
        hs = int(rng.integers(6, 14))
        suit = int(rng.integers(4))
        clauses = [
            r.ClauseV4(
                type=r.CLAUSE_CONTRACT_EXACT,
                value=float(rng.integers(4, 13)),
                per_trick=float(rng.integers(1, 4)),
                penalty_per_off=float(rng.integers(1, 6)),
            )
        ]
        if rng.random() < 0.35:
            clauses.append(r._sample_last_trick_clause(rng))
        rule = r.TrickRulesV4(
            name="sb_team_exact_overtrump",
            num_players=4,
            hand_size=hs,
            team_mode=True,
            card_power=tuple(r.STANDARD_POWER),
            trump_suit=suit,
            trump_indicator_card=-2 if (4 * hs < 52 and rng.random() < 0.40) else -1,
            must_trump_if_void=True,
            must_overtrump=True,
            trick_val=0.0,
            broken_suit=suit if rng.random() < 0.25 else -1,
            pass_count=0,
            pass_direction=0,
            screw_dealer=False,
            clauses=tuple(clauses),
        ).normalized()
        rule = replace(rule, reward_scale=0.0).normalized()
        if is_stage_b_newly_unlocked_all_suit_perms(rule):
            rule = rule.permute_suits(tuple(map(int, rng.permutation(4))))
            if is_stage_b_newly_unlocked_all_suit_perms(rule):
                return rule
    raise RuntimeError("Failed to sample sb_team_exact_overtrump rule")


# ---------------------------------------------------------------------------
# Stage B Training Curriculum Sampler (`stage_b_v1`)
# ---------------------------------------------------------------------------

def sample_stage_b_rules(n_rules: int, seed: int) -> list[r.TrickRulesV4]:
    """Sample `n_rules` strictly validated Stage B rules.

    Target bucket shares:
      -  6.0% 2p no-contract
      -  5.0% 2p min-contract
      -  5.0% NEW plain 2p exact (`sb_two_exact`, total 2p ~16%)
      -  6.0% ordinary 4p team_exact (`must_overtrump=False`, with partner passing)
      -  5.0% NEW plain 4p team exact + overtrump (`sb_team_exact_overtrump`)
      -  6.0% 3p/4p solo exact (`must_overtrump=False`, with passing & screw)
      -  5.0% NEW plain 3p/4p solo exact + overtrump (`sb_solo_exact_overtrump`)
      - 13.0% dedicated moon-eligible + penalty/threshold-bonus (protected!)
      -  8.0% dedicated min-contract + explicit nil-bonus & bag-penalty
      - 25.0% broad R4 common 3p/4p (25% must_overtrump on non-exact trump)
      - 16.0% broad v6 universal grammar (`full_games.sample`)

    EVERY returned rule is verified under `allowed_stage_b_all_suit_perms(rule)` (all 24 suit perms).
    """
    assert_v8_seed_allowed(seed)
    n = int(n_rules)
    rng = np.random.default_rng(int(seed))

    if n < 32:
        n_2p_nc = max(1, n // 12)
        n_2p_min = max(1, n // 12)
        n_2p_ex = max(1, n // 12)
        n_t_ex = max(1, n // 12)
        n_t_exo = max(1, n // 12)
        n_s_ex = max(1, n // 12)
        n_s_exo = max(1, n // 12)
        n_moon = max(1, n // 8)
        n_nil = max(1, n // 12)
        n_v6 = max(1, n // 8)
    else:
        n_2p_nc = int(round(n * 0.06))
        n_2p_min = int(round(n * 0.05))
        n_2p_ex = int(round(n * 0.05))
        n_t_ex = int(round(n * 0.06))
        n_t_exo = int(round(n * 0.05))
        n_s_ex = int(round(n * 0.06))
        n_s_exo = int(round(n * 0.05))
        n_moon = int(round(n * 0.13))
        n_nil = int(round(n * 0.08))
        n_v6 = int(round(n * 0.16))
    n_common = max(0, n - (n_2p_nc + n_2p_min + n_2p_ex + n_t_ex + n_t_exo + n_s_ex + n_s_exo + n_moon + n_nil + n_v6))

    rules: list[r.TrickRulesV4] = []

    while len(rules) < n_2p_nc:
        cand = _draw_2p_no_contract(rng).normalized()
        if allowed_stage_b_all_suit_perms(cand):
            rules.append(cand)

    variants = ("plain", "pass", "last_trick")
    k_2m = 0
    tgt = n_2p_nc + n_2p_min
    while len(rules) < tgt:
        cand = _maybe_enable_overtrump_non_exact(
            _draw_min_contract(rng, 2, variants[k_2m % 3], CURRICULUM_D, force_ten=(k_2m % 5 == 0)),
            rng, prob=0.25,
        ).normalized()
        k_2m += 1
        if allowed_stage_b_all_suit_perms(cand):
            rules.append(cand)

    tgt += n_2p_ex
    while len(rules) < tgt:
        rules.append(_draw_unlocked_two_exact(rng))

    tgt += n_t_ex
    while len(rules) < tgt:
        cand = _draw_ordinary_team_exact(rng).normalized()
        if allowed_stage_b_all_suit_perms(cand):
            rules.append(cand)

    tgt += n_t_exo
    while len(rules) < tgt:
        rules.append(_draw_unlocked_team_exact_overtrump(rng))

    tgt += n_s_ex
    while len(rules) < tgt:
        cand = _draw_solo_exact_non_overtrump(rng).normalized()
        if allowed_stage_b_all_suit_perms(cand):
            rules.append(cand)

    tgt += n_s_exo
    while len(rules) < tgt:
        rules.append(_draw_unlocked_solo_exact_overtrump(rng))

    tgt += n_moon
    while len(rules) < tgt:
        cand = _draw_moon_and_threshold_rule(rng).normalized()
        if allowed_stage_b_all_suit_perms(cand):
            rules.append(cand)

    tgt += n_nil
    while len(rules) < tgt:
        cand = _draw_min_nil_bag_rule(rng).normalized()
        if allowed_stage_b_all_suit_perms(cand):
            rules.append(cand)

    if n_common > 0:
        ov_rng = np.random.default_rng([int(seed), 907])
        shard_cur = 0
        need_c = max(16, int(n_common * 1.25) + 16)
        tgt_c = len(rules) + n_common
        while len(rules) < tgt_c:
            n_3p = min(int(round(need_c * 0.30)), int(need_c * 0.45))
            c_rules, _ = _draw_common_3p4p(need_c, n_3p, int(seed), shard_cur)
            shard_cur += 1
            for rl in c_rules:
                cand = _maybe_enable_overtrump_non_exact(rl, ov_rng, prob=0.25).normalized()
                if allowed_stage_b_all_suit_perms(cand):
                    rules.append(cand)
                    if len(rules) >= tgt_c:
                        break

    while len(rules) < n:
        cand = full_games.sample(rng).normalized()
        if allowed_stage_b_all_suit_perms(cand):
            rules.append(cand)

    rng.shuffle(rules)
    for rl in rules:
        if not allowed_stage_b_all_suit_perms(rl):
            raise AssertionError(f"Stage B holdout leaked into training sample: {rl}")
    return rules


# ---------------------------------------------------------------------------
# Stage B Newly Unlocked & Genuinely Unseen Replacement Evaluation Suites
# ---------------------------------------------------------------------------

def _expand_eval_suite(base_items: list[tuple[r.TrickRulesV4, int, str]]) -> tuple:
    """Expand `(rule, deal_seed, group_name)` list into standard `(rules, seeds, slots, roles, names)` tuple.

    Matches `build_r4_transfer_suite` exactly:
      - `roles == -1` control table
      - 2p: single seats `0, 1`
      - 3p/4p individual: seats `0..np-1`
      - 4p partnership: single seats `0..3` PLUS pair roles `4, 5` (for `0.5*(single + pair)` weighting!)
    """
    rules, seeds, slots, roles, names = [], [], [], [], []
    for sl, (rl, sd, nm) in enumerate(base_items):
        rn = rl.normalized()
        rules.append(rn); seeds.append(sd); slots.append(sl); roles.append(-1); names.append(nm)
        if bool(rn.team_mode) and int(rn.num_players) == 4:
            for ro in (0, 1, 2, 3, 4, 5):
                rules.append(rn); seeds.append(sd); slots.append(sl); roles.append(ro); names.append(nm)
        else:
            for ro in range(int(rn.num_players)):
                rules.append(rn); seeds.append(sd); slots.append(sl); roles.append(ro); names.append(nm)
    return (
        rules,
        np.asarray(seeds, dtype=np.int64),
        np.asarray(slots, dtype=np.int32),
        np.asarray(roles, dtype=np.int32),
        np.asarray(names),
    )


def build_stage_b_unlocked_suite(count: int, seed: int) -> tuple:
    """Build evaluation suite of Stage B's 3 newly unlocked plain families (0% Stage A, practiced in Stage B)."""
    assert_v8_seed_allowed(seed)
    rng = np.random.default_rng(int(seed))
    items: list[tuple[r.TrickRulesV4, int, str]] = []
    for fam, fn in (
        ("unlocked_two_exact", _draw_unlocked_two_exact),
        ("unlocked_solo_exact_overtrump", _draw_unlocked_solo_exact_overtrump),
        ("unlocked_team_exact_overtrump", _draw_unlocked_team_exact_overtrump),
    ):
        for _ in range(int(count)):
            rl = fn(rng)
            assert is_stage_b_newly_unlocked_all_suit_perms(rl)
            sd = int(rng.integers(1, 2**31 - 1))
            items.append((rl, sd, fam))
    return _expand_eval_suite(items)


def _draw_unseen_two_exact_pass_rev(rng: np.random.Generator) -> r.TrickRulesV4:
    """Genuinely unseen Holdout 1: 2p exact + passing AND/OR non-standard card power / parity / set_bonus."""
    for _ in range(1000):
        hs = int(rng.choice([8, 9, 10, 11, 12, 13]))
        suit = int(rng.integers(4))
        mode = int(rng.integers(3))
        # Always include at least one unseen trigger: passing, nonstandard card_power, or parity/set
        k = int(rng.integers(1, min(4, hs))) if mode in (0, 2) else 0
        pdir = 1 if k > 0 else 0
        cp = tuple(r._sample_card_power(rng, 1.0)) if mode in (1, 2) else tuple(r.STANDARD_POWER)
        clauses = [
            r.ClauseV4(
                type=r.CLAUSE_CONTRACT_EXACT,
                value=float(rng.integers(4, 13)),
                per_trick=float(rng.integers(1, 4)),
                penalty_per_off=float(rng.integers(1, 6)),
            )
        ]
        if mode == 1 and not has_nonstandard_card_power(replace(r.HEARTS_V4, card_power=cp)):
            clauses.append(r._sample_parity_clause(rng) if rng.random() < 0.5 else r._sample_set_clause(rng, hs, allow_mult=False))
        elif rng.random() < 0.40:
            clauses.append(r._sample_parity_clause(rng) if rng.random() < 0.5 else r._sample_set_clause(rng, hs, allow_mult=False))
        rule = r.TrickRulesV4(
            name="unseen_two_exact_pass_rev",
            num_players=2,
            hand_size=hs,
            team_mode=False,
            card_power=cp,
            trump_suit=suit,
            trump_indicator_card=-2 if (2 * hs < 52 and rng.random() < 0.40) else -1,
            must_trump_if_void=bool(rng.integers(2)),
            must_overtrump=bool(rng.random() < 0.40),
            trick_val=0.0,
            broken_suit=suit if rng.random() < 0.25 else -1,
            pass_count=k,
            pass_direction=pdir,
            screw_dealer=False,
            clauses=tuple(clauses),
        ).normalized()
        rule = replace(rule, reward_scale=0.0).normalized()
        if is_stage_b_unseen_all_suit_perms(rule) and not r.is_held_out_v4(rule):
            rule = rule.permute_suits(tuple(map(int, rng.permutation(4))))
            if is_stage_b_unseen_all_suit_perms(rule):
                return rule
    raise RuntimeError("Failed to sample unseen_two_exact_pass_rev")


def _draw_unseen_solo_exact_overtrump_pass_rev(rng: np.random.Generator) -> r.TrickRulesV4:
    """Genuinely unseen Holdout 2: 3p/4p solo exact + mandatory overtrump + (passing / nonstd power / parity / set)."""
    for _ in range(1000):
        np_ = int(rng.choice([4, 3], p=[0.65, 0.35]))
        hs = int(rng.integers(6, 14))
        suit = int(rng.integers(4))
        mode = int(rng.integers(3))
        k = int(rng.integers(1, min(4, hs))) if mode in (0, 2) else 0
        pdir = int(rng.choice([1, 3])) if k > 0 else 0
        cp = tuple(r._sample_card_power(rng, 1.0)) if mode in (1, 2) else tuple(r.STANDARD_POWER)
        clauses = [
            r.ClauseV4(
                type=r.CLAUSE_CONTRACT_EXACT,
                value=float(rng.integers(4, 13)),
                per_trick=float(rng.integers(1, 4)),
                penalty_per_off=float(rng.integers(1, 6)),
            )
        ]
        if rng.random() < 0.45 or (k == 0 and tuple(cp[:13]) == _STANDARD_SUIT_POWER):
            clauses.append(r._sample_parity_clause(rng) if rng.random() < 0.5 else r._sample_set_clause(rng, hs, allow_mult=False))
        rule = r.TrickRulesV4(
            name="unseen_solo_exact_overtrump_pass_rev",
            num_players=np_,
            hand_size=hs,
            team_mode=False,
            card_power=cp,
            trump_suit=suit,
            trump_indicator_card=-2 if (np_ * hs < 52 and rng.random() < 0.40) else -1,
            must_trump_if_void=True,
            must_overtrump=True,
            trick_val=0.0,
            broken_suit=suit if rng.random() < 0.25 else -1,
            pass_count=k,
            pass_direction=pdir,
            screw_dealer=bool(rng.random() < 0.55),
            clauses=tuple(clauses),
        ).normalized()
        rule = replace(rule, reward_scale=0.0).normalized()
        if is_stage_b_unseen_all_suit_perms(rule) and not r.is_held_out_v4(rule):
            rule = rule.permute_suits(tuple(map(int, rng.permutation(4))))
            if is_stage_b_unseen_all_suit_perms(rule):
                return rule
    raise RuntimeError("Failed to sample unseen_solo_exact_overtrump_pass_rev")


def _draw_unseen_team_exact_overtrump_partner_pass(rng: np.random.Generator) -> r.TrickRulesV4:
    """Genuinely unseen Holdout 3: 4p team exact + mandatory overtrump + (partner pass / nonstd power / parity / set)."""
    for _ in range(1000):
        hs = int(rng.integers(6, 14))
        suit = int(rng.integers(4))
        mode = int(rng.integers(3))
        k = int(rng.integers(1, min(4, hs))) if mode in (0, 2) else 0
        pdir = 2 if k > 0 else 0  # Across partner pass
        cp = tuple(r._sample_card_power(rng, 1.0)) if mode in (1, 2) else tuple(r.STANDARD_POWER)
        clauses = [
            r.ClauseV4(
                type=r.CLAUSE_CONTRACT_EXACT,
                value=float(rng.integers(4, 13)),
                per_trick=float(rng.integers(1, 4)),
                penalty_per_off=float(rng.integers(1, 6)),
            )
        ]
        if rng.random() < 0.45 or (k == 0 and tuple(cp[:13]) == _STANDARD_SUIT_POWER):
            clauses.append(r._sample_parity_clause(rng) if rng.random() < 0.5 else r._sample_set_clause(rng, hs, allow_mult=False))
        rule = r.TrickRulesV4(
            name="unseen_team_exact_overtrump_partner_pass",
            num_players=4,
            hand_size=hs,
            team_mode=True,
            card_power=cp,
            trump_suit=suit,
            trump_indicator_card=-2 if (4 * hs < 52 and rng.random() < 0.40) else -1,
            must_trump_if_void=True,
            must_overtrump=True,
            trick_val=0.0,
            broken_suit=suit if rng.random() < 0.25 else -1,
            pass_count=k,
            pass_direction=pdir,
            screw_dealer=False,
            clauses=tuple(clauses),
        ).normalized()
        rule = replace(rule, reward_scale=0.0).normalized()
        if is_stage_b_unseen_all_suit_perms(rule) and not r.is_held_out_v4(rule) and not is_partner_exact_any_perm(rule):
            rule = rule.permute_suits(tuple(map(int, rng.permutation(4))))
            if is_stage_b_unseen_all_suit_perms(rule):
                return rule
    raise RuntimeError("Failed to sample unseen_team_exact_overtrump_partner_pass")


def build_stage_b_unseen_suite(count: int, seed: int) -> tuple:
    """Build Stage B's genuinely unseen replacement transfer suite (0% historical & 0% Stage B exposure!)."""
    assert_v8_seed_allowed(seed)
    rng = np.random.default_rng(int(seed))
    items: list[tuple[r.TrickRulesV4, int, str]] = []
    for fam, fn in (
        ("unseen_two_exact_pass_rev", _draw_unseen_two_exact_pass_rev),
        ("unseen_solo_exact_overtrump_pass_rev", _draw_unseen_solo_exact_overtrump_pass_rev),
        ("unseen_team_exact_overtrump_partner_pass", _draw_unseen_team_exact_overtrump_partner_pass),
    ):
        for _ in range(int(count)):
            rl = fn(rng)
            assert is_stage_b_unseen_all_suit_perms(rl)
            sd = int(rng.integers(1, 2**31 - 1))
            items.append((rl, sd, fam))
    return _expand_eval_suite(items)


def summarize_stage_b_exposure(py_rules: list[r.TrickRulesV4]) -> dict[str, Any]:
    """Extended exposure summary distinguishing practiced vs newly unlocked Stage B families."""
    base = summarize_rules_exposure(py_rules)
    n = max(1, len(py_rules))
    n_unl_2p = 0
    n_unl_solo = 0
    n_unl_team = 0
    n_leak = 0
    for rl in py_rules:
        if is_stage_b_unseen_all_suit_perms(rl):
            n_leak += 1
        if full_games.has(rl, r.CLAUSE_CONTRACT_EXACT):
            if int(rl.num_players) == 2:
                n_unl_2p += 1
            elif bool(rl.must_overtrump) and bool(rl.team_mode):
                n_unl_team += 1
            elif bool(rl.must_overtrump) and not bool(rl.team_mode):
                n_unl_solo += 1
    base["fracs"]["unlocked_two_exact"] = round(n_unl_2p / n, 4)
    base["fracs"]["unlocked_solo_exact_overtrump"] = round(n_unl_solo / n, 4)
    base["fracs"]["unlocked_team_exact_overtrump"] = round(n_unl_team / n, 4)
    base["fracs"]["unlocked_total"] = round((n_unl_2p + n_unl_solo + n_unl_team) / n, 4)
    base["fracs"]["newly_unlocked"] = base["fracs"]["unlocked_total"]
    base["fracs"]["unseen_holdout_leak"] = round(n_leak / n, 6)
    return base


summarize_stage_b_rules = summarize_stage_b_exposure


def summarize_stage_b_block_outcomes(
    py_rules: list[r.TrickRulesV4],
    block_out: dict[str, np.ndarray],
    learner_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute Stage B block exposure + realized strategic outcomes (moons, opp moons, high-penalty ordinary hands)."""
    from utt_v8.fast_rl.curriculum_2m import summarize_block_outcomes

    base = summarize_block_outcomes(py_rules, block_out, learner_mask)
    exp_b = summarize_stage_b_exposure(py_rules)
    base["exposure_fracs"] = exp_b["fracs"]
    base["exposure_counts"] = exp_b["counts"]

    pay = block_out["pay"]           # (N, 4)
    moons = block_out["moons"]       # (N, 4)
    np_arr = block_out["num_players"]

    opp_moons = 0
    learner_moon_el_seats = 0
    learner_non_moon_el_seats = 0
    high_pen_non_moon = 0
    for i, rl in enumerate(py_rules):
        if bool(rl.moon_mode) and not bool(rl.team_mode):
            n_p = int(np_arr[i])
            lm = int(learner_mask[i])
            any_moon = bool(moons[i, :n_p].any())
            for s in range(n_p):
                is_l = bool((lm >> s) & 1)
                if is_l:
                    learner_moon_el_seats += 1
                    if not any_moon:
                        learner_non_moon_el_seats += 1
                        if float(pay[i, s]) <= -0.75:
                            high_pen_non_moon += 1
                else:
                    if int(moons[i, s]) > 0:
                        opp_moons += 1

    lm_cnt = int(base["outcomes"]["learner_moons"])
    sa_elig = int(base["outcomes"]["moon_elig_seats"])
    if sa_elig != learner_moon_el_seats:
        raise ValueError(
            f"Moon-eligibility mismatch between Stage A counter ({sa_elig}) and Stage B non-team counter ({learner_moon_el_seats})!"
        )
    if lm_cnt < 0 or lm_cnt > sa_elig:
        raise ValueError(f"Impossible learner_moons={lm_cnt} vs moon_elig_seats={sa_elig}!")
    base["outcomes"]["opp_moons"] = int(opp_moons)
    base["outcomes"]["learner_moon_eligible_seats"] = int(sa_elig)
    base["outcomes"]["learner_moon_rate_per_eligible_seat"] = (
        round(lm_cnt / float(sa_elig), 6) if sa_elig > 0 else None
    )
    base["outcomes"]["high_penalty_non_moon_rate"] = round(high_pen_non_moon / max(1, learner_non_moon_el_seats), 5)
    return base

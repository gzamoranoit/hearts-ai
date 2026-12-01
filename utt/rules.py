"""Parameterized Trick-Taking Rule Grammar, Classic Holdout Presets, and Procedural Sampler.

Every ruleset normalizes signed rewards so:
    sum_c |card_val[c]| + 13 * |trick_val| == 1.0
making value scales comparable across completely different games (avoid-points,
capture-points, mixed positive/negative cards, trump, FFA, 2v2).

Strict Holdout Hygiene:
  Standard Hearts, Omnibus Hearts, Standard Spades, and Standard Whist (under ANY
  of the 4! = 24 suit permutations) are strictly rejected by `is_held_out_rule()`
  so zero-shot evaluations on those real games are 100% leak-free.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np


STANDARD_CARD_POWER: tuple[int, ...] = tuple(c % 13 for c in range(52))


@dataclass(frozen=True)
class TrickRules:
    """Complete rule specification for a 4-player, 52-card, 13-trick game."""

    card_val: tuple[float, ...]  # length 52 signed rewards per captured card
    trick_val: float = 0.0       # signed reward per trick won
    card_power: tuple[int, ...] = STANDARD_CARD_POWER  # 0..12 winning power per card
    trump_suit: int = -1         # -1 = no trump, 0..3 = C/D/S/H
    must_trump_if_void: bool = False
    must_overtrump: bool = False
    broken_suit: int = -1        # -1 = free lead, 0..3 = cannot lead until broken
    first_trick_no_penalty: bool = False
    forced_opening_card: int = -1  # -1 = none, 0..51 = forced Trick-0 lead (Hearts: 0 = 2♣)
    team_mode: bool = False      # False = FFA (4 solo), True = 2v2 (0+2 vs 1+3)
    moon_mode: bool = False      # True = 100% negative sweep / slam flips penalties
    pass_count: int = 0          # 0, 2, or 3 cards passed
    pass_direction: int = 0      # 0=hold, 1=left, 2=across, 3=right
    name: str = "custom"

    def normalized(self) -> TrickRules:
        arr = np.asarray(self.card_val, dtype=np.float64)
        assert arr.shape == (52,)
        scale = float(np.sum(np.abs(arr)) + 13.0 * abs(self.trick_val))
        if scale <= 1e-9:
            return self
        return replace(
            self,
            card_val=tuple(float(x / scale) for x in arr),
            trick_val=float(self.trick_val / scale),
        )

    def with_pass_dir(self, pass_direction: int) -> TrickRules:
        return replace(self, pass_direction=int(pass_direction) & 3)


def _make_hearts_rules(omnibus: bool = False, pass_direction: int = 1) -> TrickRules:
    cv = [0.0] * 52
    for c in range(39, 52):  # Hearts = -1 each
        cv[c] = -1.0
    cv[36] = -13.0           # Q♠ = -13
    if omnibus:
        cv[13 + 9] = 10.0    # J♦ = +10
    return TrickRules(
        card_val=tuple(cv),
        trick_val=0.0,
        trump_suit=-1,
        broken_suit=3,
        first_trick_no_penalty=True,
        forced_opening_card=0,
        team_mode=False,
        moon_mode=True,
        pass_count=3,
        pass_direction=pass_direction,
        name="omnibus_hearts" if omnibus else "hearts",
    ).normalized()


HEARTS_RULES = _make_hearts_rules(omnibus=False, pass_direction=1)
OMNIBUS_HEARTS_RULES = _make_hearts_rules(omnibus=True, pass_direction=1)

SPADES_RULES = TrickRules(
    card_val=tuple([0.0] * 52),
    trick_val=1.0,
    trump_suit=2,  # Spades
    broken_suit=2,
    team_mode=True,
    moon_mode=False,
    pass_count=0,
    pass_direction=0,
    name="spades",
).normalized()

WHIST_RULES = TrickRules(
    card_val=tuple([0.0] * 52),
    trick_val=1.0,
    trump_suit=2,  # fixed/cut trump
    broken_suit=-1,
    team_mode=True,
    moon_mode=False,
    pass_count=0,
    pass_direction=0,
    name="whist",
).normalized()

REVERSE_WHIST_RULES = TrickRules(
    card_val=tuple([0.0] * 52),
    trick_val=-1.0,
    trump_suit=-1,
    broken_suit=-1,
    team_mode=False,
    moon_mode=True,
    pass_count=0,
    pass_direction=0,
    name="reverse_whist_misere",
).normalized()


def is_held_out_rule(rules: TrickRules) -> bool:
    """Return True if `rules` matches any held-out real game up to any of the 24 suit permutations.

    Strictly holds out:
      1. Standard Hearts & Omnibus Hearts point signature (13 equal-neg cards in 1 suit
         + 1 big negative bomb >= 5x that card value in another suit), under ANY suit permutation.
      2. Standard Spades & Whist (2v2 partnership, pure positive trick_val, card_val == 0, trump >= 0).
    """
    cv = np.asarray(rules.card_val, dtype=np.float64).reshape(4, 13)

    # 1. Check Hearts / Omnibus Hearts suit-invariant point signature
    full_neg_suits: list[tuple[int, float]] = []
    for su in range(4):
        neg = cv[su][cv[su] < -1e-6]
        if len(neg) == 13 and float(np.max(neg) - np.min(neg)) < 1e-4:
            full_neg_suits.append((su, float(-np.mean(neg))))

    if len(full_neg_suits) == 1:
        pen_su, unit_val = full_neg_suits[0]
        other_neg = []
        for su in range(4):
            if su == pen_su:
                continue
            for v in cv[su]:
                if v < -1e-6:
                    other_neg.append(-float(v))
        # Reject 1-bomb Hearts/Omnibus-like tables (e.g. 13x1 + 1x13, or 13x1 + 1x6..20)
        if len(other_neg) == 1 and other_neg[0] >= 4.0 * unit_val:
            return True

    # 2. Check Spades / Whist (2v2 pure trick-taking with trump)
    if rules.team_mode and rules.trump_suit >= 0 and rules.trick_val > 1e-6 and np.max(np.abs(cv)) < 1e-6:
        return True

    # 3. Check Reverse Whist / Misere (FFA pure negative trick-taking, no trump, moon_mode)
    if (
        (not rules.team_mode)
        and rules.trump_suit < 0
        and rules.trick_val < -1e-6
        and rules.moon_mode
        and np.max(np.abs(cv)) < 1e-6
    ):
        return True

    return False


def sample_training_rules(
    rng: np.random.Generator,
    *,
    allow_teams: bool = False,
) -> TrickRules:
    """Sample a diverse procedural TrickRules guaranteed NOT to match any held-out real game."""
    for _ in range(64):
        cv = np.zeros((4, 13), dtype=np.float64)
        trick_val = 0.0

        archetype = int(rng.choice(5, p=[0.22, 0.22, 0.20, 0.20, 0.16]))

        if archetype == 0:
            # Suit-based scoring: 1 or 2 suits carry uniform positive or negative points
            # (never paired with a single big bomb in another suit!)
            n_suits = int(rng.choice([1, 2], p=[0.55, 0.45]))
            chosen = rng.choice(4, size=n_suits, replace=False)
            for idx_s, su in enumerate(chosen):
                sign = float(rng.choice([-1.0, 1.0], p=[0.6, 0.4]))
                mag = float(rng.choice([1.0, 2.0, 3.0]))
                cv[su, :] = sign * mag
            # Optionally add a small trick_val too
            if rng.random() < 0.35:
                trick_val = float(rng.choice([-1.0, 1.0])) * float(rng.choice([1.0, 2.0]))

        elif archetype == 1:
            # Rank-based scoring (Briscola / Skat / Pinochle / Tarot flavor: honors & 10s!)
            sign = float(rng.choice([-1.0, 1.0], p=[0.55, 0.45]))
            rank_pattern = int(rng.integers(0, 3))
            if rank_pattern == 0:
                # Classic A=4, 10=3, K=2, Q=1, J=1 across all 4 suits (or 2-3 suits)
                suits_active = rng.choice(4, size=int(rng.choice([2, 3, 4], p=[0.2, 0.2, 0.6])), replace=False)
                for su in suits_active:
                    cv[su, 12] = sign * 4.0  # A
                    cv[su, 8] = sign * 3.0   # 10
                    cv[su, 11] = sign * 2.0  # K
                    cv[su, 10] = sign * 1.0  # Q
                    cv[su, 9] = sign * 1.0   # J
            elif rank_pattern == 1:
                # Top-3 honors (A/K/Q) or J/Q/K/A with randomized weights
                w_ranks = rng.choice([1.0, 2.0, 3.0, 5.0], size=4)
                for su in range(4):
                    for k, rk in enumerate([9, 10, 11, 12]):
                        cv[su, rk] = sign * w_ranks[k]
            else:
                # Low cards positive, high cards negative (or vice versa)
                for su in range(4):
                    cv[su, 0:4] = -sign * 1.0
                    cv[su, 9:13] = sign * 2.0
            if rng.random() < 0.30:
                trick_val = float(rng.choice([-1.0, 1.0])) * float(rng.choice([1.0, 2.0]))

        elif archetype == 2:
            # Multi-bomb / scattered special cards (2..6 big cards across multiple suits)
            n_bombs = int(rng.integers(2, 7))
            cards = rng.choice(52, size=n_bombs, replace=False)
            base_sign = float(rng.choice([-1.0, 1.0], p=[0.65, 0.35]))
            for c in cards:
                s = base_sign if rng.random() < 0.75 else -base_sign
                mag = float(rng.choice([3.0, 5.0, 8.0, 10.0, 12.0]))
                cv[c // 13, c % 13] = s * mag
            # Optionally add a secondary 1-suit or 2-suit low-point layer
            # (1-suit + 2+ bombs is strictly non-Hearts/Omnibus and bridges the boundary smoothly!)
            r_layer = rng.random()
            if r_layer < 0.30:
                s_extra = rng.choice(4, size=2, replace=False)
                for su in s_extra:
                    cv[su, :] += base_sign * 1.0
            elif r_layer < 0.55:
                su_ex = int(rng.integers(0, 4))
                cv[su_ex, :] += base_sign * 1.0

        elif archetype == 3:
            # Pure trick counting (Capture-Tricks or Avoid-Tricks / Misere)
            trick_val = float(rng.choice([-1.0, 1.0], p=[0.5, 0.5]))

        else:
            # Mixed suit + multi-rank hybrid (rich tactical tension: capture one suit, dodge bombs)
            s_good, s_bad = rng.choice(4, size=2, replace=False)
            cv[s_good, :] = 1.0
            cv[s_bad, :] = -1.0
            # Add 2-4 special rank bonuses/penalties
            for rk in rng.choice(range(6, 13), size=int(rng.integers(1, 3)), replace=False):
                su_b = int(rng.integers(0, 4))
                cv[su_b, rk] += float(rng.choice([-6.0, -4.0, 4.0, 6.0]))

        # Randomize structural trick-taking mechanics
        team_mode = bool(allow_teams and rng.random() < 0.30)
        trump_suit = -1 if rng.random() < 0.50 else int(rng.integers(0, 4))
        must_trump = bool(trump_suit >= 0 and rng.random() < 0.35)
        must_overtrump = bool(must_trump and rng.random() < 0.45)

        has_neg_cards = bool(np.any(cv < -1e-6))
        # Broken suit restriction (~35% chance: pick a penalty suit, trump suit, or random suit)
        broken_suit = -1
        if rng.random() < 0.35:
            neg_suits = [su for su in range(4) if np.any(cv[su] < -1e-6)]
            if neg_suits and rng.random() < 0.65:
                broken_suit = int(rng.choice(neg_suits))
            elif trump_suit >= 0 and rng.random() < 0.7:
                broken_suit = trump_suit
            else:
                broken_suit = int(rng.integers(0, 4))

        first_trick_no_pen = bool(has_neg_cards and rng.random() < 0.40)
        forced_open = int(rng.integers(0, 52)) if rng.random() < 0.25 else -1
        moon_mode = bool(
            (not team_mode)
            and (has_neg_cards or trick_val < -1e-6)
            and rng.random() < 0.45
        )

        # Occasionally sample non-standard rank power orderings (Skat 10>K, Briscola 3>K, reverse, random!)
        cp_arr = np.tile(np.arange(13, dtype=np.int64), (4, 1))
        p_roll = rng.random()
        if p_roll < 0.10:
            # Reverse ranking (2 highest, A lowest)
            cp_arr = 12 - cp_arr
        elif p_roll < 0.20:
            # Random shared rank permutation (e.g. 7 highest!)
            perm_r = rng.permutation(13)
            cp_arr = np.tile(perm_r, (4, 1))
        elif p_roll < 0.28 and trump_suit >= 0:
            # Belote-like: trump suit has a different rank power ordering than side suits!
            cp_arr[trump_suit] = rng.permutation(13)

        pass_count = int(rng.choice([0, 2, 3], p=[0.50, 0.20, 0.30]))
        pass_dir = 0 if pass_count == 0 else int(rng.choice([0, 1, 2, 3], p=[0.20, 0.30, 0.20, 0.30]))

        cand = TrickRules(
            card_val=tuple(float(x) for x in cv.reshape(52)),
            trick_val=float(trick_val),
            card_power=tuple(int(x) for x in cp_arr.reshape(52)),
            trump_suit=trump_suit,
            must_trump_if_void=must_trump,
            must_overtrump=must_overtrump,
            broken_suit=broken_suit,
            first_trick_no_penalty=first_trick_no_pen,
            forced_opening_card=forced_open,
            team_mode=team_mode,
            moon_mode=moon_mode,
            pass_count=pass_count,
            pass_direction=pass_dir,
            name=f"proc_a{archetype}",
        ).normalized()

        if not is_held_out_rule(cand):
            return cand

    raise RuntimeError("Failed to sample non-held-out TrickRules after 64 attempts")

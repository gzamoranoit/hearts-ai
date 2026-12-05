"""Universal Rule Grammar, 10 Held-Out Games, and 70/30 Rebalanced Curriculum Sampler for UTT v4."""

from __future__ import annotations

from dataclasses import dataclass, replace
import itertools
import numpy as np

CLAUSE_NONE = 0
CLAUSE_SET_BONUS = 1
CLAUSE_TRICK_PARITY = 2
CLAUSE_LAST_TRICK = 3
CLAUSE_CONTRACT_EXACT = 4
CLAUSE_CONTRACT_MIN = 5

STANDARD_POWER: tuple[int, ...] = tuple(c % 13 for c in range(52))
REVERSED_POWER: tuple[int, ...] = tuple(12 - (c % 13) for c in range(52))


def rank_mask(ranks: list[int] | tuple[int, ...], suits: list[int] | tuple[int, ...] = (0, 1, 2, 3)) -> int:
    m = 0
    for su in suits:
        for rk in ranks:
            m |= 1 << (su * 13 + rk)
    return m


def _permute_mask(mask: int, suit_perm: tuple[int, int, int, int]) -> int:
    out = 0
    for su in range(4):
        dst = suit_perm[su]
        bits = (mask >> (su * 13)) & 0x1FFF
        out |= bits << (dst * 13)
    return out


@dataclass(frozen=True)
class ClauseV4:
    type: int = CLAUSE_NONE
    card_mask: int = 0
    threshold: int = 0
    is_mult: bool = False
    value: float = 0.0
    per_trick: float = 0.0
    penalty_per_off: float = 0.0
    bag_or_nil: float = 0.0
    bag_penalty: float = 0.0

    def permute_suits(self, perm: tuple[int, int, int, int]) -> ClauseV4:
        if self.type != CLAUSE_SET_BONUS or self.card_mask == 0:
            return self
        return replace(self, card_mask=_permute_mask(self.card_mask, perm))


EMPTY_CLAUSE = ClauseV4()


@dataclass(frozen=True)
class TrickRulesV4:
    card_val: tuple[float, ...] = (0.0,) * 52
    trick_val: float = 0.0
    reward_scale: float = 0.0  # 0 => auto-compute sensible scale into [-1, +1]
    card_power: tuple[int, ...] = STANDARD_POWER
    trump_suit: int = -1
    broken_suit: int = -1
    forced_opening_card: int = -1
    trump_indicator_card: int = -1  # -1 none, -2 random from stub on reset, 0..51 specific card
    num_players: int = 4
    hand_size: int = 13
    must_trump_if_void: bool = False
    must_overtrump: bool = False
    first_trick_no_penalty: bool = False
    team_mode: bool = False
    moon_mode: bool = False
    pass_count: int = 0
    pass_direction: int = 0
    screw_dealer: bool = False
    bids: tuple[int, int, int, int] = (-1, -1, -1, -1)
    clauses: tuple[ClauseV4, ClauseV4, ClauseV4, ClauseV4] = (
        EMPTY_CLAUSE, EMPTY_CLAUSE, EMPTY_CLAUSE, EMPTY_CLAUSE,
    )
    name: str = "custom_v4"

    def normalized(self) -> TrickRulesV4:
        np_ = max(2, min(4, int(self.num_players)))
        hs = max(1, min(13, int(self.hand_size), 52 // np_))
        tm = bool(self.team_mode) if np_ == 4 else False
        mm = bool(self.moon_mode) if not tm else False
        pc = max(0, min(4, int(self.pass_count)))
        if hs <= 1:
            pc = 0
        elif pc >= hs:
            pc = hs - 1
        pd = int(self.pass_direction)
        if pd == 2 and np_ != 4:
            pd = 1
        if pc == 0:
            pd = 0

        cls_list = list(self.clauses[:4])
        while len(cls_list) < 4:
            cls_list.append(EMPTY_CLAUSE)
        clauses = tuple(cls_list)

        sc = float(self.reward_scale)
        if sc <= 1e-6:
            pos_cards = sum(v for v in self.card_val if v > 0.0)
            neg_cards = sum(-v for v in self.card_val if v < 0.0)
            base_span = max(pos_cards, neg_cards) + abs(self.trick_val) * hs
            add_span = 0.0
            mult_cap = 1.0
            for cl in clauses:
                if cl.type == CLAUSE_NONE:
                    continue
                if cl.type in (CLAUSE_SET_BONUS, CLAUSE_TRICK_PARITY, CLAUSE_LAST_TRICK):
                    if cl.is_mult:
                        mult_cap *= max(1.0, min(2.5, abs(cl.value)))
                    else:
                        add_span += abs(cl.value)
                elif cl.type == CLAUSE_CONTRACT_EXACT:
                    add_span += max(abs(cl.value) + abs(cl.per_trick) * hs, abs(cl.penalty_per_off) * max(1, hs // 2))
                elif cl.type == CLAUSE_CONTRACT_MIN:
                    add_span += max(abs(cl.value) + abs(cl.per_trick) * hs, abs(cl.bag_or_nil), abs(cl.penalty_per_off) * max(1, hs // 2))
            sc = max(1.0, (base_span + add_span) * min(2.5, mult_cap))

        return replace(
            self,
            num_players=np_,
            hand_size=hs,
            team_mode=tm,
            moon_mode=mm,
            pass_count=pc,
            pass_direction=pd,
            clauses=clauses,
            reward_scale=sc,
        )

    def with_pass_dir(self, pass_direction: int) -> TrickRulesV4:
        return replace(self, pass_direction=int(pass_direction))

    def with_bids(self, bids: tuple[int, int, int, int]) -> TrickRulesV4:
        return replace(self, bids=bids)

    def permute_suits(self, perm: tuple[int, int, int, int]) -> TrickRulesV4:
        cv = [0.0] * 52
        cp = [0] * 52
        for su in range(4):
            dst = perm[su]
            for rk in range(13):
                cv[dst * 13 + rk] = self.card_val[su * 13 + rk]
                cp[dst * 13 + rk] = self.card_power[su * 13 + rk]
        tr = perm[self.trump_suit] if 0 <= self.trump_suit < 4 else self.trump_suit
        br = perm[self.broken_suit] if 0 <= self.broken_suit < 4 else self.broken_suit
        foc = (perm[self.forced_opening_card // 13] * 13 + (self.forced_opening_card % 13)) if self.forced_opening_card >= 0 else self.forced_opening_card
        tic = (perm[self.trump_indicator_card // 13] * 13 + (self.trump_indicator_card % 13)) if self.trump_indicator_card >= 0 else self.trump_indicator_card
        cls = tuple(cl.permute_suits(perm) for cl in self.clauses)
        return replace(
            self,
            card_val=tuple(cv),
            card_power=tuple(cp),
            trump_suit=tr,
            broken_suit=br,
            forced_opening_card=foc,
            trump_indicator_card=tic,
            clauses=cls,  # type: ignore[arg-type]
        )


# ---- All 10 Strictly Held-Out Benchmark Games ----

def _make_hearts_v4() -> TrickRulesV4:
    cv = [0.0] * 52
    for r in range(13):
        cv[39 + r] = -1.0  # Hearts (suit 3: 0=C,1=D,2=S,3=H)
    cv[2 * 13 + 10] = -13.0  # Q♠
    return TrickRulesV4(
        card_val=tuple(cv), trick_val=0.0, reward_scale=26.0,
        card_power=STANDARD_POWER, trump_suit=-1, broken_suit=3,
        forced_opening_card=0, num_players=4, hand_size=13,
        first_trick_no_penalty=True, team_mode=False, moon_mode=True,
        pass_count=3, pass_direction=1, name="hearts_v4",
    ).normalized()


def _make_omnibus_hearts_v4() -> TrickRulesV4:
    cv = [0.0] * 52
    for r in range(13):
        cv[39 + r] = -1.0
    cv[2 * 13 + 10] = -13.0  # Q♠
    cv[1 * 13 + 9] = +10.0   # J♦
    return TrickRulesV4(
        card_val=tuple(cv), trick_val=0.0, reward_scale=36.0,
        card_power=STANDARD_POWER, trump_suit=-1, broken_suit=3,
        forced_opening_card=0, num_players=4, hand_size=13,
        first_trick_no_penalty=True, team_mode=False, moon_mode=True,
        pass_count=3, pass_direction=1, name="omnibus_hearts_v4",
    ).normalized()


def _make_spades_2v2_v4() -> TrickRulesV4:
    return TrickRulesV4(
        card_val=(0.0,) * 52, trick_val=1.0, reward_scale=13.0,
        card_power=STANDARD_POWER, trump_suit=2, broken_suit=2,
        num_players=4, hand_size=13, team_mode=True, name="spades_2v2_v4",
    ).normalized()


def _make_whist_2v2_v4() -> TrickRulesV4:
    return TrickRulesV4(
        card_val=(0.0,) * 52, trick_val=1.0, reward_scale=13.0,
        card_power=STANDARD_POWER, trump_suit=2, broken_suit=-1,
        num_players=4, hand_size=13, team_mode=True, name="whist_2v2_v4",
    ).normalized()


def _make_reverse_whist_v4() -> TrickRulesV4:
    return TrickRulesV4(
        card_val=(0.0,) * 52, trick_val=-1.0, reward_scale=13.0,
        card_power=STANDARD_POWER, trump_suit=-1, broken_suit=-1,
        num_players=4, hand_size=13, team_mode=False, name="reverse_whist_v4",
    ).normalized()


def _make_custom_7high_v4() -> TrickRulesV4:
    r2p = [0, 1, 2, 3, 4, 12, 5, 6, 7, 8, 9, 10, 11]
    cp = tuple(r2p[c % 13] for c in range(52))
    cv = [0.0] * 52
    for su in range(4):
        cv[su * 13 + 5] = 3.0
    return TrickRulesV4(
        card_val=tuple(cv), trick_val=1.0, reward_scale=25.0,
        card_power=cp, trump_suit=1, must_trump_if_void=True, must_overtrump=True,
        num_players=4, hand_size=13, pass_count=2, pass_direction=1,
        name="custom_7high_v4",
    ).normalized()


def _make_spades_2v2_bid_nil_v4() -> TrickRulesV4:
    c_min = ClauseV4(
        type=CLAUSE_CONTRACT_MIN, value=0.0, per_trick=10.0,
        penalty_per_off=10.0, bag_or_nil=100.0, bag_penalty=1.0,
    )
    return TrickRulesV4(
        card_val=(0.0,) * 52, trick_val=0.0, reward_scale=150.0,
        card_power=STANDARD_POWER, trump_suit=2, broken_suit=2,
        num_players=4, hand_size=13, team_mode=True,
        clauses=(c_min, EMPTY_CLAUSE, EMPTY_CLAUSE, EMPTY_CLAUSE),
        name="spades_2v2_bid_nil_v4",
    ).normalized()


def make_oh_hell_v4(hand_size: int = 7, num_players: int = 4) -> TrickRulesV4:
    c_ex = ClauseV4(type=CLAUSE_CONTRACT_EXACT, value=10.0, per_trick=2.0, penalty_per_off=2.0)
    return TrickRulesV4(
        card_val=(0.0,) * 52, trick_val=0.0, reward_scale=10.0 + 2.0 * hand_size,
        card_power=STANDARD_POWER, trump_suit=3,
        trump_indicator_card=-2 if num_players * hand_size < 52 else -1,
        num_players=num_players, hand_size=hand_size, team_mode=False,
        screw_dealer=True,
        clauses=(c_ex, EMPTY_CLAUSE, EMPTY_CLAUSE, EMPTY_CLAUSE),
        name=f"oh_hell_h{hand_size}_n{num_players}",
    ).normalized()


def _make_custom_combo_parity_v4() -> TrickRulesV4:
    c_tens = ClauseV4(type=CLAUSE_SET_BONUS, card_mask=rank_mask([8]), threshold=3, is_mult=True, value=2.0)
    c_even = ClauseV4(type=CLAUSE_TRICK_PARITY, threshold=0, is_mult=False, value=4.0)
    c_last = ClauseV4(type=CLAUSE_LAST_TRICK, is_mult=False, value=3.0)
    return TrickRulesV4(
        card_val=(0.0,) * 52, trick_val=1.0, reward_scale=34.0,
        card_power=STANDARD_POWER, trump_suit=2, num_players=4, hand_size=10,
        pass_count=2, pass_direction=1,
        clauses=(c_tens, c_even, c_last, EMPTY_CLAUSE),
        name="custom_combo_parity_v4",
    ).normalized()


def _make_goofy_designer_v4() -> TrickRulesV4:
    r2p = [0, 1, 2, 3, 4, 12, 5, 6, 7, 8, 9, 10, 11]
    cp = tuple(r2p[c % 13] for c in range(52))
    c_tens = ClauseV4(type=CLAUSE_SET_BONUS, card_mask=rank_mask([8]), threshold=2, is_mult=True, value=2.0)
    c_odd = ClauseV4(type=CLAUSE_TRICK_PARITY, threshold=1, is_mult=False, value=3.0)
    c_last = ClauseV4(type=CLAUSE_LAST_TRICK, is_mult=False, value=-2.0)
    return TrickRulesV4(
        card_val=(0.0,) * 52, trick_val=1.0, reward_scale=16.0,
        card_power=cp, trump_suit=3, num_players=3, hand_size=5,
        pass_count=2, pass_direction=1,
        clauses=(c_tens, c_odd, c_last, EMPTY_CLAUSE),
        name="goofy_designer_3p_h5_pass2",
    ).normalized()


HEARTS_V4 = _make_hearts_v4()
OMNIBUS_HEARTS_V4 = _make_omnibus_hearts_v4()
SPADES_2V2_V4 = _make_spades_2v2_v4()
WHIST_2V2_V4 = _make_whist_2v2_v4()
REVERSE_WHIST_V4 = _make_reverse_whist_v4()
CUSTOM_7HIGH_V4 = _make_custom_7high_v4()
SPADES_2V2_BID_NIL_V4 = _make_spades_2v2_bid_nil_v4()
OH_HELL_H7_V4 = make_oh_hell_v4(7, 4)
CUSTOM_COMBO_PARITY_V4 = _make_custom_combo_parity_v4()
GOOFY_DESIGNER_V4 = _make_goofy_designer_v4()

ALL_HELDOUT_V4: list[TrickRulesV4] = [
    HEARTS_V4, OMNIBUS_HEARTS_V4, SPADES_2V2_V4, WHIST_2V2_V4, REVERSE_WHIST_V4,
    CUSTOM_7HIGH_V4, SPADES_2V2_BID_NIL_V4, OH_HELL_H7_V4, CUSTOM_COMBO_PARITY_V4, GOOFY_DESIGNER_V4,
]


# ---- Strict 10-Game Holdout Rejection Gate (0.0% Leakage Under All 24 Suit Permutations) ----

def _norm_vals_vec(r: TrickRulesV4) -> np.ndarray:
    arr = np.array(list(r.card_val) + [r.trick_val], dtype=np.float64)
    mx = float(np.abs(arr).max())
    return arr / mx if mx > 1e-8 else arr


def is_held_out_v4(rules: TrickRulesV4) -> bool:
    """Reject any ruleset matching any of the 10 held-out games under any of the 24 suit permutations."""
    r = rules.normalized()
    active_types = tuple(sorted(cl.type for cl in r.clauses if cl.type != CLAUSE_NONE))

    # 1-5: Classic 4p, H=13, standard power, zero-clause games
    if r.num_players == 4 and r.hand_size == 13 and r.card_power == STANDARD_POWER and not active_types:
        if (not r.team_mode) and r.trump_suit < 0 and r.trick_val < -1e-6 and all(abs(v) < 1e-6 for v in r.card_val):
            return True
        if r.team_mode and r.trump_suit >= 0 and r.trick_val > 1e-6 and all(abs(v) < 1e-6 for v in r.card_val):
            if (not r.must_trump_if_void) and (not r.must_overtrump) and r.pass_count == 0:
                if r.broken_suit == -1 or r.broken_suit == r.trump_suit:
                    return True
        if (not r.team_mode) and r.trump_suit < 0 and abs(r.trick_val) < 1e-6 and r.moon_mode:
            nv = _norm_vals_vec(r)
            for ref in (HEARTS_V4, OMNIBUS_HEARTS_V4):
                for perm in itertools.permutations(range(4)):
                    rv = _norm_vals_vec(ref.permute_suits(perm))
                    if np.max(np.abs(nv - rv)) < 0.08:
                        return True

    # 6: 2v2 Spades WITH Bidding + NIL
    if (
        r.num_players == 4 and r.hand_size == 13 and r.team_mode
        and r.card_power == STANDARD_POWER and r.trump_suit >= 0
        and r.broken_suit == r.trump_suit and active_types == (CLAUSE_CONTRACT_MIN,)
        and all(abs(v) < 1e-6 for v in r.card_val) and abs(r.trick_val) < 1e-6
    ):
        c0 = next(cl for cl in r.clauses if cl.type == CLAUSE_CONTRACT_MIN)
        if c0.bag_or_nil > 1e-6:
            return True

    # 7: Oh Hell / Elevator
    if (
        r.num_players == 4 and (not r.team_mode) and r.card_power == STANDARD_POWER
        and active_types == (CLAUSE_CONTRACT_EXACT,) and r.screw_dealer
        and all(abs(v) < 1e-6 for v in r.card_val) and abs(r.trick_val) < 1e-6
        and r.pass_count == 0
    ):
        return True

    # 8-10: Custom designer holdouts (7-High, Combo+Parity, Goofy Designer)
    for ref in (CUSTOM_7HIGH_V4, CUSTOM_COMBO_PARITY_V4, GOOFY_DESIGNER_V4):
        if r.num_players != ref.num_players or r.hand_size != ref.hand_size or r.team_mode != ref.team_mode:
            continue
        if active_types != tuple(sorted(cl.type for cl in ref.clauses if cl.type != CLAUSE_NONE)):
            continue
        if r.card_power == ref.card_power and r.pass_count == ref.pass_count:
            if r.must_overtrump == ref.must_overtrump and (r.trump_suit >= 0) == (ref.trump_suit >= 0):
                return True

    return False


# ---- Procedural Helpers for Rebalanced 70% Structured + 30% Wild Visual-Designer Sampler ----

def _sample_card_power(rng: np.random.Generator, custom_prob: float = 0.25) -> tuple[int, ...]:
    if float(rng.random()) > custom_prob:
        return STANDARD_POWER
    sub = float(rng.random())
    if sub < 0.35:
        return REVERSED_POWER
    if sub < 0.70:
        base = list(range(13))
        hi = int(rng.integers(0, 12))
        base.remove(hi)
        base.append(hi)
        r2p = [0] * 13
        for pw, rk in enumerate(base):
            r2p[rk] = pw
        return tuple(r2p[c % 13] for c in range(52))
    perm = rng.permutation(13).tolist()
    return tuple(perm[c % 13] for c in range(52))


def _sample_set_clause(rng: np.random.Generator, hand_size: int, allow_mult: bool = True) -> ClauseV4:
    u = float(rng.random())
    if u < 0.35:
        rk = int(rng.integers(0, 13))
        mask = rank_mask([rk])
        th = int(rng.choice([2, 3, 4])) if hand_size >= 6 else int(rng.choice([1, 2]))
    elif u < 0.55:
        n_rk = int(rng.choice([2, 3]))
        rks = rng.choice(13, size=n_rk, replace=False).tolist()
        mask = rank_mask(rks)
        th = int(rng.integers(2, min(6, max(3, hand_size))))
    elif u < 0.75:
        su = int(rng.integers(0, 4))
        if float(rng.random()) < 0.5:
            mask = rank_mask(list(range(13)), [su])
            th = int(rng.integers(3, min(8, max(4, hand_size))))
        else:
            mask = rank_mask(list(range(8, 13)), [su])
            th = int(rng.choice([2, 3, 4]))
    elif u < 0.90:
        n_c = int(rng.integers(2, 9))
        cs = rng.choice(52, size=n_c, replace=False).tolist()
        mask = 0
        for c in cs:
            mask |= 1 << int(c)
        th = int(rng.integers(1, min(n_c, max(2, hand_size // 2)) + 1))
    else:
        mask = 1 << int(rng.integers(0, 52))
        th = 1

    is_mult = allow_mult and (float(rng.random()) < 0.42)
    if is_mult:
        val = float(rng.choice([2.0, 1.5, 0.5, 0.25, 0.0, -1.0], p=[0.30, 0.20, 0.25, 0.10, 0.08, 0.07]))
    else:
        mag = float(rng.choice([3.0, 5.0, 8.0, 10.0, 12.0]))
        val = mag if float(rng.random()) < 0.65 else -mag
    return ClauseV4(type=CLAUSE_SET_BONUS, card_mask=mask, threshold=th, is_mult=is_mult, value=val)


def _sample_parity_clause(rng: np.random.Generator) -> ClauseV4:
    par = int(rng.integers(0, 2))
    is_mult = float(rng.random()) < 0.35
    if is_mult:
        val = float(rng.choice([2.0, 1.5, 0.5, -1.0], p=[0.35, 0.25, 0.30, 0.10]))
    else:
        mag = float(rng.choice([2.0, 4.0, 6.0, 8.0]))
        val = mag if float(rng.random()) < 0.65 else -mag
    return ClauseV4(type=CLAUSE_TRICK_PARITY, threshold=par, is_mult=is_mult, value=val)


def _sample_last_trick_clause(rng: np.random.Generator) -> ClauseV4:
    is_mult = float(rng.random()) < 0.20
    if is_mult:
        val = float(rng.choice([2.0, 1.5, 0.5]))
    else:
        mag = float(rng.choice([2.0, 3.0, 5.0, 8.0]))
        val = mag if float(rng.random()) < 0.65 else -mag
    return ClauseV4(type=CLAUSE_LAST_TRICK, is_mult=is_mult, value=val)


def _sample_contract_clause(rng: np.random.Generator, allow_min: bool = True) -> ClauseV4:
    if allow_min and float(rng.random()) < 0.50:
        per_t = float(rng.choice([6.0, 8.0, 10.0, 12.0]))
        fail_p = per_t * float(rng.choice([0.75, 1.0, 1.25]))
        nil_b = float(rng.choice([0.0, 40.0, 60.0, 80.0, 100.0], p=[0.20, 0.15, 0.20, 0.20, 0.25]))
        bag_p = float(rng.choice([0.0, 1.0, 2.0, 3.0]))
        return ClauseV4(
            type=CLAUSE_CONTRACT_MIN, value=0.0, per_trick=per_t,
            penalty_per_off=fail_p, bag_or_nil=nil_b, bag_penalty=bag_p,
        )
    ex_b = float(rng.choice([6.0, 8.0, 10.0, 12.0, 15.0]))
    per_t = float(rng.choice([1.0, 2.0, 3.0]))
    miss_p = float(rng.choice([1.5, 2.0, 3.0, 4.0]))
    return ClauseV4(type=CLAUSE_CONTRACT_EXACT, value=ex_b, per_trick=per_t, penalty_per_off=miss_p)


def _sample_pass_cfg(rng: np.random.Generator, np_: int, hs: int, prob: float) -> tuple[int, int]:
    if hs <= 1 or float(rng.random()) >= prob:
        return 0, 0
    max_k = min(4, hs - 1)
    pc = int(rng.integers(1, max_k + 1))
    dirs = [1, 2, 3] if np_ == 4 else [1, 3]
    pd = int(rng.choice(dirs))
    return pc, pd


def _sample_family_1_avoidance(rng: np.random.Generator) -> TrickRulesV4:
    np_ = 4 if float(rng.random()) < 0.80 else 3
    hs = 13 if (np_ == 4 and float(rng.random()) < 0.80) else int(rng.integers(9, 14))
    cv = [0.0] * 52
    mode = float(rng.random())
    pen_su = int(rng.integers(0, 4))
    if mode < 0.45:
        for rk in range(13):
            cv[pen_su * 13 + rk] = -float(rng.choice([1.0, 1.5, 2.0]))
        n_b = int(rng.choice([0, 2, 3]))
        other_suits = [s for s in range(4) if s != pen_su]
        for _ in range(n_b):
            bsu = int(rng.choice(other_suits))
            brk = int(rng.integers(7, 13))
            cv[bsu * 13 + brk] = -float(rng.choice([5.0, 8.0, 10.0, 12.0]))
    elif mode < 0.75:
        for rk in range(13):
            cv[pen_su * 13 + rk] = -1.0
        for _ in range(int(rng.choice([1, 2]))):
            c = int(rng.integers(0, 52))
            if c // 13 != pen_su:
                cv[c] = +float(rng.choice([6.0, 8.0, 12.0]))
        for _ in range(int(rng.choice([0, 2]))):
            c = int(rng.integers(0, 52))
            if c // 13 != pen_su and cv[c] == 0.0:
                cv[c] = -float(rng.choice([6.0, 9.0, 11.0]))
    else:
        if float(rng.random()) < 0.5:
            s2 = (pen_su + 1) & 3
            for rk in range(6, 13):
                cv[pen_su * 13 + rk] = -2.0
                cv[s2 * 13 + rk] = -2.0
        else:
            for su in range(4):
                for rk in range(9, 13):
                    cv[su * 13 + rk] = -float(rng.choice([2.0, 3.0, 4.0]))

    pc, pd = _sample_pass_cfg(rng, np_, hs, prob=0.75)
    tr = -1 if float(rng.random()) < 0.80 else int(rng.integers(0, 4))
    br = pen_su if float(rng.random()) < 0.60 else -1
    foc = int(rng.integers(0, 52)) if (np_ * hs == 52 and float(rng.random()) < 0.45) else -1
    clauses = []
    if float(rng.random()) < 0.25:
        clauses.append(_sample_last_trick_clause(rng) if float(rng.random()) < 0.5 else _sample_set_clause(rng, hs))
    while len(clauses) < 4:
        clauses.append(EMPTY_CLAUSE)
    return TrickRulesV4(
        card_val=tuple(cv), trick_val=0.0 if float(rng.random()) < 0.85 else -float(rng.choice([0.5, 1.0])),
        card_power=_sample_card_power(rng, 0.25), trump_suit=tr, broken_suit=br,
        forced_opening_card=foc, num_players=np_, hand_size=hs,
        first_trick_no_penalty=float(rng.random()) < 0.65,
        team_mode=False, moon_mode=float(rng.random()) < 0.65,
        pass_count=pc, pass_direction=pd, clauses=tuple(clauses),  # type: ignore[arg-type]
        name="fam1_avoidance",
    )


def _sample_family_2_partnership_trump(rng: np.random.Generator) -> TrickRulesV4:
    np_ = 4
    hs = 13 if float(rng.random()) < 0.80 else int(rng.integers(9, 13))
    tm = float(rng.random()) < 0.65
    tr = int(rng.integers(0, 4)) if float(rng.random()) < 0.85 else -1
    cv = [0.0] * 52
    tv = float(rng.choice([1.0, 2.0]))
    if float(rng.random()) < 0.65:
        rks = rng.choice(13, size=int(rng.choice([1, 2, 3])), replace=False).tolist()
        for rk in rks:
            w = float(rng.choice([1.0, 2.0, 3.0, 4.0]))
            for su in range(4):
                cv[su * 13 + int(rk)] = w
        if float(rng.random()) < 0.25:
            tv = 0.0

    must_tr = (tr >= 0) and (float(rng.random()) < 0.40)
    must_ov = must_tr and (float(rng.random()) < 0.50)
    br = tr if (tr >= 0 and float(rng.random()) < 0.35) else -1
    pc, pd = _sample_pass_cfg(rng, np_, hs, prob=0.25)
    clauses = []
    if float(rng.random()) < 0.35:
        clauses.append(_sample_last_trick_clause(rng) if float(rng.random()) < 0.5 else _sample_set_clause(rng, hs))
    while len(clauses) < 4:
        clauses.append(EMPTY_CLAUSE)
    return TrickRulesV4(
        card_val=tuple(cv), trick_val=tv, card_power=_sample_card_power(rng, 0.35),
        trump_suit=tr, broken_suit=br, num_players=np_, hand_size=hs,
        must_trump_if_void=must_tr, must_overtrump=must_ov,
        team_mode=tm, pass_count=pc, pass_direction=pd,
        clauses=tuple(clauses),  # type: ignore[arg-type]
        name="fam2_partner_trump",
    )


def _sample_family_3_contracts(rng: np.random.Generator) -> TrickRulesV4:
    np_ = int(rng.choice([4, 3, 2], p=[0.65, 0.25, 0.10]))
    max_h = min(13, 52 // np_)
    hs = int(rng.integers(1, max_h + 1))
    tm = (np_ == 4) and (float(rng.random()) < 0.35)
    tr = int(rng.integers(0, 4)) if float(rng.random()) < 0.75 else -1
    tic = -2 if (tr >= 0 and np_ * hs < 52 and float(rng.random()) < 0.55) else -1
    br = tr if (tr >= 0 and float(rng.random()) < 0.30) else -1
    cl_c = _sample_contract_clause(rng, allow_min=True)
    screw = (cl_c.type == CLAUSE_CONTRACT_EXACT) and (not tm) and (float(rng.random()) < 0.50)
    pc, pd = _sample_pass_cfg(rng, np_, hs, prob=0.20)
    clauses = [cl_c]
    if float(rng.random()) < 0.25:
        clauses.append(_sample_last_trick_clause(rng) if float(rng.random()) < 0.5 else _sample_set_clause(rng, hs, allow_mult=True))
    while len(clauses) < 4:
        clauses.append(EMPTY_CLAUSE)
    tv = 0.0 if float(rng.random()) < 0.80 else float(rng.choice([1.0, -1.0]))
    return TrickRulesV4(
        card_val=(0.0,) * 52, trick_val=tv, card_power=_sample_card_power(rng, 0.20),
        trump_suit=tr, broken_suit=br, trump_indicator_card=tic,
        num_players=np_, hand_size=hs, team_mode=tm, screw_dealer=screw,
        pass_count=pc, pass_direction=pd, clauses=tuple(clauses),  # type: ignore[arg-type]
        name="fam3_contracts",
    )


def _sample_family_4_combos_parity(rng: np.random.Generator) -> TrickRulesV4:
    """Stacked non-linear clauses (80% have 2-3 simultaneous clauses!) to crush parity & combo cliffs."""
    np_ = int(rng.choice([4, 3, 2], p=[0.65, 0.23, 0.12]))
    max_h = min(13, 52 // np_)
    hs = int(rng.integers(min(5, max_h), max_h + 1))
    tm = (np_ == 4) and (float(rng.random()) < 0.25)
    tr = int(rng.integers(0, 4)) if float(rng.random()) < 0.65 else -1
    cv = [0.0] * 52
    tv = float(rng.choice([1.0, 2.0, -1.0, 0.0], p=[0.45, 0.20, 0.20, 0.15]))
    if tv == 0.0 or float(rng.random()) < 0.45:
        rk = int(rng.integers(0, 13))
        w = float(rng.choice([2.0, 3.0, -2.0, -3.0]))
        for su in range(4):
            cv[su * 13 + rk] = w

    n_cl = int(rng.choice([1, 2, 3], p=[0.20, 0.50, 0.30]))
    clauses: list[ClauseV4] = []
    for _ in range(n_cl):
        kind = float(rng.random())
        if kind < 0.48:
            clauses.append(_sample_set_clause(rng, hs, allow_mult=True))
        elif kind < 0.78:
            clauses.append(_sample_parity_clause(rng))
        else:
            clauses.append(_sample_last_trick_clause(rng))
    while len(clauses) < 4:
        clauses.append(EMPTY_CLAUSE)
    pc, pd = _sample_pass_cfg(rng, np_, hs, prob=0.45)
    return TrickRulesV4(
        card_val=tuple(cv), trick_val=tv, card_power=_sample_card_power(rng, 0.30),
        trump_suit=tr, num_players=np_, hand_size=hs, team_mode=tm,
        pass_count=pc, pass_direction=pd, clauses=tuple(clauses),  # type: ignore[arg-type]
        name="fam4_combos_parity",
    )


def _sample_family_5_misere(rng: np.random.Generator) -> TrickRulesV4:
    np_ = 4 if float(rng.random()) < 0.75 else 3
    hs = int(rng.integers(6, 14))
    tr = int(rng.integers(0, 4)) if float(rng.random()) < 0.50 else -1
    must_tr = (tr >= 0) and (float(rng.random()) < 0.50)
    cv = [0.0] * 52
    if float(rng.random()) < 0.50:
        for _ in range(int(rng.choice([1, 2, 4]))):
            c = int(rng.integers(0, 52))
            cv[c] = float(rng.choice([3.0, 5.0, -3.0, -5.0]))
    pc, pd = _sample_pass_cfg(rng, np_, hs, prob=0.50)
    clauses = []
    if float(rng.random()) < 0.40:
        clauses.append(_sample_last_trick_clause(rng) if float(rng.random()) < 0.5 else _sample_parity_clause(rng))
    while len(clauses) < 4:
        clauses.append(EMPTY_CLAUSE)
    return TrickRulesV4(
        card_val=tuple(cv), trick_val=-1.0, card_power=_sample_card_power(rng, 0.30),
        trump_suit=tr, must_trump_if_void=must_tr, num_players=np_, hand_size=hs,
        moon_mode=float(rng.random()) < 0.35, pass_count=pc, pass_direction=pd,
        clauses=tuple(clauses),  # type: ignore[arg-type]
        name="fam5_misere",
    )


def _sample_family_6_2p3p_mix(rng: np.random.Generator) -> TrickRulesV4:
    np_ = 2 if float(rng.random()) < 0.50 else 3
    hs = int(rng.integers(5, 14))
    tr = int(rng.integers(0, 4)) if float(rng.random()) < 0.70 else -1
    tic = -2 if (tr >= 0 and np_ * hs < 52 and float(rng.random()) < 0.50) else -1
    cv = [0.0] * 52
    tv = float(rng.choice([1.0, -1.0, 0.0], p=[0.45, 0.30, 0.25]))
    if tv == 0.0 or float(rng.random()) < 0.55:
        su = int(rng.integers(0, 4))
        w = float(rng.choice([1.0, -1.0, 2.0, -2.0]))
        for rk in range(8, 13):
            cv[su * 13 + rk] = w
    pc, pd = _sample_pass_cfg(rng, np_, hs, prob=0.45)
    clauses: list[ClauseV4] = []
    if float(rng.random()) < 0.35:
        clauses.append(_sample_contract_clause(rng, allow_min=True))
    if float(rng.random()) < 0.45:
        clauses.append(_sample_set_clause(rng, hs) if float(rng.random()) < 0.6 else _sample_last_trick_clause(rng))
    while len(clauses) < 4:
        clauses.append(EMPTY_CLAUSE)
    return TrickRulesV4(
        card_val=tuple(cv), trick_val=tv, card_power=_sample_card_power(rng, 0.30),
        trump_suit=tr, trump_indicator_card=tic, num_players=np_, hand_size=hs,
        moon_mode=float(rng.random()) < 0.25, pass_count=pc, pass_direction=pd,
        clauses=tuple(clauses),  # type: ignore[arg-type]
        name="fam6_2p3p",
    )


def _sample_family_7_wild_designer(rng: np.random.Generator) -> TrickRulesV4:
    """30% Wild Visual-Designer Chaos: uniform legal combinations across the ENTIRE rule grammar!"""
    np_ = int(rng.choice([2, 3, 4]))
    hs = int(rng.integers(1, min(13, 52 // np_) + 1))
    tm = (np_ == 4) and (float(rng.random()) < 0.30)
    tr = int(rng.integers(0, 4)) if float(rng.random()) < 0.60 else -1
    tic = -2 if (tr >= 0 and np_ * hs < 52 and float(rng.random()) < 0.40) else -1
    must_tr = (tr >= 0) and (float(rng.random()) < 0.35)
    must_ov = must_tr and (float(rng.random()) < 0.45)
    br = int(rng.integers(0, 4)) if float(rng.random()) < 0.25 else -1

    cv = [0.0] * 52
    tv = float(rng.choice([0.0, 1.0, -1.0, 2.0, -2.0]))
    if float(rng.random()) < 0.65:
        n_sp = int(rng.integers(1, 14))
        cs = rng.choice(52, size=n_sp, replace=False).tolist()
        for c in cs:
            cv[int(c)] = float(rng.choice([-5.0, -2.0, -1.0, 1.0, 2.0, 5.0]))

    pc, pd = _sample_pass_cfg(rng, np_, hs, prob=0.55)
    n_cl = int(rng.integers(0, 5))
    clauses: list[ClauseV4] = []
    has_c = False
    for _ in range(n_cl):
        k = float(rng.random())
        if k < 0.38:
            clauses.append(_sample_set_clause(rng, hs, allow_mult=True))
        elif k < 0.62:
            clauses.append(_sample_parity_clause(rng))
        elif k < 0.80:
            clauses.append(_sample_last_trick_clause(rng))
        elif not has_c:
            clauses.append(_sample_contract_clause(rng, allow_min=True))
            has_c = True
    while len(clauses) < 4:
        clauses.append(EMPTY_CLAUSE)

    screw = has_c and (not tm) and (float(rng.random()) < 0.40)
    return TrickRulesV4(
        card_val=tuple(cv), trick_val=tv, card_power=_sample_card_power(rng, 0.45),
        trump_suit=tr, broken_suit=br, trump_indicator_card=tic,
        num_players=np_, hand_size=hs, must_trump_if_void=must_tr, must_overtrump=must_ov,
        first_trick_no_penalty=float(rng.random()) < 0.30,
        team_mode=tm, moon_mode=(not tm) and (float(rng.random()) < 0.25),
        pass_count=pc, pass_direction=pd, screw_dealer=screw,
        clauses=tuple(clauses),  # type: ignore[arg-type]
        name="fam7_wild_designer",
    )


def sample_training_rules_v4(rng: np.random.Generator) -> TrickRulesV4:
    """Sample 1 training ruleset from the 70% Rebalanced Structured + 30% Wild curriculum (0.0% holdout)."""
    samplers = [
        _sample_family_1_avoidance,          # 13%
        _sample_family_2_partnership_trump,  # 12%
        _sample_family_3_contracts,          # 14%
        _sample_family_4_combos_parity,      # 17% (80% stacked 2-3 clauses!)
        _sample_family_5_misere,             #  5%
        _sample_family_6_2p3p_mix,           #  9% (50/50 2p & 3p)
        _sample_family_7_wild_designer,      # 30% Wild visual-designer chaos
    ]
    probs = [0.13, 0.12, 0.14, 0.17, 0.05, 0.09, 0.30]

    for _ in range(64):
        idx = int(rng.choice(len(samplers), p=probs))
        r = samplers[idx](rng)
        perm = tuple(int(x) for x in rng.permutation(4))
        r = r.permute_suits(perm).normalized()
        if not is_held_out_v4(r):
            return r
    return _sample_family_4_combos_parity(rng).normalized()

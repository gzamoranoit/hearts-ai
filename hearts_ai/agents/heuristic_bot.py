"""Level 1: Rule-based heuristic Hearts bots (Dumb + Smart with ablation flags).

Having both a minimal ("dumb") and a tactical ("smart") heuristic bot gives us
two clear human-designed benchmarks to test our search & ML agents against.
"""

from __future__ import annotations

import random

from hearts_ai.agents.base import Agent
from hearts_ai.cards import (
    CLUBS,
    DIAMONDS,
    HEARTS,
    QUEEN_OF_SPADES,
    SPADES,
    card_points,
    card_rank,
    card_suit,
    make_card,
)
from hearts_ai.engine import PASS_COUNT, Observation

KING_OF_SPADES = make_card(SPADES, 11)
ACE_OF_SPADES = make_card(SPADES, 12)
DANGEROUS_SPADES = (ACE_OF_SPADES, KING_OF_SPADES)


def _should_shoot_moon(obs: Observation, threshold: int = 20) -> bool:
    """True when we hold >= threshold points and NO opponent has taken a single point."""
    my_pts = obs.scores[obs.player]
    return my_pts >= threshold and sum(obs.scores) == my_pts


def _choose_moon_move(obs: Observation, legal: list[int]) -> int:
    """Aggressive moon-finishing policy: win tricks and never hand opponents a point."""
    # Case 1: Leading -> slam highest card to keep control
    if not obs.current_trick:
        return max(legal, key=card_rank)

    led_suit = card_suit(obs.current_trick[0][1])

    # Case 2: Following suit -> win with highest card if possible, else save high cards
    if card_suit(legal[0]) == led_suit:
        top_rank = max(
            card_rank(c) for _, c in obs.current_trick if card_suit(c) == led_suit
        )
        over = [c for c in legal if card_rank(c) > top_rank]
        if over:
            return max(over, key=card_rank)
        return min(legal, key=card_rank)

    # Case 3: Void -> we cannot win this trick, so NEVER feed a point card if avoidable!
    zero_point = [c for c in legal if card_points(c) == 0]
    if zero_point:
        return min(zero_point, key=card_rank)
    return min(legal, key=lambda c: (card_points(c), card_rank(c)))


def _dumb_pass_pick(legal: list[int]) -> int:
    """Naive passing: simply dump the highest-rank remaining card (Q♠ > ♥ > ♠ > ♦ > ♣)."""
    return max(
        legal,
        key=lambda c: (
            card_rank(c),
            1 if c == QUEEN_OF_SPADES else 0,
            card_suit(c),
        ),
    )


def _smart_choose_pass_set(hand: tuple[int, ...]) -> list[int]:
    """Tactical 3-card passing plan for SmartHeuristicAgent (hand-based).

    1. Moon-setup check: if holding a dominant high-card + Hearts hand, pass 3 lowest non-Hearts.
    2. Spade quantity protection: protection is TOTAL Spade count (>= 4 Spades).
       - With >= 4 Spades: KEEP Q♠, K♠, and A♠!
       - With < 4 Spades: dump unprotected Q♠, A♠, K♠ immediately.
    3. Void engineering: strongly prioritize completely emptying a short side suit (♣ or ♦,
       length 1..remaining_slots), even if the cards are low — free dumping lanes are huge!
    4. Remaining slots: high Hearts (10♥..A♥), then high off-suit honors from shorter suits.
    """
    cards = list(hand)
    by_suit: dict[int, list[int]] = {s: [] for s in range(4)}
    for c in cards:
        by_suit[card_suit(c)].append(c)
    for s in by_suit:
        by_suit[s].sort(key=card_rank)

    # 1. Monster moon-setup hand -> dump 3 lowest non-Hearts trash cards
    high_honors = sum(1 for c in cards if card_rank(c) >= 9)  # J/Q/K/A
    high_hearts = sum(1 for c in by_suit[HEARTS] if card_rank(c) >= 10)  # Q♥/K♥/A♥
    if high_honors >= 7 and len(by_suit[HEARTS]) >= 5 and high_hearts >= 2:
        non_hearts = sorted(
            [c for c in cards if card_suit(c) != HEARTS],
            key=card_rank,
        )
        if len(non_hearts) >= PASS_COUNT:
            return non_hearts[:PASS_COUNT]

    chosen: list[int] = []

    # 2. Spade protection is pure quantity: >= 4 total Spades protects Q♠, K♠, AND A♠!
    spades = by_suit[SPADES]
    spades_protected = len(spades) >= 4
    if not spades_protected:
        for danger in (QUEEN_OF_SPADES, ACE_OF_SPADES, KING_OF_SPADES):
            if danger in spades and len(chosen) < PASS_COUNT:
                chosen.append(danger)

    # 3. Void engineering in side suits (Clubs / Diamonds) — even with low cards!
    rem_slots = PASS_COUNT - len(chosen)
    if rem_slots > 0:
        void_candidates: list[tuple[float, list[int]]] = []
        for s in (CLUBS, DIAMONDS):
            suit_cards = [c for c in by_suit[s] if c not in chosen]
            if 1 <= len(suit_cards) <= rem_slots:
                avg_rank = sum(card_rank(c) for c in suit_cards) / len(suit_cards)
                # Prefer emptying shorter suits first (leaves slots for another void/danger card),
                # breaking ties by higher average rank dumped
                score = 30.0 - 4.0 * len(suit_cards) + 0.5 * avg_rank
                void_candidates.append((score, suit_cards))
        void_candidates.sort(key=lambda item: item[0], reverse=True)
        for _, suit_cards in void_candidates:
            if len(suit_cards) <= PASS_COUNT - len(chosen):
                chosen.extend(suit_cards)

    # 4. Fill remaining slots with highest danger score (high Hearts, then high off-suit honors)
    if len(chosen) < PASS_COUNT:
        remaining = [c for c in cards if c not in chosen]

        def danger_score(c: int) -> float:
            s = card_suit(c)
            r = card_rank(c)
            if s == SPADES:
                if spades_protected:
                    # Preserve our >= 4 Spade cushion (especially Q♠/K♠/A♠) unless forced
                    return -20.0 + 0.2 * r
                if c == QUEEN_OF_SPADES:
                    return 100.0
                if r >= 11:
                    return 85.0 + r
                return 2.0 + r
            if s == HEARTS:
                return (40.0 + 3.0 * r) if r >= 8 else (5.0 + r)
            if s in (CLUBS, DIAMONDS):
                suit_len = len(by_suit[s])
                return 25.0 + 2.2 * r - 1.5 * suit_len
            return float(r)

        remaining.sort(key=danger_score, reverse=True)
        chosen.extend(remaining[: PASS_COUNT - len(chosen)])

    return chosen[:PASS_COUNT]


class DumbHeuristicAgent(Agent):
    """Level 1a: Bare-bones 3-rule Hearts bot.

    1. Lead: play the lowest-rank legal card.
    2. Follow suit: play the highest card below the current winning rank ("duck").
       If forced to overtake, play the lowest legal card.
    3. Void in led suit: dump Q♠ if legal, else highest Heart, else highest-rank card.
    (Optional: switch to aggressive moon-finishing mode when points >= 20 and others == 0.)
    """

    def __init__(
        self,
        name: str = "DumbHeuristic",
        *,
        shoot_moon: bool = True,
        moon_threshold: int = 20,
    ) -> None:
        self.name = name
        self.shoot_moon = shoot_moon
        self.moon_threshold = moon_threshold

    def act(
        self,
        obs: Observation,
        legal_mask: list[bool],
        rng: random.Random,
    ) -> int:
        legal = [c for c, ok in enumerate(legal_mask) if ok]
        if len(legal) == 1:
            return legal[0]

        if obs.phase == "pass":
            return _dumb_pass_pick(legal)

        if self.shoot_moon and _should_shoot_moon(obs, self.moon_threshold):
            return _choose_moon_move(obs, legal)

        # Case 1: Leading a trick -> play lowest rank
        if not obs.current_trick:
            return min(legal, key=card_rank)

        led_suit = card_suit(obs.current_trick[0][1])

        # Case 2: Following suit
        if card_suit(legal[0]) == led_suit:
            top_rank = max(
                card_rank(c) for _, c in obs.current_trick if card_suit(c) == led_suit
            )
            under = [c for c in legal if card_rank(c) < top_rank]
            if under:
                return max(under, key=card_rank)
            return min(legal, key=card_rank)

        # Case 3: Void in led suit -> dump worst card
        if QUEEN_OF_SPADES in legal:
            return QUEEN_OF_SPADES

        hearts = [c for c in legal if card_suit(c) == HEARTS]
        if hearts:
            return max(hearts, key=card_rank)

        return max(legal, key=card_rank)


class SmartHeuristicAgent(Agent):
    """Level 1b: Tactical Hearts bot with toggleable rules for ablation studies.

    Toggle individual heuristics on/off to measure how many points/hand each idea
    is actually worth against DumbHeuristicAgent:
    - fourth_seat_dump:    As 4th player on a 0-point trick, dump highest safe card.
    - spade_awareness:     Flush Q♠ / bleed spades, protect K♠/A♠, dump K♠/A♠ when void.
    - protect_high_hearts: Avoid breaking Hearts early when holding >= 2 high Hearts (J♥+).
    - create_voids:        When discarding non-critical cards, empty short suits (<= 2 cards).
    """

    def __init__(
        self,
        name: str = "SmartHeuristic",
        *,
        fourth_seat_dump: bool = True,
        spade_awareness: bool = True,
        protect_high_hearts: bool = True,
        create_voids: bool = True,
        shoot_moon: bool = True,
        moon_threshold: int = 20,
    ) -> None:
        self.name = name
        self.fourth_seat_dump = fourth_seat_dump
        self.spade_awareness = spade_awareness
        self.protect_high_hearts = protect_high_hearts
        self.create_voids = create_voids
        self.shoot_moon = shoot_moon
        self.moon_threshold = moon_threshold

    def act(
        self,
        obs: Observation,
        legal_mask: list[bool],
        rng: random.Random,
    ) -> int:
        legal = [c for c, ok in enumerate(legal_mask) if ok]
        if len(legal) == 1:
            return legal[0]

        if obs.phase == "pass":
            plan = _smart_choose_pass_set(obs.hand)
            for c in plan:
                if c in legal:
                    return c
            return max(legal, key=card_rank)

        if self.shoot_moon and _should_shoot_moon(obs, self.moon_threshold):
            return _choose_moon_move(obs, legal)

        queen_live = QUEEN_OF_SPADES not in obs.played_cards

        # Case 1: Leading a trick
        if not obs.current_trick:
            return self._choose_lead(obs, legal, queen_live)

        led_suit = card_suit(obs.current_trick[0][1])

        # Case 2: Following suit
        if card_suit(legal[0]) == led_suit:
            return self._choose_follow(obs, legal, led_suit, queen_live)

        # Case 3: Void in led suit (discarding)
        return self._choose_discard(obs, legal, queen_live)

    def _choose_lead(self, obs: Observation, legal: list[int], queen_live: bool) -> int:
        if self.spade_awareness and queen_live:
            spades = [c for c in legal if card_suit(c) == SPADES]
            low_spades = [c for c in spades if card_rank(c) < card_rank(QUEEN_OF_SPADES)]
            has_q = QUEEN_OF_SPADES in obs.hand
            has_ak = any(c in obs.hand for c in DANGEROUS_SPADES)

            # Safe to flush Q♠ if we hold no Q♠/K♠/A♠
            if low_spades and not has_q and not has_ak:
                return max(low_spades, key=card_rank)

            # Holding Q♠ with lots of spades (>= 4): bleed spades safely with a low one
            if low_spades and has_q and len(spades) >= 4:
                return min(low_spades, key=card_rank)

            # Holding K♠ or A♠ without cover: avoid leading Spades if possible
            if has_ak:
                non_spades = [c for c in legal if card_suit(c) != SPADES]
                if non_spades:
                    return min(non_spades, key=card_rank)

        return min(legal, key=card_rank)

    def _choose_follow(
        self,
        obs: Observation,
        legal: list[int],
        led_suit: int,
        queen_live: bool,
    ) -> int:
        top_rank = max(
            card_rank(c) for _, c in obs.current_trick if card_suit(c) == led_suit
        )
        trick_points = sum(card_points(c) for _, c in obs.current_trick)

        # Upgrade 1: 4th seat on a 0-point trick -> safely dump highest card (never Q♠!)
        if self.fourth_seat_dump and len(obs.current_trick) == 3 and trick_points == 0:
            safe = [c for c in legal if c != QUEEN_OF_SPADES]
            if safe:
                return max(safe, key=card_rank)

        under = [c for c in legal if card_rank(c) < top_rank]
        if under:
            return max(under, key=card_rank)

        # Forced to overtake: never play Q♠ if another Spade is available
        if self.spade_awareness and queen_live and QUEEN_OF_SPADES in legal and len(legal) > 1:
            non_q = [c for c in legal if c != QUEEN_OF_SPADES]
            return min(non_q, key=card_rank)

        return min(legal, key=card_rank)

    def _choose_discard(
        self, obs: Observation, legal: list[int], queen_live: bool
    ) -> int:
        # Always dump Q♠ if legal
        if QUEEN_OF_SPADES in legal:
            return QUEEN_OF_SPADES

        # Upgrade 2: Dump A♠ / K♠ immediately while Q♠ is still out there
        if self.spade_awareness and queen_live:
            for high_spade in DANGEROUS_SPADES:
                if high_spade in legal:
                    return high_spade

        hearts = [c for c in legal if card_suit(c) == HEARTS]
        non_hearts = [c for c in legal if card_suit(c) != HEARTS]

        # Upgrade 3: Don't break Hearts early if we're stuck holding >= 2 high Hearts (J♥+)
        avoid_breaking = False
        if self.protect_high_hearts and not obs.hearts_broken and non_hearts:
            high_hearts = [c for c in obs.hand if card_suit(c) == HEARTS and card_rank(c) >= 9]
            if len(high_hearts) >= 2:
                avoid_breaking = True

        # Upgrade 4: If we have a short non-Heart suit (1-2 cards) and no high Heart (10♥+),
        # finish voiding that suit so we get free dumps on future tricks!
        if self.create_voids and non_hearts:
            highest_heart_rank = max((card_rank(c) for c in hearts), default=-1)
            suit_counts = {
                s: sum(1 for c in obs.hand if card_suit(c) == s)
                for s in {card_suit(c) for c in non_hearts}
            }
            min_suit_len = min(suit_counts.values())

            if avoid_breaking or (highest_heart_rank < 8 and min_suit_len <= 2):
                short_cards = [c for c in non_hearts if suit_counts[card_suit(c)] == min_suit_len]
                return max(short_cards, key=card_rank)

        if hearts and not avoid_breaking:
            return max(hearts, key=card_rank)

        if self.create_voids and non_hearts:
            suit_counts = {
                s: sum(1 for c in obs.hand if card_suit(c) == s)
                for s in {card_suit(c) for c in non_hearts}
            }
            min_suit_len = min(suit_counts.values())
            short_cards = [c for c in non_hearts if suit_counts[card_suit(c)] == min_suit_len]
            return max(short_cards, key=card_rank)

        return max(legal, key=card_rank)


def _is_monster_moon_hand(hand: tuple[int, ...]) -> bool:
    """True when hand has >= 7 high honors (J+) and >= 5 Hearts (incl. >= 2 of Q♥/K♥/A♥)."""
    high_honors = sum(1 for c in hand if card_rank(c) >= 9)
    hearts = [c for c in hand if card_suit(c) == HEARTS]
    high_hearts = sum(1 for c in hearts if card_rank(c) >= 10)
    return high_honors >= 7 and len(hearts) >= 5 and high_hearts >= 2


def _smart_v2_choose_pass_set(hand: tuple[int, ...]) -> tuple[list[int], bool]:
    """Upgraded 3-card passing strategy for SmartV2HeuristicAgent.

    Returns ``(pass_cards, is_moon_setup)``:
    1. Monster moon-setup hand -> pass 3 lowest non-Hearts AND trigger moon mode from Trick 0!
    2. Split Spade protection:
       - Keep Q♠ only with >= 4 Spades (and >= 2 low Spade guards).
       - Keep A♠/K♠ with >= 3 Spades (and >= 1 low Spade guard) to avoid passing A♠/K♠
         from 3 Spades and getting dealt Q♠ back.
       - Naked (Q♠, K♠, A♠) has 0 low guards, so dumps all 3 for a clean Spade void.
    3. Side-suit voiding: void shortest 1-3 card Clubs/Diamonds suit (breaking ties by
       highest total rank), leaving remaining slots for high off-suit cards (e.g. A♣).
    4. Leftover slots: high Hearts, high off-suit honors from shorter suits.
    """
    cards = list(hand)
    by_suit: dict[int, list[int]] = {s: [] for s in range(4)}
    for c in cards:
        by_suit[card_suit(c)].append(c)
    for s in by_suit:
        by_suit[s].sort(key=card_rank)

    # 1. Monster moon-setup hand -> dump 3 lowest non-Hearts trash cards
    if _is_monster_moon_hand(hand):
        non_hearts = sorted([c for c in cards if card_suit(c) != HEARTS], key=card_rank)
        if len(non_hearts) >= PASS_COUNT:
            return non_hearts[:PASS_COUNT], True

    chosen: list[int] = []

    # 2. Split Spade protection: Q♠ needs >= 4 Spades (>= 2 low); A♠/K♠ need >= 3 Spades (>= 1 low)
    spades = by_suit[SPADES]
    low_spades = [c for c in spades if card_rank(c) < card_rank(QUEEN_OF_SPADES)]
    q_protected = len(spades) >= 4 and len(low_spades) >= 2
    ak_protected = len(spades) >= 3 and len(low_spades) >= 1
    if not q_protected and QUEEN_OF_SPADES in spades:
        chosen.append(QUEEN_OF_SPADES)
    if not ak_protected:
        for danger in (ACE_OF_SPADES, KING_OF_SPADES):
            if danger in spades and len(chosen) < PASS_COUNT:
                chosen.append(danger)

    # 3. Side-suit voiding: shortest voidable Clubs/Diamonds first, tie-breaking by highest ranks
    rem_slots = PASS_COUNT - len(chosen)
    if rem_slots > 0:
        void_candidates: list[list[int]] = []
        for s in (CLUBS, DIAMONDS):
            suit_cards = [c for c in by_suit[s] if c not in chosen]
            if 1 <= len(suit_cards) <= rem_slots:
                void_candidates.append(suit_cards)
        void_candidates.sort(key=lambda cs: (len(cs), -sum(card_rank(c) for c in cs)))
        for suit_cards in void_candidates:
            if len(suit_cards) <= PASS_COUNT - len(chosen):
                chosen.extend(suit_cards)

    # 4. Fill remaining slots with highest danger cards (protecting our Spade cushion)
    if len(chosen) < PASS_COUNT:
        remaining = [c for c in cards if c not in chosen]

        def danger_score(c: int) -> float:
            s = card_suit(c)
            r = card_rank(c)
            if s == SPADES:
                if c == QUEEN_OF_SPADES:
                    return -20.0 if q_protected else 100.0
                if r >= 11:
                    return (-20.0 + 0.2 * r) if ak_protected else (85.0 + r)
                if ak_protected:
                    return -20.0 + 0.2 * r
                return 2.0 + r
            if s == HEARTS:
                return (42.0 + 3.0 * r) if r >= 8 else (5.0 + r)
            if s in (CLUBS, DIAMONDS):
                suit_len = len(by_suit[s])
                return 28.0 + 2.4 * r - 1.5 * suit_len
            return float(r)

        remaining.sort(key=danger_score, reverse=True)
        chosen.extend(remaining[: PASS_COUNT - len(chosen)])

    return chosen[:PASS_COUNT], False


def _detect_moon_threat(obs: Observation, threshold: int = 14) -> int | None:
    """Return opponent seat if one opponent holds >= threshold pts and everyone else has 0."""
    total = sum(obs.scores)
    if total < threshold:
        return None
    for p in range(4):
        if p != obs.player and obs.scores[p] == total:
            return p
    return None


def _current_trick_winner(obs: Observation) -> int | None:
    if not obs.current_trick:
        return None
    led_suit = card_suit(obs.current_trick[0][1])
    winner, _ = max(
        ((p, c) for p, c in obs.current_trick if card_suit(c) == led_suit),
        key=lambda item: card_rank(item[1]),
    )
    return winner


class SmartV2HeuristicAgent(SmartHeuristicAgent):
    """Level 1c: Human-tuned SmartV2 incorporating all 7 agreed Hearts refinements.

    1. Passing Spade threshold: keep Q♠/K♠/A♠ with >= 3 Spades (and >= 1 low guard).
    2. Passing Voids: prioritize high-card voids and 1-2 card voids + high off-suit dump.
    3. Auto-Moon Mode: monster-hand pass triggers moon mode from Trick 0 (auto-aborts if any
       opponent takes a point).
    4. Leading Spades: allow bleeding Spades even when holding A♠/K♠ if holding >= 4 Spades.
    5. Void-Aware Leading: while Q♠ is live, avoid leading high into suits where opponents are void.
    6. Trick 0 Free Dump: burn highest Club safely on Trick 0 (since no points are allowed).
    7. Safe Heart Breaking & Basic Moon Defense: low-Heart shield ratio + block opponent moon runs.
    """

    def __init__(
        self,
        name: str = "SmartV2Heuristic",
        *,
        shoot_moon: bool = True,
        moon_threshold: int = 20,
        moon_defense_threshold: int = 14,
    ) -> None:
        super().__init__(name=name, shoot_moon=shoot_moon, moon_threshold=moon_threshold)
        self.moon_defense_threshold = moon_defense_threshold
        self._moon_attempt_active: bool = False

    def act(
        self,
        obs: Observation,
        legal_mask: list[bool],
        rng: random.Random,
    ) -> int:
        legal = [c for c, ok in enumerate(legal_mask) if ok]
        if len(legal) == 1:
            return legal[0]

        if obs.phase == "pass":
            plan, is_moon = _smart_v2_choose_pass_set(obs.hand)
            self._moon_attempt_active = is_moon
            for c in plan:
                if c in legal:
                    return c
            return max(legal, key=card_rank)

        # Reset/detect monster moon hand on Hold (no-pass) hands at Trick 0
        if obs.trick_index == 0 and obs.pass_direction == 0:
            self._moon_attempt_active = _is_monster_moon_hand(obs.hand)

        # Auto-abort moon attempt the instant any opponent takes even 1 point!
        if self._moon_attempt_active and sum(obs.scores) > obs.scores[obs.player]:
            self._moon_attempt_active = False

        if self.shoot_moon and (
            self._moon_attempt_active or _should_shoot_moon(obs, self.moon_threshold)
        ):
            return _choose_moon_move(obs, legal)

        # Basic Moon Defense: stop an opponent who has >= 14 pts and all points so far
        threat = _detect_moon_threat(obs, self.moon_defense_threshold)
        if threat is not None:
            def_move = self._choose_moon_defense(obs, legal, threat)
            if def_move is not None:
                return def_move

        queen_live = QUEEN_OF_SPADES not in obs.played_cards

        if not obs.current_trick:
            return self._choose_lead(obs, legal, queen_live)

        led_suit = card_suit(obs.current_trick[0][1])
        if card_suit(legal[0]) == led_suit:
            return self._choose_follow(obs, legal, led_suit, queen_live)

        return self._choose_discard(obs, legal, queen_live)

    def _choose_moon_defense(
        self, obs: Observation, legal: list[int], threat: int
    ) -> int | None:
        """Try to steal 1 point (to shatter the moon) and never feed points to ``threat``."""
        # Leading against a moon threat: slam a high Heart (A♥/K♥) if legal to win 1 point & kill the moon
        if not obs.current_trick:
            hearts = [c for c in legal if card_suit(c) == HEARTS]
            if hearts:
                top_h = max(hearts, key=card_rank)
                if card_rank(top_h) >= 11:  # K♥ or A♥
                    return top_h
            return None

        led_suit = card_suit(obs.current_trick[0][1])
        trick_pts = sum(card_points(c) for _, c in obs.current_trick)
        cur_winner = _current_trick_winner(obs)

        # Following suit: if trick carries points (or Hearts led) and we can overtake, WIN IT to block the moon!
        if card_suit(legal[0]) == led_suit:
            if trick_pts > 0 or led_suit == HEARTS:
                top_rank = max(
                    card_rank(c) for _, c in obs.current_trick if card_suit(c) == led_suit
                )
                over = [c for c in legal if card_rank(c) > top_rank]
                if over:
                    return max(over, key=card_rank)
            return None

        # Void in led suit: NEVER dump Q♠ or Hearts onto a trick the moon shooter is winning!
        if cur_winner == threat:
            zero_pts = [c for c in legal if card_points(c) == 0]
            if zero_pts:
                return max(zero_pts, key=card_rank)
            return min(legal, key=lambda c: (card_points(c), card_rank(c)))
        return None

    def _choose_lead(self, obs: Observation, legal: list[int], queen_live: bool) -> int:
        if self.spade_awareness and queen_live:
            spades = [c for c in legal if card_suit(c) == SPADES]
            low_spades = [c for c in spades if card_rank(c) < card_rank(QUEEN_OF_SPADES)]
            has_q = QUEEN_OF_SPADES in obs.hand
            has_ak = any(c in obs.hand for c in DANGEROUS_SPADES)

            # Safe to flush Q♠ if we hold no Q♠/K♠/A♠
            if low_spades and not has_q and not has_ak:
                return max(low_spades, key=card_rank)

            # With >= 4 Spades (even holding Q♠, K♠, or A♠!), safely lead a low Spade to bleed the suit
            if low_spades and len(spades) >= 4:
                return min(low_spades, key=card_rank)

            # Short on Spades (< 4) with A♠ or K♠ -> avoid leading Spades if possible
            if has_ak and len(spades) < 4:
                legal = [c for c in legal if card_suit(c) != SPADES] or legal

        # Tighter void-aware lead while Q♠ is live: avoid leading HIGH (8+) into a suit
        # where an opponent is void (or leading ANY card when all 3 opponents are void),
        # while still allowing safe low ducks (2..7) into a single-opponent void!
        if queen_live:
            def _is_void_risky(c: int) -> bool:
                s = card_suit(c)
                void_opps = sum(
                    1 for p in range(4) if p != obs.player and obs.voids[p][s]
                )
                if void_opps == 0:
                    return False
                return void_opps == 3 or card_rank(c) >= 6

            safe_suit_cards = [c for c in legal if not _is_void_risky(c)]
            if safe_suit_cards:
                return min(safe_suit_cards, key=card_rank)

        return min(legal, key=card_rank)

    def _choose_follow(
        self,
        obs: Observation,
        legal: list[int],
        led_suit: int,
        queen_live: bool,
    ) -> int:
        # Trick 0 is guaranteed 0 points -> safely burn highest Club!
        if obs.trick_index == 0:
            return max(legal, key=card_rank)
        return super()._choose_follow(obs, legal, led_suit, queen_live)

    def _choose_discard(
        self, obs: Observation, legal: list[int], queen_live: bool
    ) -> int:
        if QUEEN_OF_SPADES in legal:
            return QUEEN_OF_SPADES

        if self.spade_awareness and queen_live:
            for high_spade in DANGEROUS_SPADES:
                if high_spade in legal:
                    return high_spade

        hearts = [c for c in legal if card_suit(c) == HEARTS]
        non_hearts = [c for c in legal if card_suit(c) != HEARTS]

        # Only avoid breaking Hearts when high Hearts (J♥+) outnumber low Heart shields (2♥..8♥)!
        avoid_breaking = False
        if self.protect_high_hearts and not obs.hearts_broken and non_hearts:
            high_hearts = [c for c in obs.hand if card_suit(c) == HEARTS and card_rank(c) >= 9]
            low_hearts = [c for c in obs.hand if card_suit(c) == HEARTS and card_rank(c) <= 6]
            if len(high_hearts) >= 2 and len(low_hearts) < len(high_hearts):
                avoid_breaking = True

        if self.create_voids and non_hearts:
            highest_heart_rank = max((card_rank(c) for c in hearts), default=-1)
            suit_counts = {
                s: sum(1 for c in obs.hand if card_suit(c) == s)
                for s in {card_suit(c) for c in non_hearts}
            }
            min_suit_len = min(suit_counts.values())

            if avoid_breaking or (highest_heart_rank < 8 and min_suit_len <= 2):
                short_cards = [c for c in non_hearts if suit_counts[card_suit(c)] == min_suit_len]
                return max(short_cards, key=card_rank)

        if hearts and not avoid_breaking:
            return max(hearts, key=card_rank)

        if self.create_voids and non_hearts:
            suit_counts = {
                s: sum(1 for c in obs.hand if card_suit(c) == s)
                for s in {card_suit(c) for c in non_hearts}
            }
            min_suit_len = min(suit_counts.values())
            short_cards = [c for c in non_hearts if suit_counts[card_suit(c)] == min_suit_len]
            return max(short_cards, key=card_rank)

        return max(legal, key=card_rank)

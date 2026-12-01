"""Core Hearts game engine designed for search and reinforcement learning.

Design principles (the 5-method General Game Playing contract):
1. Strict separation between ``GameState`` (ground truth) and ``Observation`` (what one player knows).
2. Rules are enforced via ``legal_actions(state)`` -> 52-element boolean mask (both during
   the 3-card sequential passing phase and trick play!).
3. ``step(state, action)`` advances the game deterministically.
4. ``clone(state)`` creates an independent copy for lookahead search.
5. ``determinize(obs, rng)`` samples a valid hidden-card assignment consistent
   with known cards, observed voids, AND the 3 private cards you passed away.

Full Official Hearts Rules:
- 4 players, 100-point matches (game ends when any player reaches >= 100; lowest score wins; ties share win).
- 4-hand passing cycle: Left (+1) -> Right (+3) -> Across (+2) -> Hold (no pass).
  * During ``phase == "pass"``, each player sequentially picks 3 distinct cards from their
    13-card hand (hidden from opponents). After all 12 picks, the swap executes atomically.
- Trick play (``phase == "play"``):
  * 2♣ leads Trick 0.
  * Must follow led suit if able.
  * No penalty cards (♥ or Q♠) on Trick 0 unless hand has only penalty cards.
  * Cannot lead ♥ until Hearts are broken, unless hand has only ♥.
  * Shooting the Moon: taking all 26 points gives 0 to the shooter and +26 to opponents,
    OR -26 to the shooter in a 100-pt match when +26 would hand someone else the win.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from hearts_ai.cards import (
    HEARTS,
    NUM_CARDS,
    NUM_SUITS,
    QUEEN_OF_SPADES,
    TWO_OF_CLUBS,
    card_suit,
)

NUM_PLAYERS = 4
HAND_SIZE = 13
MAX_HAND_POINTS = 26
PASS_COUNT = 3
MATCH_TARGET = 100

# Clockwise seat offsets: 0=South, 1=West, 2=North, 3=East
PASS_HOLD = 0
PASS_LEFT = 1
PASS_ACROSS = 2
PASS_RIGHT = 3
PASS_CYCLE = (PASS_LEFT, PASS_RIGHT, PASS_ACROSS, PASS_HOLD)
PASS_LABELS = {
    PASS_HOLD: "Hold (No Pass)",
    PASS_LEFT: "Pass Left",
    PASS_RIGHT: "Pass Right",
    PASS_ACROSS: "Pass Across",
}


def pass_direction_for_hand(hand_index: int) -> int:
    """Return the official 4-hand Hearts passing direction for ``hand_index`` (0-based)."""
    return PASS_CYCLE[hand_index % len(PASS_CYCLE)]


@dataclass(slots=True)
class GameState:
    """Complete ground-truth state of a single hand of Hearts (pass + trick play)."""

    hands: list[list[int]]
    current_player: int
    current_trick: list[tuple[int, int]]  # list of (player, card)
    trick_leader: int
    trick_index: int  # 0..12 while playing, 13 when done
    hearts_broken: bool
    scores: list[int]  # penalty points collected in this hand (moon-adjusted when done)
    played_cards: set[int]
    trick_history: list[list[tuple[int, int]]]
    # voids[p][suit] is True if player p failed to follow `suit` earlier in the hand
    voids: list[list[bool]]
    done: bool = False
    moon_shooter: int | None = None
    # Full Hearts passing & match context
    phase: str = "play"  # "pass" | "play"
    pass_direction: int = PASS_HOLD
    hand_index: int = 0
    match_scores: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    pending_passes: list[list[int]] = field(default_factory=lambda: [[], [], [], []])
    passed_cards: list[list[int]] = field(default_factory=lambda: [[], [], [], []])
    received_cards: list[list[int]] = field(default_factory=lambda: [[], [], [], []])

    def clone(self, *, keep_history: bool = True) -> GameState:
        """Fast deep copy for tree search and rollouts."""
        return GameState(
            hands=[h.copy() for h in self.hands],
            current_player=self.current_player,
            current_trick=self.current_trick.copy(),
            trick_leader=self.trick_leader,
            trick_index=self.trick_index,
            hearts_broken=self.hearts_broken,
            scores=self.scores.copy(),
            played_cards=self.played_cards.copy(),
            trick_history=[t.copy() for t in self.trick_history] if keep_history else [],
            voids=[v.copy() for v in self.voids],
            done=self.done,
            moon_shooter=self.moon_shooter,
            phase=self.phase,
            pass_direction=self.pass_direction,
            hand_index=self.hand_index,
            match_scores=self.match_scores.copy(),
            pending_passes=[p.copy() for p in self.pending_passes],
            passed_cards=[p.copy() for p in self.passed_cards],
            received_cards=[r.copy() for r in self.received_cards],
        )


@dataclass(frozen=True, slots=True)
class Observation:
    """Information Set: everything Player ``player`` is legally allowed to know."""

    player: int
    hand: tuple[int, ...]
    hand_sizes: tuple[int, ...]
    current_trick: tuple[tuple[int, int], ...]
    trick_leader: int
    trick_index: int
    hearts_broken: bool
    scores: tuple[int, ...]
    played_cards: frozenset[int]
    trick_history: tuple[tuple[tuple[int, int], ...], ...]
    voids: tuple[tuple[bool, ...], ...]
    # Full Hearts passing & match context (strictly private to `player`)
    phase: str = "play"
    pass_direction: int = PASS_HOLD
    hand_index: int = 0
    match_scores: tuple[int, ...] = (0, 0, 0, 0)
    pending_pass: tuple[int, ...] = ()
    passed_cards: tuple[int, ...] = ()
    passed_to: int | None = None
    received_cards: tuple[int, ...] = ()


class HeartsEngine:
    """Stateless rule engine operating on GameState and Observation objects."""

    @staticmethod
    def reset(
        rng: random.Random | None = None,
        hands: list[list[int]] | None = None,
        *,
        pass_direction: int = PASS_HOLD,
        hand_index: int = 0,
        match_scores: list[int] | None = None,
    ) -> GameState:
        """Start a new hand of Hearts.

        Defaults to ``pass_direction=PASS_HOLD`` (single-hand no-pass) for full
        backwards compatibility. Pass ``pass_direction=pass_direction_for_hand(hand_index)``
        for full official 3-card passing Hearts!
        """
        if hands is not None:
            if len(hands) != NUM_PLAYERS or any(len(h) != HAND_SIZE for h in hands):
                raise ValueError("Custom deal must have 4 hands of 13 cards each.")
            all_cards = [c for h in hands for c in h]
            if len(set(all_cards)) != NUM_CARDS:
                raise ValueError("Custom deal must contain all 52 unique cards.")
            dealt_hands = [sorted(h) for h in hands]
        else:
            r = rng if rng is not None else random.Random()
            deck = list(range(NUM_CARDS))
            r.shuffle(deck)
            dealt_hands = [
                sorted(deck[i * HAND_SIZE : (i + 1) * HAND_SIZE])
                for i in range(NUM_PLAYERS)
            ]

        m_scores = list(match_scores) if match_scores is not None else [0, 0, 0, 0]
        if pass_direction != PASS_HOLD:
            phase = "pass"
            starter = 0
        else:
            phase = "play"
            starter = next(p for p in range(NUM_PLAYERS) if TWO_OF_CLUBS in dealt_hands[p])

        return GameState(
            hands=dealt_hands,
            current_player=starter,
            current_trick=[],
            trick_leader=starter,
            trick_index=0,
            hearts_broken=False,
            scores=[0] * NUM_PLAYERS,
            played_cards=set(),
            trick_history=[],
            voids=[[False] * NUM_SUITS for _ in range(NUM_PLAYERS)],
            done=False,
            moon_shooter=None,
            phase=phase,
            pass_direction=pass_direction,
            hand_index=hand_index,
            match_scores=m_scores,
            pending_passes=[[] for _ in range(NUM_PLAYERS)],
            passed_cards=[[] for _ in range(NUM_PLAYERS)],
            received_cards=[[] for _ in range(NUM_PLAYERS)],
        )

    @staticmethod
    def apply_hand_to_match(
        match_scores: list[int] | tuple[int, ...],
        hand_scores: list[int] | tuple[int, ...],
        moon_shooter: int | None,
        *,
        target: int = MATCH_TARGET,
        moon_subtract: bool | None = None,
    ) -> tuple[list[int], bool, list[int], bool]:
        """Update cumulative 100-pt match scores after a completed hand.

        Returns ``(new_match_scores, match_done, winners, did_subtract_moon)``.
        When ``moon_shooter is not None`` and ``moon_subtract is None`` (auto mode):
        uses +26 to opponents unless doing so ends the match with someone else
        beating the shooter, in which case the shooter subtracts 26 ("Old Moon").
        """
        base = list(match_scores)
        did_subtract = False
        if moon_shooter is not None:
            plus_totals = [
                base[i] + (0 if i == moon_shooter else MAX_HAND_POINTS)
                for i in range(NUM_PLAYERS)
            ]
            minus_totals = [
                base[i] - (MAX_HAND_POINTS if i == moon_shooter else 0)
                for i in range(NUM_PLAYERS)
            ]
            if moon_subtract is True:
                new_totals = minus_totals
                did_subtract = True
            elif moon_subtract is False:
                new_totals = plus_totals
            else:
                # Auto smart choice: subtract 26 if +26 would end the match and make us lose!
                if max(plus_totals) >= target and plus_totals[moon_shooter] > min(plus_totals):
                    new_totals = minus_totals
                    did_subtract = True
                else:
                    new_totals = plus_totals
        else:
            new_totals = [base[i] + hand_scores[i] for i in range(NUM_PLAYERS)]

        match_done = max(new_totals) >= target
        if match_done:
            low = min(new_totals)
            winners = [p for p in range(NUM_PLAYERS) if new_totals[p] == low]
        else:
            winners = []
        return new_totals, match_done, winners, did_subtract

    @staticmethod
    def observe(state: GameState, player: int | None = None) -> Observation:
        """Build the player-specific Observation (Information Set)."""
        p = state.current_player if player is None else player
        passed_to = (
            ((p + state.pass_direction) & 3)
            if state.pass_direction != PASS_HOLD
            else None
        )
        return Observation(
            player=p,
            hand=tuple(state.hands[p]),
            hand_sizes=tuple(len(h) for h in state.hands),
            current_trick=tuple(state.current_trick),
            trick_leader=state.trick_leader,
            trick_index=state.trick_index,
            hearts_broken=state.hearts_broken,
            scores=tuple(state.scores),
            played_cards=frozenset(state.played_cards),
            trick_history=tuple(tuple(t) for t in state.trick_history),
            voids=tuple(tuple(v) for v in state.voids),
            phase=state.phase,
            pass_direction=state.pass_direction,
            hand_index=state.hand_index,
            match_scores=tuple(state.match_scores),
            pending_pass=tuple(state.pending_passes[p]),
            passed_cards=tuple(state.passed_cards[p]),
            passed_to=passed_to,
            received_cards=tuple(state.received_cards[p]),
        )

    @staticmethod
    def legal_cards_from_hand(
        hand: list[int] | tuple[int, ...],
        current_trick: list[tuple[int, int]] | tuple[tuple[int, int], ...],
        trick_index: int,
        hearts_broken: bool,
        *,
        phase: str = "play",
        pending_pass: list[int] | tuple[int, ...] = (),
    ) -> list[int]:
        """Compute legal card IDs for the active player (both passing and trick play)."""
        if not hand:
            return []

        if phase == "pass":
            if not pending_pass:
                return list(hand)
            return [c for c in hand if c not in pending_pass]

        # Leading a trick
        if not current_trick:
            if trick_index == 0:
                if TWO_OF_CLUBS not in hand:
                    raise ValueError("Player leading trick 0 must hold 2♣.")
                return [TWO_OF_CLUBS]

            if not hearts_broken:
                non_hearts = [c for c in hand if c < 39]
                if non_hearts:
                    return non_hearts
            return list(hand)

        # Following in an ongoing trick
        led_suit = current_trick[0][1] // 13
        same_suit = [c for c in hand if (c // 13) == led_suit]
        if same_suit:
            return same_suit

        # Void in led suit: no penalty points allowed on Trick 0 unless forced
        if trick_index == 0:
            non_point_cards = [c for c in hand if c < 39 and c != QUEEN_OF_SPADES]
            if non_point_cards:
                return non_point_cards

        return list(hand)

    @classmethod
    def legal_cards(cls, state: GameState) -> list[int]:
        """Return list of legal card IDs for ``state.current_player``."""
        if state.done:
            return []
        p = state.current_player
        if state.phase == "pass":
            pending = state.pending_passes[p]
            return [c for c in state.hands[p] if c not in pending]
        return cls.legal_cards_from_hand(
            hand=state.hands[p],
            current_trick=state.current_trick,
            trick_index=state.trick_index,
            hearts_broken=state.hearts_broken,
        )

    @classmethod
    def fill_legal_mask(cls, state: GameState, out_row: np.ndarray) -> int:
        """Write the 52-bool legal action mask directly into ``out_row`` and return count."""
        out_row.fill(False)
        cards = cls.legal_cards(state)
        for c in cards:
            out_row[c] = True
        return len(cards)

    @classmethod
    def legal_actions(cls, state: GameState) -> list[bool]:
        """Return a 52-element boolean action mask for ``state.current_player``."""
        mask = [False] * NUM_CARDS
        for c in cls.legal_cards(state):
            mask[c] = True
        return mask

    @classmethod
    def legal_actions_from_obs(cls, obs: Observation) -> list[bool]:
        """Compute the 52-element legal action mask purely from an Observation."""
        mask = [False] * NUM_CARDS
        cards = cls.legal_cards_from_hand(
            hand=obs.hand,
            current_trick=obs.current_trick,
            trick_index=obs.trick_index,
            hearts_broken=obs.hearts_broken,
            phase=obs.phase,
            pending_pass=obs.pending_pass,
        )
        for c in cards:
            mask[c] = True
        return mask

    @classmethod
    def step(
        cls,
        state: GameState,
        action: int,
        *,
        validate: bool = True,
        record_history: bool = True,
    ) -> tuple[GameState, bool]:
        """Apply ``action`` (card ID 0..51) in-place on ``state`` and return ``(state, done)``.

        Handles both sequential 3-card passing (``phase == "pass"``) and trick play
        (``phase == "play"``) through the exact same 0..51 action interface.
        """
        if validate:
            if state.done:
                raise ValueError("Cannot step a finished game.")
            legal = cls.legal_cards(state)
            if action not in legal:
                raise ValueError(
                    f"Illegal action {action} for player {state.current_player} in phase "
                    f"{state.phase!r}. Legal: {legal}"
                )

        player = state.current_player

        # ---- Phase 1: Sequential 3-Card Passing (hidden until all 4 finish) ----
        if state.phase == "pass":
            picks = state.pending_passes[player]
            picks.append(action)
            if len(picks) < PASS_COUNT:
                return state, False
            if player < NUM_PLAYERS - 1:
                state.current_player = player + 1
                return state, False

            # All 4 players selected 3 cards -> execute simultaneous atomic swap!
            d = state.pass_direction
            for p in range(NUM_PLAYERS):
                dest = (p + d) & 3
                chosen = sorted(state.pending_passes[p])
                state.passed_cards[p] = chosen
                state.received_cards[dest] = chosen.copy()

            for p in range(NUM_PLAYERS):
                passed_set = set(state.passed_cards[p])
                kept = [c for c in state.hands[p] if c not in passed_set]
                kept.extend(state.received_cards[p])
                kept.sort()
                state.hands[p] = kept
                state.pending_passes[p] = []

            starter = next(p for p in range(NUM_PLAYERS) if TWO_OF_CLUBS in state.hands[p])
            state.phase = "play"
            state.current_player = starter
            state.trick_leader = starter
            return state, False

        # ---- Phase 2: Trick Play ----
        action_suit = action // 13
        trick = state.current_trick

        # Track public void information if player failed to follow led suit
        if trick:
            led_suit = trick[0][1] // 13
            if action_suit != led_suit:
                state.voids[player][led_suit] = True

        # Remove card from hand and place on current trick
        state.hands[player].remove(action)
        state.played_cards.add(action)
        trick.append((player, action))

        if action_suit == HEARTS:
            state.hearts_broken = True

        # Mid-trick: pass turn clockwise
        if len(trick) < NUM_PLAYERS:
            state.current_player = (player + 1) & 3
            return state, False

        # Trick complete: determine winner (highest rank of led suit) + points in one pass
        led_suit = trick[0][1] // 13
        winner = trick[0][0]
        best_rank = trick[0][1] % 13
        trick_points = 0
        for p, c in trick:
            if c >= 39:
                trick_points += 1
            elif c == QUEEN_OF_SPADES:
                trick_points += 13
            if (c // 13) == led_suit:
                r = c % 13
                if r > best_rank:
                    best_rank = r
                    winner = p

        state.scores[winner] += trick_points
        if record_history:
            state.trick_history.append(trick.copy())
        state.current_trick = []
        state.trick_index += 1
        state.trick_leader = winner
        state.current_player = winner

        # Hand complete: check Shoot the Moon
        if state.trick_index == HAND_SIZE:
            state.done = True
            scores = state.scores
            for p in range(NUM_PLAYERS):
                if scores[p] == MAX_HAND_POINTS:
                    state.moon_shooter = p
                    state.scores = [
                        0 if i == p else MAX_HAND_POINTS for i in range(NUM_PLAYERS)
                    ]
                    break

        return state, state.done

    @staticmethod
    def determinize(
        obs: Observation,
        rng: random.Random,
        *,
        keep_history: bool = True,
    ) -> GameState:
        """Sample a plausible full GameState consistent with ``obs``."""
        return HeartsEngine.determinize_batch(
            obs, rng, 1, keep_history=keep_history
        )[0]

    @staticmethod
    def determinize_batch(
        obs: Observation,
        rng: random.Random,
        count: int,
        *,
        keep_history: bool = False,
    ) -> list[GameState]:
        """Sample ``count`` independent valid full GameStates consistent with ``obs``.

        Respects:
        1. Each player's exact remaining hand size.
        2. Every publicly observed void.
        3. Any unplayed private ``passed_cards`` are PINNED to ``obs.passed_to``'s hand!
        """
        me = obs.player
        known = set(obs.hand) | set(obs.played_cards)

        # Pin any unplayed cards we passed away directly into `obs.passed_to`'s hand!
        pinned_by_seat: dict[int, list[int]] = {p: [] for p in range(NUM_PLAYERS)}
        if obs.phase == "play" and obs.passed_to is not None and obs.passed_cards:
            dest = obs.passed_to
            for c in obs.passed_cards:
                if c not in known:
                    pinned_by_seat[dest].append(c)
                    known.add(c)

        unseen = [c for c in range(NUM_CARDS) if c not in known]

        others = [p for p in range(NUM_PLAYERS) if p != me]
        needed = {p: obs.hand_sizes[p] - len(pinned_by_seat[p]) for p in others}
        u_len = len(unseen)
        if any(v < 0 for v in needed.values()) or sum(needed.values()) != u_len:
            raise AssertionError(
                f"Card count mismatch: needed={needed}, unseen={u_len}, pinned={pinned_by_seat}"
            )

        my_hand = sorted(obs.hand)
        base_trick = list(obs.current_trick)
        base_scores = list(obs.scores)
        base_played = set(obs.played_cards)
        base_voids = obs.voids
        base_done = obs.trick_index == HAND_SIZE
        base_history = [list(t) for t in obs.trick_history] if keep_history else []
        base_match_scores = list(obs.match_scores)

        p0, p1, p2 = others
        n0, n1 = needed[p0], needed[p1]
        cut2 = n0 + n1
        any_void = any(base_voids[p][s] for p in others for s in range(NUM_SUITS))

        accepted_rows: list[list[int]] = []
        if u_len == 0:
            accepted_rows = [[] for _ in range(count)]
        else:
            np_rng = np.random.default_rng(rng.randrange(1 << 62))
            unseen_arr = np.asarray(unseen, dtype=np.int32)

            if not any_void:
                grid = np.broadcast_to(unseen_arr, (count, u_len)).copy()
                perms = np_rng.permuted(grid, axis=1)
                accepted_rows = perms.tolist()
            else:
                v0 = np.array([base_voids[p0][c // 13] for c in range(NUM_CARDS)], dtype=np.bool_)
                v1 = np.array([base_voids[p1][c // 13] for c in range(NUM_CARDS)], dtype=np.bool_)
                v2 = np.array([base_voids[p2][c // 13] for c in range(NUM_CARDS)], dtype=np.bool_)

                for wave_idx in range(3):
                    rem = count - len(accepted_rows)
                    if rem <= 0:
                        break
                    mult = 2 if wave_idx == 0 else (6 if wave_idx == 1 else 16)
                    batch_m = min(max(rem * mult, 32), 2048)
                    grid = np.broadcast_to(unseen_arr, (batch_m, u_len)).copy()
                    perms = np_rng.permuted(grid, axis=1)

                    ok = np.ones(batch_m, dtype=np.bool_)
                    if n0 > 0 and v0.any():
                        ok &= ~v0[perms[:, :n0]].any(axis=1)
                    if n1 > 0 and v1.any():
                        ok &= ~v1[perms[:, n0:cut2]].any(axis=1)
                    if cut2 < u_len and v2.any():
                        ok &= ~v2[perms[:, cut2:]].any(axis=1)

                    valid_idx = np.flatnonzero(ok)
                    if valid_idx.size > 0:
                        take = valid_idx[:rem]
                        accepted_rows.extend(perms[take].tolist())
                    elif wave_idx == 0 and batch_m >= 64:
                        break

        def _make_state(h_p0: list[int], h_p1: list[int], h_p2: list[int]) -> GameState:
            hands: list[list[int]] = [[], [], [], []]
            hands[me] = my_hand.copy()
            hands[p0] = h_p0 + pinned_by_seat[p0] if pinned_by_seat[p0] else h_p0
            hands[p1] = h_p1 + pinned_by_seat[p1] if pinned_by_seat[p1] else h_p1
            hands[p2] = h_p2 + pinned_by_seat[p2] if pinned_by_seat[p2] else h_p2
            pend = [[] for _ in range(NUM_PLAYERS)]
            if obs.phase == "pass":
                pend[me] = list(obs.pending_pass)
            passed_all = [[] for _ in range(NUM_PLAYERS)]
            passed_all[me] = list(obs.passed_cards)
            recv_all = [[] for _ in range(NUM_PLAYERS)]
            recv_all[me] = list(obs.received_cards)
            return GameState(
                hands=hands,
                current_player=me,
                current_trick=base_trick.copy(),
                trick_leader=obs.trick_leader,
                trick_index=obs.trick_index,
                hearts_broken=obs.hearts_broken,
                scores=base_scores.copy(),
                played_cards=base_played.copy(),
                trick_history=[t.copy() for t in base_history] if keep_history else [],
                voids=[list(v) for v in base_voids],
                done=base_done,
                moon_shooter=None,
                phase=obs.phase,
                pass_direction=obs.pass_direction,
                hand_index=obs.hand_index,
                match_scores=base_match_scores.copy(),
                pending_passes=pend,
                passed_cards=passed_all,
                received_cards=recv_all,
            )

        results: list[GameState] = []
        for row in accepted_rows:
            results.append(_make_state(row[:n0], row[n0:cut2], row[cut2:]))

        while len(results) < count:
            assigned = _sample_backtracking(unseen, others, needed, base_voids, rng)
            if assigned is None:
                raise RuntimeError("No valid determinization exists for this observation.")
            results.append(_make_state(assigned[p0], assigned[p1], assigned[p2]))

        return results


def _sample_backtracking(
    unseen: list[int],
    others: list[int],
    needed: dict[int, int],
    voids: tuple[tuple[bool, ...], ...],
    rng: random.Random,
) -> dict[int, list[int]] | None:
    """Constraint-aware randomized assignment when void constraints are tight."""
    cards_with_options = []
    for c in unseen:
        s = card_suit(c)
        eligible = [p for p in others if not voids[p][s] and needed[p] > 0]
        cards_with_options.append((len(eligible), rng.random(), c))
    cards_with_options.sort()
    ordered_cards = [c for _, _, c in cards_with_options]

    remaining = dict(needed)
    deal: dict[int, list[int]] = {p: [] for p in others}

    def backtrack(i: int) -> bool:
        if i == len(ordered_cards):
            return True
        card = ordered_cards[i]
        suit = card_suit(card)
        candidates = [p for p in others if remaining[p] > 0 and not voids[p][suit]]
        rng.shuffle(candidates)
        for p in candidates:
            deal[p].append(card)
            remaining[p] -= 1
            if backtrack(i + 1):
                return True
            remaining[p] += 1
            deal[p].pop()
        return False

    return deal if backtrack(0) else None

"""L3-Pro: Zero-ML Hearts-Specialist Engine (5 Independent Modular Upgrades).

100% zero ML / zero training time — designed to benchmark how high classic
domain-engineered Hearts search can climb and measure each addition independently:
  1. ``use_smart_rollout``: Fast C bitboard Smart-Light playouts (~10% eps noise)
  2. ``pass_mode``:
       - ``"mcts"``: vanilla random-rollout passing
       - ``"smart_v2"``: instant human-tuned SmartV2 passing
       - ``"rollout"``: top-20 candidate combos verified by paired C Smart-Light rollouts
  3. ``use_epistemic``: Hearts negative-evidence & received-pass card-counting determinizer
  4. ``endgame_trick`` + ``use_fast_maxn``: Exact Hearts-pruned Max^n (adjacent-card equiv +
     0-pts cutoff + moon-impossible upper bound), pushing exact play up to Trick 7!
  5. ``use_late_match_moon``: Late-match-only (>= 75 pts) 100-pt utility + rollout moon defense
"""

from __future__ import annotations

import itertools
import random

import numpy as np

from hearts_ai.agents.base import Agent
from hearts_ai.agents.heuristic_bot import (
    ACE_OF_SPADES,
    KING_OF_SPADES,
    QUEEN_OF_SPADES,
    _smart_v2_choose_pass_set,
)
from hearts_ai.c_backend import c_ismcts_pass_act, c_l3_gm_act, c_l3_pro_act, c_l3_pro_pass_plan
from hearts_ai.cards import CLUBS, DIAMONDS, HEARTS, SPADES, card_rank, card_suit
from hearts_ai.engine import Observation


def extract_hearts_epistemic_clues(obs: Observation) -> tuple[np.ndarray, np.ndarray]:
    """Derive 100% legal card-counting clues (unlikely_cards[4], likely_voids[4]) from obs."""
    unlikely = np.zeros(4, dtype=np.uint64)
    likely_voids = np.zeros(4, dtype=np.uint8)
    me = obs.player
    q_bit = np.uint64(1 << QUEEN_OF_SPADES)
    ak_bits = np.uint64((1 << KING_OF_SPADES) | (1 << ACE_OF_SPADES))

    # 1. Clue from the 3 cards passed TO me (from_seat = (me - pass_direction) & 3)
    if obs.pass_direction != 0 and obs.received_cards:
        src = (me - obs.pass_direction) & 3
        by_suit: dict[int, list[int]] = {s: [] for s in range(4)}
        for c in obs.received_cards:
            by_suit[card_suit(c)].append(c)
        # Passing >= 2 cards of Clubs/Diamonds incl. a non-honor strongly signals a void!
        for s in (CLUBS, DIAMONDS):
            if len(by_suit[s]) >= 2 and any(card_rank(c) < 9 for c in by_suit[s]):
                likely_voids[src] |= np.uint8(1 << s)
        # Passing A♠/K♠ without Q♠ strongly signals short Spades (unlikely to hold Q♠)
        if (ACE_OF_SPADES in obs.received_cards or KING_OF_SPADES in obs.received_cards) and (
            QUEEN_OF_SPADES not in obs.received_cards
        ):
            unlikely[src] |= q_bit

    # 2. Negative evidence from completed tricks + current trick (ignore Trick 0 — no points allowed!)
    q_played = False
    all_tricks = list(obs.trick_history)
    if obs.current_trick:
        all_tricks.append(obs.current_trick)

    for t_idx, trick in enumerate(all_tricks):
        if not trick:
            continue
        lead_p, lead_c = trick[0]
        led_suit = card_suit(lead_c)

        # Voluntarily leading a low Spade while Q♠ is still live -> unlikely to hold A♠/K♠
        if not q_played and lead_p != me and led_suit == SPADES and card_rank(lead_c) < 10:
            unlikely[lead_p] |= ak_bits

        for p, c in trick:
            if c == QUEEN_OF_SPADES:
                q_played = True
            if t_idx == 0 or p == me or p == lead_p:
                continue
            # Opponent failed to follow led_suit on Trick >= 1!
            if card_suit(c) != led_suit and not q_played:
                # If they didn't dump Q♠ while void (and don't have >= 10 pts suggesting a moon run),
                # they almost certainly do NOT hold Q♠!
                if c != QUEEN_OF_SPADES and obs.scores[p] < 10:
                    unlikely[p] |= q_bit
                    # If they didn't dump A♠/K♠ or high Heart (J♥+) either -> unlikely A♠/K♠ too!
                    if c not in (ACE_OF_SPADES, KING_OF_SPADES) and not (
                        card_suit(c) == HEARTS and card_rank(c) >= 9
                    ):
                        unlikely[p] |= ak_bits

    return unlikely, likely_voids


def generate_candidate_pass_masks(hand: tuple[int, ...], max_cands: int = 24) -> list[int]:
    """Generate ~15-24 strong strategic 3-card pass candidates (voids + Spade/Honor dumps + moon)."""
    cards = sorted(hand)
    by_suit: dict[int, list[int]] = {s: [] for s in range(4)}
    for c in cards:
        by_suit[card_suit(c)].append(c)

    masks: list[int] = []
    seen: set[int] = set()

    def add_cards(cs: list[int] | tuple[int, ...]) -> None:
        if len(cs) != 3:
            return
        m = (1 << cs[0]) | (1 << cs[1]) | (1 << cs[2])
        if m not in seen:
            seen.add(m)
            masks.append(m)

    # 1. Always include SmartV2's choice first
    sv2_cards, _ = _smart_v2_choose_pass_set(hand)
    add_cards(sv2_cards)

    # 2. Top danger cards (for filling 1- or 2-card void combos)
    def card_danger(c: int) -> float:
        s, r = card_suit(c), card_rank(c)
        if c == QUEEN_OF_SPADES:
            return 100.0
        if s == SPADES and r >= 11:
            return 85.0 + r
        if s == HEARTS:
            return 40.0 + 3.0 * r
        return 25.0 + 2.2 * r

    top_danger = sorted(cards, key=card_danger, reverse=True)
    add_cards(top_danger[:3])

    # 3. All clean 1-, 2-, and 3-card voids in Clubs/Diamonds/Spades paired with top danger cards
    for s in (CLUBS, DIAMONDS, SPADES):
        sc = by_suit[s]
        if len(sc) == 3:
            add_cards(sc)
        elif len(sc) == 2:
            rem = [c for c in top_danger if c not in sc]
            for extra in rem[:4]:
                add_cards(sc + [extra])
        elif len(sc) == 1:
            rem = [c for c in top_danger if c not in sc]
            for a, b in itertools.combinations(rem[:5], 2):
                add_cards(sc + [a, b])

    # 4. Also test passing Q♠+K♠+A♠ combos or keeping Q♠ when holding >=3 Spades
    sp = by_suit[SPADES]
    if QUEEN_OF_SPADES in sp:
        rem = [c for c in top_danger if c != QUEEN_OF_SPADES]
        for a, b in itertools.combinations(rem[:4], 2):
            add_cards([QUEEN_OF_SPADES, a, b])

    # 5. Moon-shot candidate: 3 lowest non-Hearts
    non_h = sorted([c for c in cards if card_suit(c) != HEARTS], key=card_rank)
    if len(non_h) >= 3:
        add_cards(non_h[:3])

    return masks[:max_cands]


class L3ProHeartsAgent(Agent):
    """Modular Zero-ML Hearts-Specialist Bot for isolating each domain-specific upgrade."""

    def __init__(
        self,
        num_iterations: int = 4000,
        *,
        exploration: float = 0.7,
        use_smart_rollout: bool = False,
        pass_mode: str = "mcts",  # "mcts" | "smart_v2" | "rollout"
        pass_worlds: int = 24,
        use_epistemic: bool = False,
        epistemic_k: int = 6,
        endgame_trick: int = 13,
        endgame_worlds: int = 32,
        use_fast_maxn: bool = True,
        use_late_match_moon: bool = False,
        name: str | None = None,
    ) -> None:
        self.num_iterations = num_iterations
        self.exploration = exploration
        self.use_smart_rollout = use_smart_rollout
        self.pass_mode = pass_mode
        self.pass_worlds = pass_worlds
        self.use_epistemic = use_epistemic
        self.epistemic_k = epistemic_k if use_epistemic else 1
        self.endgame_trick = endgame_trick
        self.endgame_worlds = endgame_worlds
        self.use_fast_maxn = use_fast_maxn
        self.use_late_match_moon = use_late_match_moon
        self._cached_pass_plan: list[int] = []

        if name is not None:
            self.name = name
        else:
            tags = [f"N={num_iterations}"]
            if use_smart_rollout:
                tags.append("SmartRoll")
            if pass_mode != "mcts":
                tags.append(f"Pass={pass_mode}")
            if use_epistemic:
                tags.append("Epistemic")
            if endgame_trick < 13:
                tags.append(f"FastMaxn@{endgame_trick}")
            if use_late_match_moon:
                tags.append("LateMU+Moon")
            self.name = f"L3-Pro({','.join(tags)})"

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
            if self.pass_mode == "mcts":
                return c_ismcts_pass_act(
                    obs, self.num_iterations, self.exploration, rng.randrange(1 << 62)
                )
            if not obs.pending_pass:
                if self.pass_mode == "smart_v2":
                    plan, _ = _smart_v2_choose_pass_set(obs.hand)
                    self._cached_pass_plan = plan
                else:
                    cands = generate_candidate_pass_masks(obs.hand, max_cands=20)
                    self._cached_pass_plan = c_l3_pro_pass_plan(
                        obs,
                        cands,
                        num_worlds=self.pass_worlds,
                        use_late_match=self.use_late_match_moon,
                        seed=rng.randrange(1 << 62),
                    )
            for c in self._cached_pass_plan:
                if c in legal:
                    return c
            plan, _ = _smart_v2_choose_pass_set(obs.hand)
            for c in plan:
                if c in legal:
                    return c
            return legal[0]

        if self.use_epistemic:
            unlikely, likely_voids = extract_hearts_epistemic_clues(obs)
        else:
            unlikely = np.zeros(4, dtype=np.uint64)
            likely_voids = np.zeros(4, dtype=np.uint8)

        return c_l3_pro_act(
            obs,
            unlikely,
            likely_voids,
            self.num_iterations,
            exploration=self.exploration,
            use_smart_rollout=self.use_smart_rollout,
            epistemic_k=self.epistemic_k,
            endgame_trick=self.endgame_trick,
            endgame_worlds=self.endgame_worlds,
            use_fast_maxn=self.use_fast_maxn,
            use_late_match_moon=self.use_late_match_moon,
            seed=rng.randrange(1 << 62),
        )


def extract_unlikely_q_seats_mask(obs: Observation) -> int:
    """Return 4-bit mask of opponents who almost certainly do NOT hold Q♠."""
    unlikely, _ = extract_hearts_epistemic_clues(obs)
    q_bit = np.uint64(1 << QUEEN_OF_SPADES)
    mask = 0
    for p in range(4):
        if p != obs.player and (unlikely[p] & q_bit):
            mask |= 1 << p
    return mask


class L3GrandmasterHeartsAgent(Agent):
    """Zero-ML Classic Grandmaster Hearts Engine (4 independent upgrades on L3-Pro-Clean).

    Baseline (all flags off) = ``L3-Pro-Clean`` (Smart-Light Rollout + SmartV2 Pass).
    Toggleable upgrades:
      1. ``eval_blend``: ~60ns Omniscient Static Hearts Evaluator blended with rollout
      2. ``use_heuristic_puct``: PUCT tree with Hearts Heuristic Move Priors
      3. ``use_moon_rollout``: Moon-Shooter + Moon-Blocker inside rollouts
      4. ``use_q_filter`` + ``endgame_trick``: 0-cost Q♠ negative-evidence filter + Exact FastMaxn@9
    """

    def __init__(
        self,
        num_iterations: int = 2000,
        *,
        exploration: float = 0.7,
        eval_blend: float = 0.0,
        use_heuristic_puct: bool = False,
        use_moon_rollout: bool = False,
        use_q_filter: bool = False,
        endgame_trick: int = 13,
        endgame_worlds: int = 32,
        name: str | None = None,
    ) -> None:
        self.num_iterations = num_iterations
        self.exploration = exploration
        self.eval_blend = eval_blend
        self.use_heuristic_puct = use_heuristic_puct
        self.use_moon_rollout = use_moon_rollout
        self.use_q_filter = use_q_filter
        self.endgame_trick = endgame_trick
        self.endgame_worlds = endgame_worlds
        self._cached_pass_plan: list[int] = []

        if name is not None:
            self.name = name
        else:
            tags = [f"N={num_iterations}"]
            if eval_blend > 0:
                tags.append(f"Eval={eval_blend:g}")
            if use_heuristic_puct:
                tags.append("H-PUCT")
            if use_moon_rollout:
                tags.append("MoonRoll")
            if use_q_filter:
                tags.append("QFilter")
            if endgame_trick < 13:
                tags.append(f"Maxn@{endgame_trick}")
            self.name = f"L3-GM({','.join(tags)})"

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
            if not obs.pending_pass:
                plan, _ = _smart_v2_choose_pass_set(obs.hand)
                self._cached_pass_plan = plan
            for c in self._cached_pass_plan:
                if c in legal:
                    return c
            plan, _ = _smart_v2_choose_pass_set(obs.hand)
            for c in plan:
                if c in legal:
                    return c
            return legal[0]

        q_mask = extract_unlikely_q_seats_mask(obs) if self.use_q_filter else 0
        return c_l3_gm_act(
            obs,
            q_mask,
            self.num_iterations,
            exploration=self.exploration,
            eval_blend=self.eval_blend,
            use_heuristic_puct=self.use_heuristic_puct,
            use_moon_rollout=self.use_moon_rollout,
            use_q_filter=self.use_q_filter,
            endgame_trick=self.endgame_trick,
            endgame_worlds=self.endgame_worlds,
            seed=rng.randrange(1 << 62),
        )

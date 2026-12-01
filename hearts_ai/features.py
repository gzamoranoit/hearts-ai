"""Generic card-game feature encoding and dataset collection for Level 4+ ML.

Zero Hearts-specific strategy is engineered here—only raw, seat-relative facts
from ``Observation`` + the candidate card ``action``:

State vector (179 floats):
  [  0 :  52]  my hand (binary mask)
  [ 52 : 104]  cards already played earlier (binary mask)
  [104 : 156]  cards currently on the table in this trick (binary mask)
  [156 : 160]  led suit one-hot (all 0 if leading)
  [160]        trick_index / 12.0  (progress through the hand, 0..1)
  [161]        len(current_trick) / 3.0  (seat position in trick: 1st..4th)
  [162]        hearts_broken (0.0 or 1.0)
  [163 : 167]  current scores / 26.0, rotated relative to me: [me, left, across, right]
  [167 : 179]  opponent voids (3 opponents x 4 suits), rotated: [left, across, right]

State-action vector (231 floats):
  [  0 : 179]  state vector above
  [179 : 231]  candidate card `action` (52-dim one-hot)
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from hearts_ai.cards import NUM_CARDS, NUM_SUITS, card_suit
from hearts_ai.engine import MAX_HAND_POINTS, NUM_PLAYERS, GameState, HeartsEngine, Observation

if TYPE_CHECKING:
    from hearts_ai.agents.base import Agent

NUM_STATE_FEATURES = 179
NUM_CRITIC_FEATURES = NUM_STATE_FEATURES + 3 * NUM_CARDS  # 335 (obs + 3 hidden hands)
NUM_FEATURES = NUM_STATE_FEATURES + NUM_CARDS  # 231
NUM_PASS_STATE_FEATURES = 289  # 179 basic + 52 passed/pending + 52 received + 4 dir + 1 phase + 1 pending_frac
NUM_VPASS_FEATURES = 108  # 52 kept_10 + 52 passed_3 + 4 pass_dir one-hot

# Rich per-seat memory encoding (shared by ResNet-CTDE and 4x13 CardCNN-CTDE):
#   8 card planes (8 x 52 = 416 floats, directly reshapable to (8, 4, 13)):
#     0: my hand
#     1..3: current trick cards played by [left, across, right]
#     4..7: earlier trick history played by [me, left, across, right]
#   + 23 global context scalars (4 led_suit + 3 progress/pos/broken + 4 scores + 12 voids)
NUM_RICH_CARD_CHANNELS = 8
NUM_RICH_SCALARS = 23
NUM_RICH_STATE_FEATURES = NUM_RICH_CARD_CHANNELS * NUM_CARDS + NUM_RICH_SCALARS  # 439
NUM_RICH_CRITIC_CHANNELS = NUM_RICH_CARD_CHANNELS + 3  # 11 (+ 3 hidden hands)
NUM_RICH_CRITIC_FEATURES = NUM_RICH_CRITIC_CHANNELS * NUM_CARDS + NUM_RICH_SCALARS  # 595

# Action-history sequence vocabulary:
#   0      = BOS / empty history token (always at sequence position 0)
#   1..208 = rel_seat * 52 + card_id + 1  (rel_seat in 0..3 relative to active player)
HISTORY_VOCAB_SIZE = NUM_PLAYERS * NUM_CARDS + 1  # 209
MAX_HISTORY_LEN = 52


def encode_history_tokens_from_obs(obs: Observation) -> np.ndarray:
    """Build causal token sequence [BOS, ev_0, ..., ev_{ply-1}] for ``obs.player``."""
    me = obs.player
    toks = [0]
    for trick in obs.trick_history:
        for p, c in trick:
            toks.append(((p - me) & 3) * NUM_CARDS + c + 1)
    for p, c in obs.current_trick:
        toks.append(((p - me) & 3) * NUM_CARDS + c + 1)
    return np.asarray(toks, dtype=np.int64)


def encode_history_tokens_from_game(state: GameState, player: int) -> np.ndarray:
    """Build causal token sequence [BOS, ev_0, ..., ev_{ply-1}] directly from ``GameState``."""
    toks = [0]
    for trick in state.trick_history:
        for p, c in trick:
            toks.append(((p - player) & 3) * NUM_CARDS + c + 1)
    for p, c in state.current_trick:
        toks.append(((p - player) & 3) * NUM_CARDS + c + 1)
    return np.asarray(toks, dtype=np.int64)


_INV_12 = 1.0 / 12.0
_INV_3 = 1.0 / 3.0
_INV_26 = 1.0 / float(MAX_HAND_POINTS)


def encode_state_into(state: GameState, player: int, out: np.ndarray) -> None:
    """Zero-allocation direct encoder from ``GameState`` into a 179-float buffer."""
    out.fill(0.0)
    for c in state.hands[player]:
        out[c] = 1.0
    for c in state.played_cards:
        out[52 + c] = 1.0
    trick = state.current_trick
    if trick:
        for _, c in trick:
            out[104 + c] = 1.0
        out[156 + (trick[0][1] // 13)] = 1.0

    out[160] = state.trick_index * _INV_12
    out[161] = len(trick) * _INV_3
    if state.hearts_broken:
        out[162] = 1.0

    scores = state.scores
    out[163] = scores[player] * _INV_26
    s1 = (player + 1) & 3
    s2 = (player + 2) & 3
    s3 = (player + 3) & 3
    out[164] = scores[s1] * _INV_26
    out[165] = scores[s2] * _INV_26
    out[166] = scores[s3] * _INV_26

    voids = state.voids
    v1, v2, v3 = voids[s1], voids[s2], voids[s3]
    for s in range(NUM_SUITS):
        if v1[s]:
            out[167 + s] = 1.0
        if v2[s]:
            out[171 + s] = 1.0
        if v3[s]:
            out[175 + s] = 1.0


def encode_critic_into(
    state: GameState,
    player: int,
    out: np.ndarray,
    actor_vec: np.ndarray | None = None,
) -> None:
    """Zero-allocation CTDE Omniscient Coach encoder (335 floats) directly from ``GameState``."""
    if actor_vec is not None:
        out[:NUM_STATE_FEATURES] = actor_vec
        out[NUM_STATE_FEATURES:].fill(0.0)
    else:
        encode_state_into(state, player, out[:NUM_STATE_FEATURES])
        out[NUM_STATE_FEATURES:].fill(0.0)

    hands = state.hands
    for opp_idx in range(3):
        seat = (player + opp_idx + 1) & 3
        base = NUM_STATE_FEATURES + opp_idx * NUM_CARDS
        for c in hands[seat]:
            out[base + c] = 1.0


def encode_rich_state_into(state: GameState, player: int, out: np.ndarray) -> None:
    """Zero-allocation rich per-seat encoder (439 floats) directly from ``GameState``."""
    out.fill(0.0)
    for c in state.hands[player]:
        out[c] = 1.0

    trick = state.current_trick
    for p, c in trick:
        offset = (p - player) & 3
        if offset != 0:
            out[offset * NUM_CARDS + c] = 1.0

    for past_trick in state.trick_history:
        for p, c in past_trick:
            offset = (p - player) & 3
            out[(4 + offset) * NUM_CARDS + c] = 1.0

    s_base = NUM_RICH_CARD_CHANNELS * NUM_CARDS  # 416
    if trick:
        out[s_base + (trick[0][1] // 13)] = 1.0
    out[s_base + 4] = state.trick_index * _INV_12
    out[s_base + 5] = len(trick) * _INV_3
    if state.hearts_broken:
        out[s_base + 6] = 1.0

    scores = state.scores
    s1 = (player + 1) & 3
    s2 = (player + 2) & 3
    s3 = (player + 3) & 3
    out[s_base + 7] = scores[player] * _INV_26
    out[s_base + 8] = scores[s1] * _INV_26
    out[s_base + 9] = scores[s2] * _INV_26
    out[s_base + 10] = scores[s3] * _INV_26

    voids = state.voids
    v1, v2, v3 = voids[s1], voids[s2], voids[s3]
    for s in range(NUM_SUITS):
        if v1[s]:
            out[s_base + 11 + s] = 1.0
        if v2[s]:
            out[s_base + 15 + s] = 1.0
        if v3[s]:
            out[s_base + 19 + s] = 1.0


def encode_rich_critic_into(
    state: GameState,
    player: int,
    out: np.ndarray,
    rich_vec: np.ndarray | None = None,
) -> None:
    """Zero-allocation rich CTDE encoder (595 floats) directly from ``GameState``."""
    card_end = NUM_RICH_CARD_CHANNELS * NUM_CARDS  # 416
    critic_card_end = NUM_RICH_CRITIC_CHANNELS * NUM_CARDS  # 572
    if rich_vec is None:
        rich_vec = np.empty(NUM_RICH_STATE_FEATURES, dtype=np.float32)
        encode_rich_state_into(state, player, rich_vec)

    out[:card_end] = rich_vec[:card_end]
    out[card_end:critic_card_end].fill(0.0)
    hands = state.hands
    for opp_idx in range(3):
        seat = (player + opp_idx + 1) & 3
        base = card_end + opp_idx * NUM_CARDS
        for c in hands[seat]:
            out[base + c] = 1.0
    out[critic_card_end:] = rich_vec[card_end:]


def encode_state(obs: Observation) -> np.ndarray:
    """Encode an Observation into a 179-float seat-relative feature vector."""
    x = np.zeros(NUM_STATE_FEATURES, dtype=np.float32)

    # 1. Binary 52-card masks
    for c in obs.hand:
        x[c] = 1.0
    for c in obs.played_cards:
        x[52 + c] = 1.0
    trick = obs.current_trick
    if trick:
        for _, c in trick:
            x[104 + c] = 1.0
        x[156 + (trick[0][1] // 13)] = 1.0

    # 3. Public scalars
    x[160] = obs.trick_index * _INV_12
    x[161] = len(trick) * _INV_3
    if obs.hearts_broken:
        x[162] = 1.0

    # 4. Scores rotated relative to active player: [me, left, across, right]
    me = obs.player
    scores = obs.scores
    s1 = (me + 1) & 3
    s2 = (me + 2) & 3
    s3 = (me + 3) & 3
    x[163] = scores[me] * _INV_26
    x[164] = scores[s1] * _INV_26
    x[165] = scores[s2] * _INV_26
    x[166] = scores[s3] * _INV_26

    # 5. Opponent voids rotated relative to me: [left, across, right]
    voids = obs.voids
    v1, v2, v3 = voids[s1], voids[s2], voids[s3]
    for s in range(NUM_SUITS):
        if v1[s]:
            x[167 + s] = 1.0
        if v2[s]:
            x[171 + s] = 1.0
        if v3[s]:
            x[175 + s] = 1.0

    return x


def encode_critic_state(state: GameState, player: int) -> np.ndarray:
    """Omniscient Coach encoding (335 floats) for Centralized Training (CTDE).

    Combines the fair 179-float Observation with the 3 opponents' hidden hands
    rotated relative to ``player``: [left_hand, across_hand, right_hand].
    Used ONLY by the Critic during training — NEVER seen by the Actor!
    """
    x = np.empty(NUM_CRITIC_FEATURES, dtype=np.float32)
    encode_critic_into(state, player, x)
    return x


def encode_rich_state(obs: Observation) -> np.ndarray:
    """Encode Observation with per-seat card memory (439 floats = 8x52 planes + 23 scalars)."""
    x = np.zeros(NUM_RICH_STATE_FEATURES, dtype=np.float32)
    me = obs.player

    # Plane 0: my hand
    for c in obs.hand:
        x[c] = 1.0

    # Planes 1..3: current trick cards split by relative seat [left=1, across=2, right=3]
    trick = obs.current_trick
    for p, c in trick:
        offset = (p - me) & 3
        if offset != 0:
            x[offset * NUM_CARDS + c] = 1.0

    # Planes 4..7: completed trick history split by relative seat [me=0, left=1, across=2, right=3]
    for past_trick in obs.trick_history:
        for p, c in past_trick:
            offset = (p - me) & 3
            x[(4 + offset) * NUM_CARDS + c] = 1.0

    # 23 global context scalars starting at index 416
    s_base = NUM_RICH_CARD_CHANNELS * NUM_CARDS
    if trick:
        x[s_base + (trick[0][1] // 13)] = 1.0
    x[s_base + 4] = obs.trick_index * _INV_12
    x[s_base + 5] = len(trick) * _INV_3
    if obs.hearts_broken:
        x[s_base + 6] = 1.0

    scores = obs.scores
    s1 = (me + 1) & 3
    s2 = (me + 2) & 3
    s3 = (me + 3) & 3
    x[s_base + 7] = scores[me] * _INV_26
    x[s_base + 8] = scores[s1] * _INV_26
    x[s_base + 9] = scores[s2] * _INV_26
    x[s_base + 10] = scores[s3] * _INV_26

    voids = obs.voids
    v1, v2, v3 = voids[s1], voids[s2], voids[s3]
    for s in range(NUM_SUITS):
        if v1[s]:
            x[s_base + 11 + s] = 1.0
        if v2[s]:
            x[s_base + 15 + s] = 1.0
        if v3[s]:
            x[s_base + 19 + s] = 1.0

    return x


def encode_rich_critic_state(state: GameState, player: int) -> np.ndarray:
    """Omniscient Coach rich encoding (595 floats = 11x52 card planes + 23 scalars).

    Layout keeps ALL 11 card planes contiguous [0:572] followed by the 23 scalars
    [572:595], so both ResNet and CardCNN critics can slice planes cleanly!
    """
    x = np.empty(NUM_RICH_CRITIC_FEATURES, dtype=np.float32)
    encode_rich_critic_into(state, player, x)
    return x


def encode_pass_state_into(state: GameState, player: int, out: np.ndarray) -> None:
    """Zero-allocation Full-Pass Hearts encoder (289 floats) directly from ``GameState``."""
    encode_state_into(state, player, out[:NUM_STATE_FEATURES])
    out[NUM_STATE_FEATURES:].fill(0.0)
    if state.phase == "pass":
        for c in state.pending_passes[player]:
            out[179 + c] = 1.0
        out[287] = 1.0
        out[288] = len(state.pending_passes[player]) * _INV_3
    else:
        for c in state.passed_cards[player]:
            out[179 + c] = 1.0
        for c in state.received_cards[player]:
            out[231 + c] = 1.0
    if 0 <= state.pass_direction < 4:
        out[283 + state.pass_direction] = 1.0


def encode_pass_state(obs: Observation) -> np.ndarray:
    """Encode an ``Observation`` into the 289-float Full-Pass state vector."""
    x = np.zeros(NUM_PASS_STATE_FEATURES, dtype=np.float32)
    x[:NUM_STATE_FEATURES] = encode_state(obs)
    if obs.phase == "pass":
        for c in obs.pending_pass:
            x[179 + c] = 1.0
        x[287] = 1.0
        x[288] = len(obs.pending_pass) * _INV_3
    else:
        for c in obs.passed_cards:
            x[179 + c] = 1.0
        for c in obs.received_cards:
            x[231 + c] = 1.0
    if 0 <= obs.pass_direction < 4:
        x[283 + obs.pass_direction] = 1.0
    return x


_COMBO_13_3 = np.array(
    [(i, j, k) for i in range(13) for j in range(i + 1, 13) for k in range(j + 1, 13)],
    dtype=np.int64,
)  # shape (286, 3)


def encode_vpass_batch(
    hand: list[int] | tuple[int, ...], pass_direction: int
) -> tuple[np.ndarray, np.ndarray]:
    """Encode all C(13,3)=286 pass combos for a 13-card hand into (286, 108) float32.

    Returns ``(feats_286_108, combos_cards_286_3)``.
    Layout: [0:52] kept 10 cards, [52:104] passed 3 cards, [104:108] pass_dir one-hot.
    """
    cards = np.asarray(sorted(hand), dtype=np.int64)
    assert cards.shape[0] == 13, f"Expected 13 cards, got {cards.shape[0]}"
    combos_cards = cards[_COMBO_13_3]  # (286, 3)
    x = np.zeros((286, NUM_VPASS_FEATURES), dtype=np.float32)
    x[:, cards] = 1.0
    rows = np.arange(286)[:, None]
    x[rows, combos_cards] = 0.0          # remove 3 passed cards from kept_10
    x[rows, 52 + combos_cards] = 1.0     # mark 3 passed cards in passed_3
    if 0 <= pass_direction < 4:
        x[:, 104 + pass_direction] = 1.0
    return x, combos_cards


def encode_state_action(obs: Observation, action: int) -> np.ndarray:
    """Encode (Observation, candidate card) into a 231-float vector."""
    x = np.zeros(NUM_FEATURES, dtype=np.float32)
    x[:NUM_STATE_FEATURES] = encode_state(obs)
    x[NUM_STATE_FEATURES + action] = 1.0
    return x


def encode_legal_batch(obs: Observation, legal_cards: list[int]) -> np.ndarray:
    """Build a (len(legal_cards), 231) batch for fast single-call inference."""
    state_vec = encode_state(obs)
    batch = np.zeros((len(legal_cards), NUM_FEATURES), dtype=np.float32)
    batch[:, :NUM_STATE_FEATURES] = state_vec
    for row, card in enumerate(legal_cards):
        batch[row, NUM_STATE_FEATURES + card] = 1.0
    return batch


def collect_dataset(
    agent_fn: Callable[[], Agent],
    num_hands: int = 2000,
    seed: int = 42,
    skip_forced: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate ``num_hands`` full hands and collect (X, y) supervised rows.

    Each row is a decision (obs, action_taken) paired with that player's final
    penalty score ``y`` in ``[0, 26]`` at the end of the hand.
    """
    rng = random.Random(seed)
    agents = [agent_fn() for _ in range(NUM_PLAYERS)]

    rows_x: list[np.ndarray] = []
    rows_y: list[float] = []

    for _ in range(num_hands):
        state = HeartsEngine.reset(rng=rng)
        hand_records: list[tuple[int, np.ndarray]] = []

        while not state.done:
            obs = HeartsEngine.observe(state)
            mask = HeartsEngine.legal_actions(state)
            legal_count = sum(mask)
            action = agents[state.current_player].act(obs, mask, rng)

            if not skip_forced or legal_count > 1:
                hand_records.append((obs.player, encode_state_action(obs, action)))

            HeartsEngine.step(state, action)

        # Label every decision from this hand with that player's final hand score
        final_scores = state.scores
        for player, feat in hand_records:
            rows_x.append(feat)
            rows_y.append(float(final_scores[player]))

    X = np.vstack(rows_x)
    y = np.array(rows_y, dtype=np.float32)
    return X, y

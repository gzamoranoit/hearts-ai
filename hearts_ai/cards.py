"""Card encoding utilities for a standard 52-card deck.

Each card is an integer in ``0..51``:
- ``suit = card // 13`` -> 0: Clubs (♣), 1: Diamonds (♦), 2: Spades (♠), 3: Hearts (♥)
- ``rank = card % 13``  -> 0: 2, 1: 3, ..., 8: 10, 9: J, 10: Q, 11: K, 12: A

Using dense integers 0..51 makes cards map directly to 52-element action masks
and binary feature vectors for search and machine learning later.
"""

from __future__ import annotations

from collections.abc import Iterable

NUM_SUITS = 4
NUM_RANKS = 13
NUM_CARDS = 52

CLUBS = 0
DIAMONDS = 1
SPADES = 2
HEARTS = 3

SUIT_SYMBOLS = ("♣", "♦", "♠", "♥")
RANK_SYMBOLS = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")


def make_card(suit: int, rank: int) -> int:
    """Create a card ID (0..51) from suit (0..3) and rank (0..12)."""
    if not (0 <= suit < NUM_SUITS and 0 <= rank < NUM_RANKS):
        raise ValueError(f"Invalid suit={suit} or rank={rank}")
    return suit * NUM_RANKS + rank


TWO_OF_CLUBS = make_card(CLUBS, 0)       # 0
QUEEN_OF_SPADES = make_card(SPADES, 10)  # 36


def card_suit(card: int) -> int:
    """Return suit index in 0..3."""
    return card // NUM_RANKS


def card_rank(card: int) -> int:
    """Return rank index in 0..12 (0 = Two, 12 = Ace)."""
    return card % NUM_RANKS


def card_points(card: int) -> int:
    """Return Hearts penalty points for a single card (0, 1, or 13)."""
    if card == QUEEN_OF_SPADES:
        return 13
    if card // NUM_RANKS == HEARTS:
        return 1
    return 0


def card_name(card: int) -> str:
    """Human-readable label like '2♣' or 'Q♠'."""
    return f"{RANK_SYMBOLS[card % NUM_RANKS]}{SUIT_SYMBOLS[card // NUM_RANKS]}"


def format_cards(cards: Iterable[int]) -> str:
    """Format a collection of cards sorted by suit then rank."""
    return " ".join(card_name(c) for c in sorted(cards))

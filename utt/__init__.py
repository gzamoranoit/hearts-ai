"""Universal Trick-Taking (UTT) — Parameterized Trick-Taking Engine & Rule-Conditioned AI."""

from utt.rules import (
    HEARTS_RULES,
    OMNIBUS_HEARTS_RULES,
    REVERSE_WHIST_RULES,
    SPADES_RULES,
    WHIST_RULES,
    TrickRules,
    is_held_out_rule,
    sample_training_rules,
)

__all__ = [
    "TrickRules",
    "HEARTS_RULES",
    "OMNIBUS_HEARTS_RULES",
    "WHIST_RULES",
    "SPADES_RULES",
    "REVERSE_WHIST_RULES",
    "is_held_out_rule",
    "sample_training_rules",
]

"""Plackett-Luce 4-Player Elo Rating System & Mixed-Table Tournament Arena.

Mathematical model (exact multiplayer generalization of Chess Elo):
- Each player ``k`` has positive ticket weight ``w_k = 10^(R_k / 400)``.
- In a 4-player match finishing ``(r_1, r_2, r_3, r_4)``, the probability of
  that exact ranking is the sequential draw without replacement:
      P(r_1, r_2, r_3, r_4) = (w_{r1} / sum_{1..4}) * (w_{r2} / sum_{2..4}) * (w_{r3} / sum_{3..4})
- Maximum Likelihood Estimation uses Hunter's (2004) Minorization-Maximization (MM)
  algorithm with exact tie averaging across tie-consistent permutations.
- Uncertainty is quantified via non-parametric match-level bootstrapping (95% CI).
"""

from __future__ import annotations

import itertools
import math
import multiprocessing
import random
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from hearts_ai.agents.base import Agent
from hearts_ai.engine import MATCH_TARGET, NUM_PLAYERS
from hearts_ai.eval import _worker_init, play_match

ELO_SCALE = 400.0 / math.log(10.0)  # ~173.7178


@dataclass(frozen=True)
class MatchRecord:
    """One completed 4-player match record for Plackett-Luce rating estimation."""

    player_ids: tuple[int, int, int, int]  # indices into the arena's bot list
    final_scores: tuple[int, int, int, int]  # lower = better
    hands_played: int


@dataclass(frozen=True)
class EloEntry:
    """Summary leaderboard row for one bot in the Elo Arena."""

    bot_key: str
    bot_name: str
    elo: float
    elo_ci95: tuple[float, float]
    matches: int
    win_rate: float
    avg_rank: float
    avg_score: float


@dataclass(frozen=True)
class ArenaResult:
    """Full tournament leaderboard + raw match history."""

    entries: tuple[EloEntry, ...]
    anchor_key: str
    anchor_elo: float
    total_matches: int
    avg_hands_per_match: float

    def summary(self) -> str:
        lines = [
            f"4-Player Hearts Elo Arena (Plackett-Luce MLE | {self.total_matches} full 100-pt matches | "
            f"anchor: {self.anchor_key} = {self.anchor_elo:.0f} | avg {self.avg_hands_per_match:.1f} hands/match)",
            "",
            f"{'#':>2}  {'Bot':<28} {'Elo':>6} {'95% CI':>15} {'Matches':>7} {'Win%':>6} {'AvgRank':>8} {'AvgPts':>7}",
            "-" * 88,
        ]
        for rank, e in enumerate(self.entries, start=1):
            lo, hi = e.elo_ci95
            ci_str = f"[{lo:4.0f}, {hi:4.0f}]"
            lines.append(
                f"{rank:>2}  {e.bot_name:<28} {e.elo:>6.0f} {ci_str:>15} "
                f"{e.matches:>7} {100*e.win_rate:>5.1f}% {e.avg_rank:>8.2f} {e.avg_score:>7.1f}"
            )
        return "\n".join(lines)


def _expand_tie_rankings(
    player_ids: tuple[int, int, int, int],
    final_scores: tuple[int, int, int, int],
) -> list[tuple[tuple[int, int, int, int], float]]:
    """Expand a 4-player match score into equally weighted tie-consistent orderings."""
    # Group seats by identical score (sorted ascending = best first)
    groups: dict[int, list[int]] = {}
    for pid, sc in zip(player_ids, final_scores):
        groups.setdefault(sc, []).append(pid)

    ordered_groups = [groups[sc] for sc in sorted(groups.keys())]
    perms_per_group = [list(itertools.permutations(g)) for g in ordered_groups]
    expanded: list[tuple[int, int, int, int]] = []
    for combo in itertools.product(*perms_per_group):
        flat = tuple(p for grp in combo for p in grp)
        expanded.append(flat)  # type: ignore[arg-type]

    weight = 1.0 / len(expanded)
    return [(ranking, weight) for ranking in expanded]


def fit_plackett_luce_elo(
    records: list[MatchRecord],
    num_players: int,
    *,
    anchor_idx: int = 0,
    anchor_elo: float = 1000.0,
    prior: float = 1e-3,
    max_iters: int = 200,
    tol: float = 1e-8,
) -> np.ndarray:
    """Fit Plackett-Luce Elo ratings via Hunter's (2004) MM algorithm.

    Handles ties exactly by splitting match weight across tie-consistent permutations.
    """
    expanded_rankings: list[tuple[tuple[int, int, int, int], float]] = []
    wins_top3 = np.full(num_players, prior, dtype=np.float64)

    for rec in records:
        for ranking, weight in _expand_tie_rankings(rec.player_ids, rec.final_scores):
            expanded_rankings.append((ranking, weight))
            # Player placed 1st, 2nd, or 3rd -> contributes 1 numerator event per top-3 draw
            wins_top3[ranking[0]] += weight
            wins_top3[ranking[1]] += weight
            wins_top3[ranking[2]] += weight

    w = np.ones(num_players, dtype=np.float64)
    for _ in range(max_iters):
        denom = np.full(num_players, prior, dtype=np.float64)
        for (r0, r1, r2, r3), wt in expanded_rankings:
            s3 = w[r2] + w[r3]
            s2 = w[r1] + s3
            s1 = w[r0] + s2
            inv1 = wt / s1
            inv2 = wt / s2
            inv3 = wt / s3
            denom[r0] += inv1
            denom[r1] += inv1 + inv2
            denom[r2] += inv1 + inv2 + inv3
            denom[r3] += inv1 + inv2 + inv3

        w_new = wins_top3 / denom
        w_new /= np.mean(w_new)
        if float(np.max(np.abs(np.log(w_new) - np.log(w)))) < tol:
            w = w_new
            break
        w = w_new

    log_w = np.log(w)
    elos = anchor_elo + ELO_SCALE * (log_w - log_w[anchor_idx])
    return elos


def _run_arena_chunk(
    args: tuple[
        list[Callable[[], Agent]],
        list[tuple[int, tuple[int, int, int, int]]],
        int,
        int,
        bool,
    ],
) -> list[MatchRecord]:
    factories, scheduled, seed, target, enable_passing = args
    # Instantiate bots lazily inside each worker (4 separate instances per bot key if needed)
    cache: dict[tuple[int, int], Agent] = {}
    records: list[MatchRecord] = []

    for match_idx, seat_ids in scheduled:
        agents: list[Agent] = []
        for seat, bid in enumerate(seat_ids):
            key = (bid, seat)
            if key not in cache:
                cache[key] = factories[bid]()
            agents.append(cache[key])
        res = play_match(
            agents,
            target=target,
            enable_passing=enable_passing,
            seed=seed * 1_000_000 + match_idx,
        )
        records.append(
            MatchRecord(
                player_ids=seat_ids,
                final_scores=(
                    res.match_scores[0],
                    res.match_scores[1],
                    res.match_scores[2],
                    res.match_scores[3],
                ),
                hands_played=res.hands_played,
            )
        )
    return records


def run_elo_arena(
    bot_keys: list[str],
    bot_factories: dict[str, Callable[[], Agent]],
    *,
    num_matches: int = 200,
    anchor_key: str | None = None,
    anchor_elo: float = 1000.0,
    target: int = MATCH_TARGET,
    enable_passing: bool = True,
    seed: int = 42,
    workers: int = 1,
    bootstrap_samples: int = 200,
) -> ArenaResult:
    """Run a mixed-table 4-player 100-pt Hearts tournament and fit Plackett-Luce Elo."""
    m = len(bot_keys)
    if m < 2:
        raise ValueError("Elo Arena requires at least 2 bots.")

    if anchor_key is None:
        anchor_key = "dumb" if "dumb" in bot_keys else bot_keys[0]
    anchor_idx = bot_keys.index(anchor_key)

    factories = [bot_factories[k] for k in bot_keys]
    bot_names = [f().name for f in factories]

    # Balanced mixed-table scheduling: prioritize distinct 4-bot tables when >= 4 bots exist
    rng = random.Random(seed)
    scheduled: list[tuple[int, tuple[int, int, int, int]]] = []
    counts = [0] * m
    for match_idx in range(num_matches):
        if m >= NUM_PLAYERS:
            # Bias toward least-played bots so every bot plays a balanced number of matches
            order = sorted(range(m), key=lambda i: (counts[i], rng.random()))
            chosen = order[:NUM_PLAYERS]
            rng.shuffle(chosen)
        else:
            chosen = [rng.randrange(m) for _ in range(NUM_PLAYERS)]
            # Ensure at least 2 distinct bots per match
            if len(set(chosen)) == 1:
                chosen[0] = (chosen[0] + 1) % m
        for bid in chosen:
            counts[bid] += 1
        scheduled.append((match_idx, (chosen[0], chosen[1], chosen[2], chosen[3])))

    records: list[MatchRecord] = []
    if workers > 1 and num_matches >= workers:
        chunks = [scheduled[i::workers] for i in range(workers)]
        tasks = [
            (factories, ch, seed, target, enable_passing)
            for ch in chunks
            if ch
        ]
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=len(tasks), mp_context=ctx, initializer=_worker_init
        ) as pool:
            for chunk_recs in pool.map(_run_arena_chunk, tasks):
                records.extend(chunk_recs)
    else:
        records = _run_arena_chunk((factories, scheduled, seed, target, enable_passing))

    # Fit MLE Elo + bootstrap 95% CI
    elos = fit_plackett_luce_elo(records, m, anchor_idx=anchor_idx, anchor_elo=anchor_elo)

    boot_rng = np.random.default_rng(seed + 1337)
    n_rec = len(records)
    boot_elos = np.empty((bootstrap_samples, m), dtype=np.float64)
    for b in range(bootstrap_samples):
        idx = boot_rng.integers(0, n_rec, size=n_rec)
        sample = [records[int(i)] for i in idx]
        boot_elos[b] = fit_plackett_luce_elo(
            sample, m, anchor_idx=anchor_idx, anchor_elo=anchor_elo, max_iters=80, tol=1e-6
        )

    # Aggregate per-bot stats
    match_cnt = [0] * m
    win_sum = [0.0] * m
    rank_sum = [0.0] * m
    score_sum = [0.0] * m
    total_hands = 0

    for rec in records:
        total_hands += rec.hands_played
        low = min(rec.final_scores)
        n_winners = sum(1 for s in rec.final_scores if s == low)
        for bid, sc in zip(rec.player_ids, rec.final_scores):
            match_cnt[bid] += 1
            score_sum[bid] += sc
            if sc == low:
                win_sum[bid] += 1.0 / n_winners
            strictly_better = sum(1 for x in rec.final_scores if x < sc)
            tied = sum(1 for x in rec.final_scores if x == sc)
            rank_sum[bid] += 1.0 + strictly_better + 0.5 * (tied - 1)

    entries: list[EloEntry] = []
    for i in range(m):
        c = max(1, match_cnt[i])
        lo = float(np.percentile(boot_elos[:, i], 2.5))
        hi = float(np.percentile(boot_elos[:, i], 97.5))
        entries.append(
            EloEntry(
                bot_key=bot_keys[i],
                bot_name=bot_names[i],
                elo=float(elos[i]),
                elo_ci95=(lo, hi),
                matches=match_cnt[i],
                win_rate=win_sum[i] / c,
                avg_rank=rank_sum[i] / c,
                avg_score=score_sum[i] / c,
            )
        )

    entries.sort(key=lambda e: e.elo, reverse=True)
    return ArenaResult(
        entries=tuple(entries),
        anchor_key=anchor_key,
        anchor_elo=anchor_elo,
        total_matches=len(records),
        avg_hands_per_match=total_hands / max(1, len(records)),
    )

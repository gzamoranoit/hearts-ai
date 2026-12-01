"""Duplicate-deal (paired) and SPRT adaptive evaluators for low-variance benchmarks.

Why duplicate deals?
Card games have massive deal luck. If you evaluate Bot A vs Bot B on independent
random deals, noise can easily drown out a real +0.5 points/hand improvement.

Instead, for each deal in a fixed test set:
- We play the EXACT same 4 hands 4 times, rotating `challenger` into seats 0, 1, 2, 3
  against 3 copies of `baseline`.
- Because every card is held once by `challenger` and 3 times by `baseline`,
  the average score difference per deal cancels out almost all hand-strength luck!

Why SPRT (Sequential Probability Ratio Testing)?
Instead of guessing whether 100 or 400 deals is enough, ``evaluate_sprt`` runs
deals in parallel chunks with a persistent worker pool and stops as soon as the
paired difference decisively crosses the Wald LLR threshold — fast on blowouts,
thorough on close matches, and explicit about statistical significance!
"""

from __future__ import annotations

import math
import multiprocessing
import random
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from hearts_ai.agents.base import Agent
from hearts_ai.cards import NUM_CARDS
from hearts_ai.engine import (
    HAND_SIZE,
    MATCH_TARGET,
    NUM_PLAYERS,
    PASS_HOLD,
    HeartsEngine,
    pass_direction_for_hand,
)

try:
    from scipy.stats import t as _student_t
except ImportError:
    _student_t = None


def _two_sided_p_value(mean: float, se: float, n: int) -> float:
    """Two-sided p-value for paired mean difference vs 0."""
    if n <= 1 or se <= 0.0:
        return 1.0 if mean == 0.0 else 0.0
    t_stat = abs(mean) / se
    if _student_t is not None:
        return float(2.0 * _student_t.sf(t_stat, df=n - 1))
    # Normal fallback if scipy unavailable
    return float(math.erfc(t_stat / math.sqrt(2.0)))


@dataclass(frozen=True)
class EvalResult:
    """Summary statistics from a duplicate-deal evaluation."""

    challenger_name: str
    baseline_name: str
    num_deals: int
    total_hands: int
    challenger_mean: float
    baseline_mean: float
    # Negative diff is BETTER for challenger (fewer penalty points in Hearts!)
    diff_mean: float
    diff_se: float
    diff_ci95: tuple[float, float]
    challenger_moons: int
    baseline_moons: int
    p_value: float = 1.0

    @property
    def is_significant(self) -> bool:
        lo, hi = self.diff_ci95
        return (lo > 0.0) or (hi < 0.0)

    def summary(self) -> str:
        lo, hi = self.diff_ci95
        direction = "better" if self.diff_mean < 0 else "worse"
        if self.is_significant:
            verdict = f"SIGNIFICANT ({abs(self.diff_mean):.3f} pts {direction}, p={self.p_value:.4f})"
        else:
            verdict = f"NOT significant / statistical tie (p={self.p_value:.4f})"
        return (
            f"Duplicate-Deal Benchmark ({self.num_deals} deals = {self.total_hands} hands)\n"
            f"  Challenger [{self.challenger_name}]: {self.challenger_mean:.2f} pts/hand "
            f"(moons: {self.challenger_moons})\n"
            f"  Baseline   [{self.baseline_name}]: {self.baseline_mean:.2f} pts/hand "
            f"(moons: {self.baseline_moons})\n"
            f"  Paired diff (Challenger - Baseline): {self.diff_mean:+.3f} ± {1.96 * self.diff_se:.3f} "
            f"(95% CI [{lo:+.3f}, {hi:+.3f}]) -> {verdict}"
        )


@dataclass(frozen=True)
class SPRTResult:
    """Result from a Sequential Probability Ratio Test over duplicate deals."""

    eval_result: EvalResult
    status: str  # "H1_ACCEPTED" | "H0_ACCEPTED" | "INCONCLUSIVE"
    llr: float
    lower_bound: float
    upper_bound: float
    h0_diff: float
    h1_diff: float
    elapsed_s: float

    def summary(self) -> str:
        status_desc = {
            "H1_ACCEPTED": f"H1 ACCEPTED (Challenger improves >= {abs(self.h1_diff):.2f} pts/hand)",
            "H0_ACCEPTED": f"H0 ACCEPTED (Challenger failed to clear {self.h1_diff:+.2f} pts/hand)",
            "INCONCLUSIVE": "INCONCLUSIVE (reached max_deals before SPRT boundary)",
        }[self.status]
        return (
            f"{self.eval_result.summary()}\n"
            f"  SPRT [{self.h0_diff:+.2f} vs {self.h1_diff:+.2f}]: "
            f"LLR={self.llr:+.2f} (bounds [{self.lower_bound:+.2f}, {self.upper_bound:+.2f}]) "
            f"-> {status_desc} ({self.elapsed_s:.1f}s)"
        )


def generate_deals(num_deals: int, seed: int = 42) -> list[list[list[int]]]:
    """Generate a reproducible suite of 4-player deals."""
    rng = random.Random(seed)
    deals: list[list[list[int]]] = []
    for _ in range(num_deals):
        deck = list(range(NUM_CARDS))
        rng.shuffle(deck)
        hands = [
            sorted(deck[i * HAND_SIZE : (i + 1) * HAND_SIZE])
            for i in range(NUM_PLAYERS)
        ]
        deals.append(hands)
    return deals


def play_hand(
    agents: list[Agent],
    hands: list[list[int]] | None = None,
    seed: int | None = None,
    *,
    pass_direction: int = PASS_HOLD,
    hand_index: int = 0,
    match_scores: list[int] | None = None,
) -> tuple[list[int], int | None]:
    """Play a single hand of Hearts (optionally with 3-card pass) and return ``(scores, moon_shooter)``."""
    rng = random.Random(seed)
    state = HeartsEngine.reset(
        rng=rng,
        hands=hands,
        pass_direction=pass_direction,
        hand_index=hand_index,
        match_scores=match_scores,
    )
    while not state.done:
        obs = HeartsEngine.observe(state)
        mask = HeartsEngine.legal_actions(state)
        action = agents[state.current_player].act(obs, mask, rng)
        HeartsEngine.step(state, action)
    return state.scores, state.moon_shooter


@dataclass(frozen=True)
class MatchResult:
    """Outcome of a single full 100-point Hearts match."""

    match_scores: tuple[int, ...]
    winners: tuple[int, ...]
    hands_played: int
    moons_by_player: tuple[int, ...]
    moons_subtracted: int


def play_match(
    agents: list[Agent],
    *,
    target: int = MATCH_TARGET,
    enable_passing: bool = True,
    seed: int | None = None,
    deal_sequence: list[list[list[int]]] | None = None,
) -> MatchResult:
    """Play a full multi-hand Hearts match until any player reaches ``target`` (100)."""
    rng = random.Random(seed)
    match_scores = [0, 0, 0, 0]
    moons_by_player = [0, 0, 0, 0]
    moons_subtracted = 0
    hand_index = 0

    while True:
        p_dir = pass_direction_for_hand(hand_index) if enable_passing else PASS_HOLD
        hands = (
            deal_sequence[hand_index]
            if (deal_sequence is not None and hand_index < len(deal_sequence))
            else None
        )
        hand_seed = rng.randrange(1 << 62)
        h_scores, moon = play_hand(
            agents,
            hands=hands,
            seed=hand_seed,
            pass_direction=p_dir,
            hand_index=hand_index,
            match_scores=match_scores,
        )
        if moon is not None:
            moons_by_player[moon] += 1
        match_scores, match_done, winners, did_sub = HeartsEngine.apply_hand_to_match(
            match_scores, h_scores, moon, target=target
        )
        if did_sub:
            moons_subtracted += 1
        hand_index += 1
        if match_done:
            return MatchResult(
                match_scores=tuple(match_scores),
                winners=tuple(winners),
                hands_played=hand_index,
                moons_by_player=tuple(moons_by_player),
                moons_subtracted=moons_subtracted,
            )


@dataclass(frozen=True)
class MatchEvalResult:
    """Summary statistics from a paired Duplicate-Match 100-pt evaluation."""

    challenger_name: str
    baseline_name: str
    num_matches: int
    total_matches: int
    challenger_win_rate: float
    win_rate_ci95: tuple[float, float]
    challenger_avg_rank: float  # 1.0 = always 1st, 4.0 = always 4th (parity = 2.5)
    challenger_score_mean: float
    baseline_score_mean: float
    score_diff_mean: float
    score_diff_se: float
    score_diff_ci95: tuple[float, float]
    avg_hands_per_match: float
    p_value: float
    target: int = MATCH_TARGET

    @property
    def is_significant(self) -> bool:
        lo, hi = self.score_diff_ci95
        return (lo > 0.0) or (hi < 0.0)

    def summary(self) -> str:
        lo, hi = self.score_diff_ci95
        wlo, whi = self.win_rate_ci95
        verdict = (
            f"SIGNIFICANT (p={self.p_value:.4f})"
            if self.is_significant
            else f"NOT significant / tie (p={self.p_value:.4f})"
        )
        per_hand = self.score_diff_mean / max(1e-9, self.avg_hands_per_match)
        return (
            f"Duplicate-Match {self.target}-Pt Benchmark ({self.num_matches} suites = {self.total_matches} matches, "
            f"avg {self.avg_hands_per_match:.1f} hands/match)\n"
            f"  Challenger [{self.challenger_name}]: "
            f"win rate {100*self.challenger_win_rate:.1f}% (95% CI [{100*wlo:.1f}%, {100*whi:.1f}%], parity=25.0%) | "
            f"avg rank {self.challenger_avg_rank:.2f} | avg final score {self.challenger_score_mean:.1f}\n"
            f"  Baseline   [{self.baseline_name}]: avg final score {self.baseline_score_mean:.1f}\n"
            f"  Paired final-score diff: {self.score_diff_mean:+.2f} ± {1.96*self.score_diff_se:.2f} "
            f"(95% CI [{lo:+.2f}, {hi:+.2f}], {per_hand:+.2f} pts/hand) -> {verdict}"
        )


def _eval_match_chunk(
    args: tuple[
        Callable[[], Agent],
        Callable[[], Agent],
        list[tuple[int, list[list[list[int]]]]],
        int,
        int,
        bool,
    ],
) -> tuple[list[float], list[float], list[float], list[int], list[int], list[int]]:
    challenger_fn, baseline_fn, indexed_suites, seed, target, enable_passing = args
    c_agent = challenger_fn()
    b_agents = [baseline_fn() for _ in range(NUM_PLAYERS - 1)]

    suite_score_diffs: list[float] = []
    suite_win_rates: list[float] = []
    challenger_ranks: list[float] = []
    challenger_scores: list[int] = []
    baseline_scores: list[int] = []
    hands_counts: list[int] = []

    for suite_idx, deals in indexed_suites:
        s_c_tot = 0.0
        s_b_tot = 0.0
        s_wins = 0.0
        for seat in range(NUM_PLAYERS):
            b_iter = iter(b_agents)
            agents = [c_agent if p == seat else next(b_iter) for p in range(NUM_PLAYERS)]
            res = play_match(
                agents,
                target=target,
                enable_passing=enable_passing,
                seed=seed * 100_000 + suite_idx * 4 + seat,
                deal_sequence=deals,
            )
            c_sc = res.match_scores[seat]
            b_scs = [res.match_scores[p] for p in range(NUM_PLAYERS) if p != seat]
            challenger_scores.append(c_sc)
            baseline_scores.extend(b_scs)
            hands_counts.append(res.hands_played)
            s_c_tot += c_sc
            s_b_tot += sum(b_scs) / 3.0
            if seat in res.winners:
                s_wins += 1.0 / len(res.winners)
            # Average rank (1 = lowest, ties get average rank)
            strictly_better = sum(1 for sc in res.match_scores if sc < c_sc)
            tied = sum(1 for sc in res.match_scores if sc == c_sc)
            challenger_ranks.append(1.0 + strictly_better + 0.5 * (tied - 1))

        suite_score_diffs.append((s_c_tot - s_b_tot) / NUM_PLAYERS)
        suite_win_rates.append(s_wins / NUM_PLAYERS)

    return (
        suite_score_diffs,
        suite_win_rates,
        challenger_ranks,
        challenger_scores,
        baseline_scores,
        hands_counts,
    )


def evaluate_match_duplicate(
    challenger_fn: Callable[[], Agent],
    baseline_fn: Callable[[], Agent],
    num_matches: int = 100,
    *,
    seed: int = 42,
    workers: int = 1,
    target: int = MATCH_TARGET,
    enable_passing: bool = True,
) -> MatchEvalResult:
    """Evaluate 1 challenger vs 3 baselines across paired 4-seat rotated matches to ``target`` points."""
    # Scale pre-generated paired deal sequence cleanly with match target (~11-15 hands per 100 pts)
    deals_per_suite = max(24, int(math.ceil(target * 0.22)) + 10)
    suite_deals = [generate_deals(deals_per_suite, seed=seed * 10_000 + i) for i in range(num_matches)]
    challenger_name = challenger_fn().name
    baseline_name = baseline_fn().name
    indexed = list(enumerate(suite_deals))

    score_diffs: list[float] = []
    win_rates: list[float] = []
    ranks: list[float] = []
    c_scores: list[int] = []
    b_scores: list[int] = []
    h_counts: list[int] = []

    if workers > 1 and num_matches >= workers:
        chunks = [indexed[i::workers] for i in range(workers)]
        tasks = [
            (challenger_fn, baseline_fn, ch, seed, target, enable_passing)
            for ch in chunks
            if ch
        ]
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=len(tasks), mp_context=ctx, initializer=_worker_init
        ) as pool:
            for sd, wr, rk, cs, bs, hc in pool.map(_eval_match_chunk, tasks):
                score_diffs.extend(sd)
                win_rates.extend(wr)
                ranks.extend(rk)
                c_scores.extend(cs)
                b_scores.extend(bs)
                h_counts.extend(hc)
    else:
        score_diffs, win_rates, ranks, c_scores, b_scores, h_counts = _eval_match_chunk(
            (challenger_fn, baseline_fn, indexed, seed, target, enable_passing)
        )

    n = len(score_diffs)
    diff_mean = sum(score_diffs) / n
    diff_se = (
        math.sqrt(sum((x - diff_mean) ** 2 for x in score_diffs) / (n - 1) / n)
        if n > 1
        else 0.0
    )
    wr_mean = sum(win_rates) / n
    wr_se = (
        math.sqrt(sum((x - wr_mean) ** 2 for x in win_rates) / (n - 1) / n)
        if n > 1
        else 0.0
    )
    return MatchEvalResult(
        challenger_name=challenger_name,
        baseline_name=baseline_name,
        num_matches=n,
        total_matches=n * NUM_PLAYERS,
        challenger_win_rate=wr_mean,
        win_rate_ci95=(max(0.0, wr_mean - 1.96 * wr_se), min(1.0, wr_mean + 1.96 * wr_se)),
        challenger_avg_rank=sum(ranks) / len(ranks),
        challenger_score_mean=sum(c_scores) / len(c_scores),
        baseline_score_mean=sum(b_scores) / len(b_scores),
        score_diff_mean=diff_mean,
        score_diff_se=diff_se,
        score_diff_ci95=(diff_mean - 1.96 * diff_se, diff_mean + 1.96 * diff_se),
        avg_hands_per_match=sum(h_counts) / len(h_counts),
        p_value=_two_sided_p_value(diff_mean, diff_se, n),
        target=target,
    )


def _worker_init() -> None:
    """Keep each parallel worker single-threaded in PyTorch to avoid CPU contention."""
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


def _eval_deal_chunk(
    args: tuple[
        Callable[[], Agent],
        Callable[[], Agent],
        list[tuple[int, list[list[int]]]],
        int,
    ],
) -> tuple[list[float], list[int], list[int], int, int]:
    """Evaluate a chunk of duplicate deals inside one worker process."""
    challenger_fn, baseline_fn, indexed_deals, seed = args
    c_agent = challenger_fn()
    b_agents = [baseline_fn() for _ in range(NUM_PLAYERS - 1)]

    per_deal_diffs: list[float] = []
    challenger_scores: list[int] = []
    baseline_scores: list[int] = []
    challenger_moons = 0
    baseline_moons = 0

    for deal_idx, hands in indexed_deals:
        deal_c_total = 0.0
        deal_b_total = 0.0

        for seat in range(NUM_PLAYERS):
            b_iter = iter(b_agents)
            agents = [c_agent if p == seat else next(b_iter) for p in range(NUM_PLAYERS)]
            scores, moon = play_hand(
                agents, hands=hands, seed=seed * 10_000 + deal_idx * 4 + seat
            )

            c_score = scores[seat]
            b_scores = [scores[p] for p in range(NUM_PLAYERS) if p != seat]
            challenger_scores.append(c_score)
            baseline_scores.extend(b_scores)

            deal_c_total += c_score
            deal_b_total += sum(b_scores) / 3.0

            if moon is not None:
                if moon == seat:
                    challenger_moons += 1
                else:
                    baseline_moons += 1

        per_deal_diffs.append((deal_c_total - deal_b_total) / NUM_PLAYERS)

    return (
        per_deal_diffs,
        challenger_scores,
        baseline_scores,
        challenger_moons,
        baseline_moons,
    )


def _summarize(
    challenger_name: str,
    baseline_name: str,
    per_deal_diffs: list[float],
    challenger_scores: list[int],
    baseline_scores: list[int],
    challenger_moons: int,
    baseline_moons: int,
) -> EvalResult:
    n = len(per_deal_diffs)
    diff_mean = sum(per_deal_diffs) / n
    if n > 1:
        var = sum((x - diff_mean) ** 2 for x in per_deal_diffs) / (n - 1)
        diff_se = math.sqrt(var / n)
    else:
        diff_se = 0.0

    margin = 1.96 * diff_se
    p_val = _two_sided_p_value(diff_mean, diff_se, n)
    return EvalResult(
        challenger_name=challenger_name,
        baseline_name=baseline_name,
        num_deals=n,
        total_hands=n * NUM_PLAYERS,
        challenger_mean=sum(challenger_scores) / len(challenger_scores),
        baseline_mean=sum(baseline_scores) / len(baseline_scores),
        diff_mean=diff_mean,
        diff_se=diff_se,
        diff_ci95=(diff_mean - margin, diff_mean + margin),
        challenger_moons=challenger_moons,
        baseline_moons=baseline_moons,
        p_value=p_val,
    )


def evaluate_duplicate(
    challenger_fn: Callable[[], Agent],
    baseline_fn: Callable[[], Agent],
    num_deals: int = 200,
    seed: int = 42,
    workers: int = 1,
) -> EvalResult:
    """Evaluate 1 challenger vs 3 baselines using 4-seat duplicate rotation.

    Set ``workers > 1`` (with picklable top-level/partial factories) to parallelize
    independent deals across multiple CPU cores!
    """
    deals = generate_deals(num_deals, seed=seed)

    challenger_name = challenger_fn().name
    baseline_name = baseline_fn().name

    indexed = list(enumerate(deals))

    if workers > 1 and num_deals >= workers:
        chunks = [indexed[i::workers] for i in range(workers)]
        tasks = [(challenger_fn, baseline_fn, ch, seed) for ch in chunks if ch]
        ctx = multiprocessing.get_context("spawn")
        per_deal_diffs: list[float] = []
        challenger_scores: list[int] = []
        baseline_scores: list[int] = []
        challenger_moons = 0
        baseline_moons = 0
        with ProcessPoolExecutor(
            max_workers=len(tasks), mp_context=ctx, initializer=_worker_init
        ) as pool:
            for d_diffs, c_sc, b_sc, c_m, b_m in pool.map(_eval_deal_chunk, tasks):
                per_deal_diffs.extend(d_diffs)
                challenger_scores.extend(c_sc)
                baseline_scores.extend(b_sc)
                challenger_moons += c_m
                baseline_moons += b_m
    else:
        (
            per_deal_diffs,
            challenger_scores,
            baseline_scores,
            challenger_moons,
            baseline_moons,
        ) = _eval_deal_chunk((challenger_fn, baseline_fn, indexed, seed))

    return _summarize(
        challenger_name,
        baseline_name,
        per_deal_diffs,
        challenger_scores,
        baseline_scores,
        challenger_moons,
        baseline_moons,
    )


def evaluate_sprt(
    challenger_fn: Callable[[], Agent],
    baseline_fn: Callable[[], Agent],
    *,
    h0_diff: float = 0.0,
    h1_diff: float = -0.5,
    alpha: float = 0.05,
    beta: float = 0.05,
    min_deals: int = 48,
    max_deals: int = 400,
    chunk_deals: int = 32,
    seed: int = 42,
    workers: int = 1,
    verbose: bool = False,
) -> SPRTResult:
    """Adaptive Wald SPRT over paired duplicate deals using a persistent worker pool.

    Tests H0 (``diff >= h0_diff``) vs H1 (``diff <= h1_diff``) where negative
    diff means fewer penalty points (stronger in Hearts). Stops early once the
    log-likelihood ratio crosses either Wald boundary after ``min_deals``.
    """
    if h1_diff >= h0_diff:
        raise ValueError(f"Expected h1_diff ({h1_diff}) < h0_diff ({h0_diff}) for minimization.")

    t0 = time.perf_counter()
    upper_bound = math.log((1.0 - beta) / alpha)
    lower_bound = math.log(beta / (1.0 - alpha))

    all_deals = generate_deals(max_deals, seed=seed)
    challenger_name = challenger_fn().name
    baseline_name = baseline_fn().name

    per_deal_diffs: list[float] = []
    challenger_scores: list[int] = []
    baseline_scores: list[int] = []
    challenger_moons = 0
    baseline_moons = 0

    status = "INCONCLUSIVE"
    llr = 0.0

    pool: ProcessPoolExecutor | None = None
    if workers > 1:
        ctx = multiprocessing.get_context("spawn")
        pool = ProcessPoolExecutor(
            max_workers=workers, mp_context=ctx, initializer=_worker_init
        )

    try:
        cursor = 0
        while cursor < max_deals:
            step_n = min(chunk_deals, max_deals - cursor)
            indexed = [(i, all_deals[i]) for i in range(cursor, cursor + step_n)]
            cursor += step_n

            if pool is not None and step_n >= 2:
                n_sub = min(workers, step_n)
                chunks = [indexed[i::n_sub] for i in range(n_sub)]
                tasks = [(challenger_fn, baseline_fn, ch, seed) for ch in chunks if ch]
                for d_diffs, c_sc, b_sc, c_m, b_m in pool.map(_eval_deal_chunk, tasks):
                    per_deal_diffs.extend(d_diffs)
                    challenger_scores.extend(c_sc)
                    baseline_scores.extend(b_sc)
                    challenger_moons += c_m
                    baseline_moons += b_m
            else:
                d_diffs, c_sc, b_sc, c_m, b_m = _eval_deal_chunk(
                    (challenger_fn, baseline_fn, indexed, seed)
                )
                per_deal_diffs.extend(d_diffs)
                challenger_scores.extend(c_sc)
                baseline_scores.extend(b_sc)
                challenger_moons += c_m
                baseline_moons += b_m

            n = len(per_deal_diffs)
            mean = sum(per_deal_diffs) / n
            var = sum((x - mean) ** 2 for x in per_deal_diffs) / max(1, n - 1)
            # Gaussian Wald LLR for paired deal differences
            if var > 1e-12:
                mid = 0.5 * (h0_diff + h1_diff)
                llr = (n * (h1_diff - h0_diff) / var) * (mean - mid)
            else:
                llr = upper_bound if mean <= h1_diff else lower_bound

            if verbose:
                se = math.sqrt(var / n) if n > 1 else 0.0
                print(
                    f"  [SPRT n={n:>3}/{max_deals}] diff={mean:+.3f}±{1.96*se:.3f} "
                    f"LLR={llr:+.2f} [{lower_bound:+.2f}, {upper_bound:+.2f}]",
                    flush=True,
                )

            if n >= min_deals:
                if llr >= upper_bound:
                    status = "H1_ACCEPTED"
                    break
                if llr <= lower_bound:
                    status = "H0_ACCEPTED"
                    break
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    eval_res = _summarize(
        challenger_name,
        baseline_name,
        per_deal_diffs,
        challenger_scores,
        baseline_scores,
        challenger_moons,
        baseline_moons,
    )
    return SPRTResult(
        eval_result=eval_res,
        status=status,
        llr=llr,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        h0_diff=h0_diff,
        h1_diff=h1_diff,
        elapsed_s=time.perf_counter() - t0,
    )

"""Headless simulation: play N games per policy and summarise the results.

Solver-only games are CPU-bound and can run in parallel worker processes.
LLM-backed games always run sequentially: there is one GPU and one model.
"""

from __future__ import annotations

import csv
import logging
import os
import statistics
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from engine import Game
from policies import Policy

log = logging.getLogger(__name__)

PolicyFactory = Callable[[], Policy]


@dataclass
class GameResult:
    policy: str
    game: int
    seed: int | None
    score: int
    max_tile: int
    moves: int
    seconds: float
    moves_per_sec: float
    llm_calls: int
    fallbacks: int
    mean_llm_latency_ms: float
    reasoning_detected: int
    finished: bool  # False if stopped by max_moves


@dataclass
class Summary:
    policy: str
    games: int
    mean_score: float
    median_score: float
    best_score: int
    max_tile_dist: str
    reach_2048_pct: float
    mean_moves: float
    moves_per_sec: float
    llm_calls: int
    fallback_rate: float
    mean_llm_latency_ms: float
    reasoning_detected: int


def play_game(policy: Policy, seed: int | None, game_index: int = 0, max_moves: int = 0) -> GameResult:
    """Play one game to completion (or ``max_moves``) with a fresh stats counter."""
    policy.stats = type(policy.stats)()
    game = Game(seed=seed)
    start = time.perf_counter()
    finished = True
    while not game.is_over():
        if max_moves and game.moves >= max_moves:
            finished = False
            break
        decision = policy.choose(game.board)
        game.step(decision.move)
    elapsed = time.perf_counter() - start
    st = policy.stats
    return GameResult(
        policy=policy.name,
        game=game_index,
        seed=seed,
        score=game.score,
        max_tile=game.max_tile(),
        moves=game.moves,
        seconds=round(elapsed, 3),
        moves_per_sec=round(game.moves / elapsed, 2) if elapsed > 0 else 0.0,
        llm_calls=st.llm_calls,
        fallbacks=st.fallbacks,
        mean_llm_latency_ms=round(st.mean_llm_latency_s * 1000, 1),
        reasoning_detected=st.reasoning_detected,
        finished=finished,
    )


# Worker-process plumbing: factories must be picklable, so workers rebuild the
# solver-only policy themselves (the lookup tables are built on import).
def _solver_worker(args: tuple[int | None, int, int, int, float]) -> GameResult:
    from policies import ExpectimaxPolicy
    from solver import ExpectimaxSolver

    seed, index, max_moves, depth, prob_cutoff = args
    policy = ExpectimaxPolicy(ExpectimaxSolver(depth=depth, prob_cutoff=prob_cutoff))
    return play_game(policy, seed, index, max_moves)


def _seed_for(base_seed: int | None, i: int) -> int | None:
    return None if base_seed is None else base_seed + i


def run_policy(
    factory: PolicyFactory,
    games: int,
    base_seed: int | None = None,
    max_moves: int = 0,
    workers: int = 1,
    solver_args: tuple[int, float] | None = None,
    on_result: Callable[[GameResult], None] | None = None,
) -> list[GameResult]:
    """Play ``games`` games. ``solver_args`` = (depth, prob_cutoff) enables process workers
    for the solver-only policy; everything else runs sequentially in-process."""
    results: list[GameResult] = []
    if solver_args is not None and workers > 1:
        tasks = [(_seed_for(base_seed, i), i, max_moves, *solver_args) for i in range(games)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for r in pool.map(_solver_worker, tasks):
                results.append(r)
                if on_result:
                    on_result(r)
        return results

    policy = factory()
    try:
        for i in range(games):
            r = play_game(policy, _seed_for(base_seed, i), i, max_moves)
            results.append(r)
            if on_result:
                on_result(r)
    finally:
        policy.close()
    return results


def summarise(results: list[GameResult]) -> Summary:
    scores = [r.score for r in results]
    tiles = Counter(r.max_tile for r in results)
    total_moves = sum(r.moves for r in results)
    total_secs = sum(r.seconds for r in results)
    llm_calls = sum(r.llm_calls for r in results)
    fallbacks = sum(r.fallbacks for r in results)
    lat_weighted = sum(r.mean_llm_latency_ms * r.llm_calls for r in results)
    return Summary(
        policy=results[0].policy,
        games=len(results),
        mean_score=round(statistics.mean(scores), 1),
        median_score=float(statistics.median(scores)),
        best_score=max(scores),
        max_tile_dist=" ".join(f"{t}:{n}" for t, n in sorted(tiles.items(), reverse=True)),
        reach_2048_pct=round(100 * sum(1 for r in results if r.max_tile >= 2048) / len(results), 1),
        mean_moves=round(total_moves / len(results), 1),
        moves_per_sec=round(total_moves / total_secs, 2) if total_secs > 0 else 0.0,
        llm_calls=llm_calls,
        fallback_rate=round(fallbacks / llm_calls, 4) if llm_calls else 0.0,
        mean_llm_latency_ms=round(lat_weighted / llm_calls, 1) if llm_calls else 0.0,
        reasoning_detected=sum(r.reasoning_detected for r in results),
    )


def write_csv(path: Path, rows: list[GameResult] | list[Summary]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def format_summary_table(summaries: list[Summary]) -> str:
    header = (
        f"{'policy':<11} {'games':>5} {'mean':>9} {'median':>9} {'best':>7} {'>=2048':>7} "
        f"{'mv/s':>8} {'fallback':>8} {'llm ms':>7}  max-tile distribution"
    )
    lines = [header, "-" * len(header)]
    for s in summaries:
        fb = f"{100 * s.fallback_rate:.1f}%" if s.llm_calls else "-"
        lat = f"{s.mean_llm_latency_ms:.0f}" if s.llm_calls else "-"
        lines.append(
            f"{s.policy:<11} {s.games:>5} {s.mean_score:>9.0f} {s.median_score:>9.0f} {s.best_score:>7} "
            f"{s.reach_2048_pct:>6.0f}% {s.moves_per_sec:>8.1f} {fb:>8} {lat:>7}  {s.max_tile_dist}"
        )
    return "\n".join(lines)


def default_workers() -> int:
    # Leave a core free for the OS / LLM server's CPU-side threads.
    return max(1, (os.cpu_count() or 2) - 1)


def result_line(r: GameResult) -> str:
    extra = f" llm={r.mean_llm_latency_ms:.0f}ms fb={r.fallbacks}" if r.llm_calls else ""
    stop = "" if r.finished else " (max-moves)"
    return (
        f"[{r.policy}] game {r.game} seed={r.seed} score={r.score} max={r.max_tile} "
        f"moves={r.moves} {r.moves_per_sec:.1f} mv/s{extra}{stop}"
    )


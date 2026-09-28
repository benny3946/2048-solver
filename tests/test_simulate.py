from __future__ import annotations

from pathlib import Path

import simulate
from policies import ExpectimaxPolicy
from solver import ExpectimaxSolver


def test_play_game_is_seed_deterministic() -> None:
    a = simulate.play_game(ExpectimaxPolicy(ExpectimaxSolver(depth=1)), seed=3, max_moves=150)
    b = simulate.play_game(ExpectimaxPolicy(ExpectimaxSolver(depth=1)), seed=3, max_moves=150)
    assert (a.score, a.max_tile, a.moves) == (b.score, b.max_tile, b.moves)
    assert a.moves == 150 and not a.finished


def test_run_summarise_and_csv(tmp_path: Path) -> None:
    results = simulate.run_policy(lambda: ExpectimaxPolicy(ExpectimaxSolver(depth=1)), games=3, base_seed=10, max_moves=100)
    assert [r.seed for r in results] == [10, 11, 12]
    summary = simulate.summarise(results)
    assert summary.games == 3 and summary.llm_calls == 0 and summary.fallback_rate == 0.0
    out = tmp_path / "games.csv"
    simulate.write_csv(out, results)
    lines = out.read_text().splitlines()
    assert lines[0].startswith("policy,game,seed,score,max_tile") and len(lines) == 4
    assert "expectimax" in simulate.format_summary_table([summary])

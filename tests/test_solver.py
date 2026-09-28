from __future__ import annotations

import time

import engine
import solver
from engine import Game, from_grid
from solver import ExpectimaxSolver


def test_scores_only_legal_moves() -> None:
    b = from_grid([[2, 4, 2, 4], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    scores = ExpectimaxSolver(depth=2).score_moves(b)
    assert set(scores) == {"down"}


def test_accepts_grid_input_and_module_helper() -> None:
    grid = [[2, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    scores = solver.score_moves(grid)
    assert set(scores) == set(engine.legal_moves(from_grid(grid)))


def test_game_over_returns_empty() -> None:
    full = from_grid([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    s = ExpectimaxSolver(depth=2)
    assert s.score_moves(full) == {}
    assert s.best_move(full) is None


def test_heuristic_prefers_ordered_corner_board() -> None:
    ordered = from_grid([[1024, 512, 256, 128], [8, 16, 32, 64], [4, 2, 0, 0], [0, 0, 0, 0]])
    scrambled = from_grid([[8, 1024, 4, 128], [256, 2, 64, 16], [0, 512, 0, 32], [0, 0, 0, 0]])
    assert solver.heuristic(ordered) > solver.heuristic(scrambled)


def test_prefers_merge_that_keeps_board_open() -> None:
    # Merging the big pair toward the corner should beat moving away from it.
    b = from_grid([[512, 512, 4, 2], [8, 4, 2, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    scores = ExpectimaxSolver(depth=2).score_moves(b)
    assert max(scores, key=scores.__getitem__) == "left"


def test_default_decides_quickly() -> None:
    mid = from_grid([[1024, 256, 64, 8], [512, 128, 16, 4], [32, 16, 2, 0], [4, 2, 0, 0]])
    early = from_grid([[4, 2, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    s = ExpectimaxSolver()
    for b in (mid, early):
        start = time.perf_counter()
        s.score_moves(b)
        assert time.perf_counter() - start < 0.5  # target is <200 ms; slack for slow CI


def test_plays_reasonable_game() -> None:
    s = ExpectimaxSolver(depth=2)
    g = Game(seed=0)
    while not g.is_over():
        move = s.best_move(g.board)
        assert move is not None
        assert g.step(move)
    assert g.max_tile() >= 1024

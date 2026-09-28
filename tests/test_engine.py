from __future__ import annotations

import random

import pytest

import engine
from engine import Game, apply_move, from_grid, is_game_over, legal_moves, merge_row, to_grid


@pytest.mark.parametrize(
    ("row", "expected", "score"),
    [
        ([2, 2, 2, 2], [4, 4, 0, 0], 8),
        ([2, 2, 4, 0], [4, 4, 0, 0], 4),  # no double merge: new 4 must not merge with existing 4
        ([4, 4, 8, 0], [8, 8, 0, 0], 8),
        ([2, 0, 0, 2], [4, 0, 0, 0], 4),
        ([2, 2, 2, 0], [4, 2, 0, 0], 4),
        ([4, 2, 2, 0], [4, 4, 0, 0], 4),
        ([8, 4, 2, 2], [8, 4, 4, 0], 4),
        ([2, 4, 8, 16], [2, 4, 8, 16], 0),
        ([0, 0, 0, 2], [2, 0, 0, 0], 0),
        ([0, 0, 0, 0], [0, 0, 0, 0], 0),
    ],
)
def test_merge_row(row: list[int], expected: list[int], score: int) -> None:
    assert merge_row(row) == (expected, score)


def _board_with_row(row: list[int]) -> int:
    return from_grid([row, [0] * 4, [0] * 4, [0] * 4])


def test_bitboard_left_matches_merge_row() -> None:
    b, gained = apply_move(_board_with_row([2, 2, 2, 2]), "left")
    assert to_grid(b)[0] == [4, 4, 0, 0] and gained == 8
    b, gained = apply_move(_board_with_row([2, 2, 4, 0]), "left")
    assert to_grid(b)[0] == [4, 4, 0, 0] and gained == 4


def test_right_up_down() -> None:
    grid = [
        [2, 2, 2, 2],
        [2, 0, 0, 0],
        [4, 0, 0, 0],
        [4, 0, 0, 2],
    ]
    b = from_grid(grid)
    right, s = apply_move(b, "right")
    assert to_grid(right) == [[0, 0, 4, 4], [0, 0, 0, 2], [0, 0, 0, 4], [0, 0, 4, 2]]
    assert s == 8
    up, s = apply_move(b, "up")
    assert to_grid(up) == [[4, 2, 2, 4], [8, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    assert s == 16
    down, s = apply_move(b, "down")
    assert to_grid(down) == [[0, 0, 0, 0], [0, 0, 0, 0], [4, 0, 0, 0], [8, 2, 2, 4]]
    assert s == 16


def test_move_without_change_is_illegal() -> None:
    grid = [
        [2, 4, 2, 4],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]
    b = from_grid(grid)
    assert not engine.is_legal(b, "left")
    assert not engine.is_legal(b, "right")
    assert not engine.is_legal(b, "up")
    assert engine.is_legal(b, "down")
    assert legal_moves(b) == ["down"]
    g = Game(seed=0, board=b)
    assert g.step("left") is False
    assert g.board == b and g.moves == 0 and g.score == 0


def test_game_over() -> None:
    full = from_grid([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    assert is_game_over(full)
    mergeable = from_grid([[2, 2, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    assert not is_game_over(mergeable)


def _naive_move(grid: list[list[int]], move: str) -> tuple[list[list[int]], int]:
    """Reference implementation using merge_row on rotated lists."""
    g = [row[:] for row in grid]
    score = 0
    if move in ("left", "right"):
        for r in range(4):
            row = g[r] if move == "left" else g[r][::-1]
            merged, s = merge_row(row)
            g[r] = merged if move == "left" else merged[::-1]
            score += s
    else:
        for c in range(4):
            col = [g[r][c] for r in range(4)]
            if move == "down":
                col = col[::-1]
            merged, s = merge_row(col)
            if move == "down":
                merged = merged[::-1]
            for r in range(4):
                g[r][c] = merged[r]
            score += s
    return g, score


def test_bitboard_matches_naive_on_random_boards() -> None:
    rng = random.Random(1234)
    for _ in range(2000):
        grid = [[rng.choice([0, 0, 2, 2, 4, 8, 16, 1024]) for _ in range(4)] for _ in range(4)]
        b = from_grid(grid)
        assert to_grid(b) == grid
        for move in engine.MOVES:
            new_b, s = apply_move(b, move)
            ref, ref_s = _naive_move(grid, move)
            assert to_grid(new_b) == ref, (grid, move)
            assert s == ref_s


def test_transpose_is_involution() -> None:
    rng = random.Random(7)
    for _ in range(500):
        b = rng.getrandbits(64)
        t = engine.transpose(b)
        assert engine.transpose(t) == b
        for r in range(4):
            for c in range(4):
                assert (b >> (4 * (4 * r + c))) & 0xF == (t >> (4 * (4 * c + r))) & 0xF


def test_spawn_distribution() -> None:
    rng = random.Random(42)
    twos = fours = 0
    for _ in range(20000):
        b = engine.spawn(0, rng)
        tile = engine.max_tile(b)
        assert engine.count_empty(b) == 15
        if tile == 2:
            twos += 1
        else:
            assert tile == 4
            fours += 1
    assert 0.08 < fours / (twos + fours) < 0.12


def test_new_game_and_seed_determinism() -> None:
    a, b = Game(seed=5), Game(seed=5)
    assert a.board == b.board
    assert engine.count_empty(a.board) == 14
    for _ in range(50):
        moves = a.legal_moves()
        if not moves:
            break
        a.step(moves[0])
        b.step(moves[0])
    assert a.board == b.board and a.score == b.score


def test_score_accumulates() -> None:
    g = Game(seed=0, board=[[2, 2, 4, 4], [0] * 4, [0] * 4, [0] * 4])
    assert g.step("left")
    assert g.score == 4 + 8
    assert to_grid(g.board)[0][:2] == [4, 8]


def test_browser_spawn_check() -> None:
    from browser import is_prediction_plus_spawn

    expected = from_grid([[4, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    assert is_prediction_plus_spawn(expected, from_grid([[4, 0, 2, 0], [0] * 4, [0] * 4, [0] * 4]))
    assert is_prediction_plus_spawn(expected, from_grid([[4, 0, 0, 0], [0] * 4, [0] * 4, [0, 0, 0, 4]]))
    assert not is_prediction_plus_spawn(expected, expected)  # no spawn
    assert not is_prediction_plus_spawn(expected, from_grid([[8, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4]))
    assert not is_prediction_plus_spawn(expected, from_grid([[4, 2, 2, 0], [0] * 4, [0] * 4, [0] * 4]))

"""Pure-Python 2048 game logic.

Boards are 64-bit integers: 16 cells x 4 bits, each nibble holding log2(tile)
(0 = empty, 1 = 2, 2 = 4, ... 15 = 32768). Cell (r, c) lives at nibble 4*r + c,
so row r is ``(board >> 16*r) & 0xFFFF`` and column 0 is the low nibble of a row.

Moves use precomputed 65536-entry row tables, which is what makes a pure-Python
expectimax fast enough. Grid helpers convert to/from a 4x4 list of tile values.
"""

from __future__ import annotations

import random
from typing import Final, Literal, Sequence

Move = Literal["up", "down", "left", "right"]
MOVES: Final[tuple[Move, ...]] = ("up", "down", "left", "right")

Grid = list[list[int]]  # 4x4 tile values, 0 = empty
BoardLike = int | Sequence[Sequence[int]]

ROW_MASK: Final = 0xFFFF
MAX_RANK: Final = 15


# ---------------------------------------------------------------------------
# Row-level logic (plain lists; used directly by tests and to build tables)
# ---------------------------------------------------------------------------

def merge_row(row: Sequence[int]) -> tuple[list[int], int]:
    """Slide and merge one row of tile *values* toward index 0.

    Each tile merges at most once per move. Returns (new_row, score_gained).
    >>> merge_row([2, 2, 2, 2])
    ([4, 4, 0, 0], 8)
    """
    tiles = [v for v in row if v]
    out: list[int] = []
    score = 0
    i = 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
            merged = tiles[i] * 2
            out.append(merged)
            score += merged
            i += 2
        else:
            out.append(tiles[i])
            i += 1
    out.extend([0] * (len(row) - len(out)))
    return out, score


def _merge_ranks(ranks: list[int]) -> tuple[list[int], int]:
    """merge_row on log2 ranks (capped at MAX_RANK so results fit in a nibble)."""
    values = [(1 << r) if r else 0 for r in ranks]
    merged, score = merge_row(values)
    out = [min(v.bit_length() - 1, MAX_RANK) if v else 0 for v in merged]
    return out, score


def _pack_row(ranks: Sequence[int]) -> int:
    return ranks[0] | (ranks[1] << 4) | (ranks[2] << 8) | (ranks[3] << 12)


def _unpack_row(row: int) -> list[int]:
    return [row & 0xF, (row >> 4) & 0xF, (row >> 8) & 0xF, (row >> 12) & 0xF]


def _reverse_row(row: int) -> int:
    return ((row & 0xF) << 12) | ((row & 0xF0) << 4) | ((row >> 4) & 0xF0) | (row >> 12)


def _build_tables() -> tuple[list[int], list[int], list[int]]:
    left = [0] * 65536
    right = [0] * 65536
    score = [0] * 65536
    for row in range(65536):
        merged, gained = _merge_ranks(_unpack_row(row))
        left[row] = _pack_row(merged)
        score[row] = gained
    for row in range(65536):
        right[row] = _reverse_row(left[_reverse_row(row)])
    return left, right, score


ROW_LEFT, ROW_RIGHT, ROW_SCORE = _build_tables()


# ---------------------------------------------------------------------------
# Board-level operations
# ---------------------------------------------------------------------------

def transpose(b: int) -> int:
    """Swap rows and columns: nibble 4r+c <-> 4c+r."""
    a1 = b & 0xF0F00F0FF0F00F0F
    a2 = b & 0x0000F0F00000F0F0
    a3 = b & 0x0F0F00000F0F0000
    a = a1 | (a2 << 12) | (a3 >> 12)
    b1 = a & 0xFF00FF0000FF00FF
    b2 = a & 0x00FF00FF00000000
    b3 = a & 0x00000000FF00FF00
    return b1 | (b2 >> 24) | (b3 << 24)


def _apply_rows(b: int, table: list[int]) -> int:
    return (
        table[b & ROW_MASK]
        | (table[(b >> 16) & ROW_MASK] << 16)
        | (table[(b >> 32) & ROW_MASK] << 32)
        | (table[(b >> 48) & ROW_MASK] << 48)
    )


def _row_score(b: int) -> int:
    return (
        ROW_SCORE[b & ROW_MASK]
        + ROW_SCORE[(b >> 16) & ROW_MASK]
        + ROW_SCORE[(b >> 32) & ROW_MASK]
        + ROW_SCORE[(b >> 48) & ROW_MASK]
    )


def move_left(b: int) -> int:
    return _apply_rows(b, ROW_LEFT)


def move_right(b: int) -> int:
    return _apply_rows(b, ROW_RIGHT)


def move_up(b: int) -> int:
    return transpose(_apply_rows(transpose(b), ROW_LEFT))


def move_down(b: int) -> int:
    return transpose(_apply_rows(transpose(b), ROW_RIGHT))


MOVE_FUNCS: Final = {"up": move_up, "down": move_down, "left": move_left, "right": move_right}


def apply_move(b: int, move: Move) -> tuple[int, int]:
    """Apply a move without spawning. Returns (new_board, score_gained)."""
    if move == "left":
        return _apply_rows(b, ROW_LEFT), _row_score(b)
    if move == "right":
        return _apply_rows(b, ROW_RIGHT), _row_score(b)  # merge score is direction-symmetric
    t = transpose(b)
    if move == "up":
        return transpose(_apply_rows(t, ROW_LEFT)), _row_score(t)
    if move == "down":
        return transpose(_apply_rows(t, ROW_RIGHT)), _row_score(t)
    raise ValueError(f"unknown move: {move!r}")


def is_legal(b: int, move: Move) -> bool:
    """A move is legal iff it changes the board."""
    return MOVE_FUNCS[move](b) != b


def legal_moves(b: int) -> list[Move]:
    return [m for m in MOVES if MOVE_FUNCS[m](b) != b]


def is_game_over(b: int) -> bool:
    return not legal_moves(b)


def empty_cells(b: int) -> list[int]:
    """Indices (4*r + c) of empty cells."""
    return [i for i in range(16) if not (b >> (4 * i)) & 0xF]


def count_empty(b: int) -> int:
    n = 0
    for i in range(16):
        if not (b >> (4 * i)) & 0xF:
            n += 1
    return n


def max_rank(b: int) -> int:
    m = 0
    while b:
        r = b & 0xF
        if r > m:
            m = r
        b >>= 4
    return m


def max_tile(b: int) -> int:
    r = max_rank(b)
    return (1 << r) if r else 0


def spawn(b: int, rng: random.Random) -> int:
    """Place a 2 (90%) or 4 (10%) on a uniformly random empty cell."""
    cells = empty_cells(b)
    if not cells:
        return b
    i = rng.choice(cells)
    rank = 1 if rng.random() < 0.9 else 2
    return b | (rank << (4 * i))


# ---------------------------------------------------------------------------
# Conversions
# ---------------------------------------------------------------------------

def from_grid(grid: Sequence[Sequence[int]]) -> int:
    b = 0
    for r in range(4):
        for c in range(4):
            v = grid[r][c]
            if v:
                rank = v.bit_length() - 1
                if v != 1 << rank or rank < 1 or rank > MAX_RANK:
                    raise ValueError(f"invalid tile value {v} at ({r},{c})")
                b |= rank << (4 * (4 * r + c))
    return b


def to_grid(b: int) -> Grid:
    grid: Grid = []
    for r in range(4):
        row = []
        for c in range(4):
            rank = (b >> (4 * (4 * r + c))) & 0xF
            row.append((1 << rank) if rank else 0)
        grid.append(row)
    return grid


def as_board(board: BoardLike) -> int:
    return board if isinstance(board, int) else from_grid(board)


def render(b: int, empty: str = ".") -> str:
    """Compact right-aligned text grid, e.g. for prompts and logs."""
    grid = to_grid(b)
    width = max(len(str(v)) for row in grid for v in row)
    width = max(width, len(empty))
    return "\n".join(" ".join((str(v) if v else empty).rjust(width) for v in row) for row in grid)


# ---------------------------------------------------------------------------
# Game state
# ---------------------------------------------------------------------------

class Game:
    """A single game with its own RNG, so a seed fully determines the spawns."""

    def __init__(self, seed: int | None = None, board: BoardLike | None = None) -> None:
        self.rng = random.Random(seed)
        self.score = 0
        self.moves = 0
        if board is None:
            self.board = spawn(spawn(0, self.rng), self.rng)
        else:
            self.board = as_board(board)

    def legal_moves(self) -> list[Move]:
        return legal_moves(self.board)

    def is_over(self) -> bool:
        return is_game_over(self.board)

    def max_tile(self) -> int:
        return max_tile(self.board)

    def step(self, move: Move) -> bool:
        """Apply a move and spawn a tile. Returns False (no-op) if the move is illegal."""
        new_board, gained = apply_move(self.board, move)
        if new_board == self.board:
            return False
        self.board = spawn(new_board, self.rng)
        self.score += gained
        self.moves += 1
        return True

    def grid(self) -> Grid:
        return to_grid(self.board)

    def __str__(self) -> str:
        return render(self.board)

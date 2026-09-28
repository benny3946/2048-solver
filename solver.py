"""Expectimax 2048 solver (pure Python, CPU only).

The heuristic is evaluated per row via a precomputed 65536-entry table and
summed over the 4 rows and 4 columns:
  + empty cells, + merge opportunities,
  - non-monotonicity (rank^4 weighted), - roughness (smoothness), - tile sum,
plus a board-level bonus when the max tile sits in a corner.

Depth is the number of player moves searched (root move included). Chance
nodes branch over every empty cell x {2 (p=0.9), 4 (p=0.1)}; branches whose
cumulative probability drops below ``prob_cutoff`` are evaluated statically.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Final

import engine
from engine import MOVES, ROW_LEFT, ROW_MASK, ROW_RIGHT, BoardLike, Move, transpose

# Weights (monotonicity/sum/merge/empty follow the well-known nneonneo tuning).
LOST_PENALTY: Final = 200000.0
MONO_POWER: Final = 4.0
MONO_WEIGHT: Final = 47.0
SUM_POWER: Final = 3.5
SUM_WEIGHT: Final = 11.0
MERGE_WEIGHT: Final = 700.0
EMPTY_WEIGHT: Final = 270.0
SMOOTH_WEIGHT: Final = 30.0
CORNER_WEIGHT: Final = 400.0


def _row_heuristic(ranks: list[int]) -> float:
    total = 0.0
    empty = 0
    merges = 0
    prev = 0
    counter = 0
    for rank in ranks:
        total += rank**SUM_POWER
        if rank == 0:
            empty += 1
        else:
            if prev == rank:
                counter += 1
            elif counter > 0:
                merges += 1 + counter
                counter = 0
            prev = rank
    if counter > 0:
        merges += 1 + counter

    mono_left = mono_right = 0.0
    for i in range(1, 4):
        a, b = ranks[i - 1], ranks[i]
        if a > b:
            mono_left += a**MONO_POWER - b**MONO_POWER
        else:
            mono_right += b**MONO_POWER - a**MONO_POWER

    nonzero = [r for r in ranks if r]
    rough = sum(abs(nonzero[i] - nonzero[i - 1]) for i in range(1, len(nonzero)))

    return (
        LOST_PENALTY  # per line; keeps any live board far above a lost one (worth 0)
        + EMPTY_WEIGHT * empty
        + MERGE_WEIGHT * merges
        - MONO_WEIGHT * min(mono_left, mono_right)
        - SUM_WEIGHT * total
        - SMOOTH_WEIGHT * rough
    )


def _build_tables() -> tuple[list[float], list[int], list[int]]:
    heur = [0.0] * 65536
    row_max = [0] * 65536
    row_corner = [0] * 65536  # max of the two end cells of the row
    for row in range(65536):
        ranks = [row & 0xF, (row >> 4) & 0xF, (row >> 8) & 0xF, (row >> 12) & 0xF]
        heur[row] = _row_heuristic(ranks)
        row_max[row] = max(ranks)
        row_corner[row] = max(ranks[0], ranks[3])
    return heur, row_max, row_corner


ROW_HEUR, ROW_MAX, ROW_CORNER = _build_tables()


def heuristic(b: int) -> float:
    r0 = b & ROW_MASK
    r1 = (b >> 16) & ROW_MASK
    r2 = (b >> 32) & ROW_MASK
    r3 = (b >> 48) & ROW_MASK
    t = transpose(b)
    h = (
        ROW_HEUR[r0] + ROW_HEUR[r1] + ROW_HEUR[r2] + ROW_HEUR[r3]
        + ROW_HEUR[t & ROW_MASK] + ROW_HEUR[(t >> 16) & ROW_MASK]
        + ROW_HEUR[(t >> 32) & ROW_MASK] + ROW_HEUR[(t >> 48) & ROW_MASK]
    )
    top = max(ROW_MAX[r0], ROW_MAX[r1], ROW_MAX[r2], ROW_MAX[r3])
    if max(ROW_CORNER[r0], ROW_CORNER[r3]) == top:
        h += CORNER_WEIGHT * top
    return h


def _moves(b: int) -> tuple[int, int, int, int]:
    """Boards after up, down, left, right (same order as engine.MOVES)."""
    t = transpose(b)
    tr0 = t & ROW_MASK
    tr1 = (t >> 16) & ROW_MASK
    tr2 = (t >> 32) & ROW_MASK
    tr3 = (t >> 48) & ROW_MASK
    r0 = b & ROW_MASK
    r1 = (b >> 16) & ROW_MASK
    r2 = (b >> 32) & ROW_MASK
    r3 = (b >> 48) & ROW_MASK
    up = transpose(ROW_LEFT[tr0] | (ROW_LEFT[tr1] << 16) | (ROW_LEFT[tr2] << 32) | (ROW_LEFT[tr3] << 48))
    down = transpose(ROW_RIGHT[tr0] | (ROW_RIGHT[tr1] << 16) | (ROW_RIGHT[tr2] << 32) | (ROW_RIGHT[tr3] << 48))
    left = ROW_LEFT[r0] | (ROW_LEFT[r1] << 16) | (ROW_LEFT[r2] << 32) | (ROW_LEFT[r3] << 48)
    right = ROW_RIGHT[r0] | (ROW_RIGHT[r1] << 16) | (ROW_RIGHT[r2] << 32) | (ROW_RIGHT[r3] << 48)
    return up, down, left, right


@dataclass
class ExpectimaxSolver:
    """Expectimax search.

    depth: player moves to search, or 0 for adaptive: ``base_depth`` normally and
    ``base_depth + 1`` when at most ``deep_empty`` cells are empty. Crowded boards
    are where mistakes are fatal, and they are also the cheapest to search (few
    chance branches). The default (3, +1 at <=3 empty) decides in ~10 ms on average
    and stays under ~200 ms worst case on a laptop CPU.
    """

    depth: int = 0
    prob_cutoff: float = 0.0001
    base_depth: int = 3
    deep_empty: int = 3
    _cache: dict[int, tuple[int, float]] = field(default_factory=dict, repr=False)
    last_elapsed: float = 0.0
    last_depth: int = 0

    def pick_depth(self, b: int) -> int:
        if self.depth > 0:
            return self.depth
        return self.base_depth + (1 if engine.count_empty(b) <= self.deep_empty else 0)

    def score_moves(self, board: BoardLike) -> dict[Move, float]:
        """Expected heuristic value of each *legal* move (illegal moves are omitted).

        Higher is better. An empty dict means the game is over.
        """
        b = engine.as_board(board)
        depth = self.pick_depth(b)
        start = time.perf_counter()
        self._cache.clear()
        scores: dict[Move, float] = {}
        for move, nb in zip(MOVES, _moves(b)):
            if nb != b:
                scores[move] = self._chance(nb, depth - 1, 1.0)
        self._cache.clear()
        self.last_elapsed = time.perf_counter() - start
        self.last_depth = depth
        return scores

    def best_move(self, board: BoardLike) -> Move | None:
        scores = self.score_moves(board)
        return max(scores, key=scores.__getitem__) if scores else None

    def _chance(self, b: int, depth: int, cprob: float) -> float:
        if depth <= 0 or cprob < self.prob_cutoff:
            return heuristic(b)
        cached = self._cache.get(b)
        if cached is not None and cached[0] >= depth:
            return cached[1]
        empties = [i for i in range(16) if not (b >> (4 * i)) & 0xF]
        n = len(empties)
        if n == 0:  # cannot happen after a legal move, but be safe
            return heuristic(b)
        p2 = cprob * 0.9 / n
        p4 = cprob * 0.1 / n
        total = 0.0
        for i in empties:
            shift = 4 * i
            total += 0.9 * self._max(b | (1 << shift), depth, p2)
            total += 0.1 * self._max(b | (2 << shift), depth, p4)
        value = total / n
        self._cache[b] = (depth, value)
        return value

    def _max(self, b: int, depth: int, cprob: float) -> float:
        best = 0.0  # a board with no legal moves is lost: worth 0, below any live heuristic
        for nb in _moves(b):
            if nb != b:
                v = self._chance(nb, depth - 1, cprob)
                if v > best:
                    best = v
        return best


_default_solver: ExpectimaxSolver | None = None


def score_moves(board: BoardLike) -> dict[Move, float]:
    """Module-level convenience using a shared default solver."""
    global _default_solver
    if _default_solver is None:
        _default_solver = ExpectimaxSolver()
    return _default_solver.score_moves(board)

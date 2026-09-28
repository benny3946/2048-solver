"""Move-selection policies sharing one interface.

Every policy only ever returns a *legal* move (one that changes the board).
LLM-backed policies fall back to the best legal solver move when the model
returns an illegal/unparseable move or the call fails, and log it.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import engine
from engine import BoardLike, Move
from solver import ExpectimaxSolver

if TYPE_CHECKING:
    from llm import LLMClient

log = logging.getLogger(__name__)

Source = Literal["solver", "llm", "fallback", "forced"]


@dataclass
class Decision:
    move: Move
    source: Source
    reason: str | None = None
    llm_latency_s: float | None = None
    solver_scores: dict[Move, float] | None = None


@dataclass
class PolicyStats:
    decisions: int = 0
    llm_calls: int = 0
    llm_latency_total_s: float = 0.0
    fallbacks: int = 0
    reasoning_detected: int = 0
    llm_latencies: list[float] = field(default_factory=list)

    @property
    def fallback_rate(self) -> float:
        return self.fallbacks / self.llm_calls if self.llm_calls else 0.0

    @property
    def mean_llm_latency_s(self) -> float:
        return self.llm_latency_total_s / self.llm_calls if self.llm_calls else 0.0


class GameOver(Exception):
    """Raised when asked to move on a board with no legal moves."""


class Policy(ABC):
    name: str = "policy"

    def __init__(self) -> None:
        self.stats = PolicyStats()

    def choose(self, board: BoardLike) -> Decision:
        b = engine.as_board(board)
        legal = engine.legal_moves(b)
        if not legal:
            raise GameOver
        if len(legal) == 1:  # forced move: no search or LLM call needed
            decision = Decision(move=legal[0], source="forced")
        else:
            decision = self._decide(b, legal)
        if decision.move not in legal:  # defensive: subclasses must already guarantee this
            raise RuntimeError(f"{self.name} returned illegal move {decision.move}")
        self.stats.decisions += 1
        return decision

    @abstractmethod
    def _decide(self, board: int, legal: list[Move]) -> Decision: ...

    def close(self) -> None:
        """Release resources (e.g. HTTP sessions)."""


class ExpectimaxPolicy(Policy):
    name = "expectimax"

    def __init__(self, solver: ExpectimaxSolver | None = None) -> None:
        super().__init__()
        self.solver = solver or ExpectimaxSolver()

    def _decide(self, board: int, legal: list[Move]) -> Decision:
        scores = self.solver.score_moves(board)
        move = max(scores, key=scores.__getitem__)
        return Decision(move=move, source="solver", solver_scores=scores)


class _LLMBackedPolicy(Policy):
    """Shared LLM call + validation + solver fallback."""

    def __init__(self, client: LLMClient, solver: ExpectimaxSolver | None = None) -> None:
        super().__init__()
        self.client = client
        self.solver = solver or ExpectimaxSolver()

    def _ask(
        self,
        board: int,
        legal: list[Move],
        solver_scores: dict[Move, float] | None,
        want_reason: bool,
    ) -> Decision:
        from llm import LLMError, ReasoningDetected

        self.stats.llm_calls += 1
        result = None
        problem: str
        try:
            result = self.client.choose_move(board, legal, solver_scores, want_reason)
        except ReasoningDetected:
            raise
        except LLMError as e:
            problem = f"LLM call failed: {e}"
        else:
            self.stats.llm_latency_total_s += result.latency_s
            self.stats.llm_latencies.append(result.latency_s)
            if result.reasoning_detected:
                self.stats.reasoning_detected += 1
            if result.move in legal:
                return Decision(
                    move=result.move,
                    source="llm",
                    reason=result.reason,
                    llm_latency_s=result.latency_s,
                    solver_scores=solver_scores,
                )
            problem = f"LLM returned illegal/invalid move {result.move!r} (raw={result.content!r}, legal={legal})"

        if solver_scores is None:
            solver_scores = self.solver.score_moves(board)
        move = max(solver_scores, key=solver_scores.__getitem__)
        self.stats.fallbacks += 1
        log.warning("%s: %s -> falling back to solver move %s", self.name, problem, move)
        return Decision(
            move=move,
            source="fallback",
            reason=result.reason if result else None,
            llm_latency_s=result.latency_s if result else None,
            solver_scores=solver_scores,
        )

    def close(self) -> None:
        self.client.close()


class LLMPolicy(_LLMBackedPolicy):
    """Pure LLM: sees only the board and the legal moves. The solver is used only as fallback."""

    name = "llm"

    def _decide(self, board: int, legal: list[Move]) -> Decision:
        return self._ask(board, legal, None, want_reason=False)


class HybridPolicy(_LLMBackedPolicy):
    """Solver scores every legal move on the CPU; the LLM sees the scores and picks."""

    name = "hybrid"

    def __init__(self, client: LLMClient, solver: ExpectimaxSolver | None = None, want_reason: bool = False) -> None:
        super().__init__(client, solver)
        self.want_reason = want_reason

    def _decide(self, board: int, legal: list[Move]) -> Decision:
        scores = self.solver.score_moves(board)
        return self._ask(board, legal, scores, want_reason=self.want_reason)

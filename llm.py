"""Minimal LLM client for Ollama and llama.cpp's llama-server.

Design for low latency on an iGPU:
  * single-turn requests (system + user), no history, context <= 2048
  * output constrained by JSON schema to the enum "up"|"down"|"left"|"right"
    (a bare JSON string, ~4 output tokens; an object only when a reason is wanted)
  * thinking disabled on every request, and every response is checked for a
    reasoning block (Ollama ``message.thinking``, llama-server
    ``reasoning_content``, or a literal ``<think>`` in the content)
  * Ollama: all layers offloaded (num_gpu), keep_alive so the model stays loaded
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests

import engine
from config import LLMConfig
from engine import MOVES, Move

log = logging.getLogger("llm")

# Prompts are deliberately tiny. Qwen 3.5 is a hybrid linear-attention model, so the
# server cannot reuse a cached system-prompt prefix across different boards: every
# prompt token is paid on every move (~10-15 ms each on an Iris Xe iGPU).
SYSTEM_PROMPT = (
    "2048 game. Pick one legal move. Keep the biggest tile in the top-left corner: "
    "prefer up or left, then right; down only as a last resort. Prefer merges."
)

HYBRID_SYSTEM_PROMPT = (
    "2048 game. Pick one legal move. An expectimax solver scored the moves "
    "(100 = its best). Usually pick the top score; keep the biggest tile in its corner."
)

MOVE_RE = re.compile(r"\b(up|down|left|right)\b", re.IGNORECASE)


class LLMError(RuntimeError):
    pass


class ReasoningDetected(LLMError):
    pass


@dataclass
class LLMResult:
    move: Move | None
    reason: str | None
    content: str
    latency_s: float  # wall-clock round trip
    prompt_tokens: int
    completion_tokens: int
    gen_tokens_per_s: float | None  # server-reported generation speed
    prompt_tokens_per_s: float | None
    reasoning_detected: bool
    load_s: float = 0.0  # Ollama: model load time included in this call


def render_board(board: int) -> str:
    return engine.render(board, empty=".")


def move_schema(moves: list[Move] | tuple[Move, ...], with_reason: bool, reason_max_chars: int) -> dict[str, Any]:
    """Output schema. Without a reason the root is a bare string enum, so the model emits
    e.g. ``"left"`` (~4 tokens) instead of a pretty-printed object (~12 tokens)."""
    enum = {"type": "string", "enum": list(moves)}
    if not with_reason:
        return enum
    props = {"move": enum, "reason": {"type": "string", "maxLength": reason_max_chars}}
    return {"type": "object", "properties": props, "required": ["move", "reason"], "additionalProperties": False}


def scale_scores(scores: dict[Move, float]) -> dict[Move, int]:
    """Rescale solver values to 0..100 across the legal moves.

    Only a move tied with the best gets 100; others are capped at 99 so rounding
    never makes a worse move look equal to the best.
    """
    if not scores:
        return {}
    hi, lo = max(scores.values()), min(scores.values())
    if hi - lo < 1e-9 * max(1.0, abs(hi)):
        return {m: 100 for m in scores}
    return {m: 100 if v == hi else min(99, round(100 * (v - lo) / (hi - lo))) for m, v in scores.items()}


def build_user_prompt(board: int, legal: list[Move], solver_scores: dict[Move, float] | None = None) -> str:
    lines = [render_board(board), "Legal: " + " ".join(legal)]
    if solver_scores:
        scaled = scale_scores(solver_scores)
        ranked = sorted(scaled, key=lambda m: -scaled[m])
        lines.append("Scores: " + ", ".join(f"{m} {scaled[m]}" for m in ranked))
    return "\n".join(lines)


def parse_move(content: str) -> tuple[Move | None, str | None]:
    """Parse {"move": ..., "reason": ...}; tolerate truncated JSON by regex fallback."""
    text = content.strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            move = str(data.get("move", "")).strip().lower()
            reason = data.get("reason")
            return (move if move in MOVES else None), (str(reason) if reason is not None else None)  # type: ignore[return-value]
        if isinstance(data, str) and data.strip().lower() in MOVES:
            return data.strip().lower(), None  # type: ignore[return-value]
    except json.JSONDecodeError:
        pass
    m = MOVE_RE.search(text)
    return (m.group(1).lower() if m else None), None  # type: ignore[return-value]


def _has_think_tag(content: str) -> bool:
    return "<think>" in content or "</think>" in content


class LLMClient:
    def __init__(self, cfg: LLMConfig, call_log: Path | None = None) -> None:
        self.cfg = cfg
        self.session = requests.Session()
        if call_log:
            call_log.parent.mkdir(parents=True, exist_ok=True)
        self.call_log = call_log.open("a", encoding="utf-8") if call_log else None
        self._send_think_flag = True  # Ollama: dropped if the model rejects the parameter

    # -- public API ---------------------------------------------------------

    @property
    def base_url(self) -> str:
        return (self.cfg.ollama_url if self.cfg.backend == "ollama" else self.cfg.llamacpp_url).rstrip("/")

    def check(self) -> str:
        """Verify the backend is reachable (and, for Ollama, that the model is pulled)."""
        try:
            if self.cfg.backend == "ollama":
                r = self.session.get(f"{self.base_url}/api/tags", timeout=5)
                r.raise_for_status()
                names = {m.get("name", "") for m in r.json().get("models", [])}
                want = self.cfg.model if ":" in self.cfg.model else f"{self.cfg.model}:latest"
                if want not in names:
                    raise LLMError(
                        f"model {self.cfg.model!r} not found in Ollama (have: {sorted(names) or 'none'}). "
                        f"Run: ollama pull {self.cfg.model}"
                    )
                return f"ollama @ {self.base_url}, model {self.cfg.model}"
            r = self.session.get(f"{self.base_url}/v1/models", timeout=5)
            r.raise_for_status()
            ids = [m.get("id", "?") for m in r.json().get("data", [])]
            return f"llama-server @ {self.base_url}, model {', '.join(ids) or '?'}"
        except requests.RequestException as e:
            raise LLMError(f"cannot reach {self.cfg.backend} at {self.base_url}: {e}") from e

    def choose_move(
        self,
        board: int,
        legal: list[Move],
        solver_scores: dict[Move, float] | None = None,
        want_reason: bool = False,
    ) -> LLMResult:
        enum = legal if self.cfg.legal_only_enum else MOVES
        schema = move_schema(enum, want_reason, self.cfg.reason_max_chars)
        system = HYBRID_SYSTEM_PROMPT if solver_scores else SYSTEM_PROMPT
        user = build_user_prompt(board, legal, solver_scores)
        max_tokens = self.cfg.max_tokens_reason if want_reason else self.cfg.max_tokens
        result = self._complete(system, user, schema, max_tokens)
        self._log_call(board, legal, user, result)
        return result

    def warmup(self) -> LLMResult:
        """Load the model (first call pays the load time) so later latencies are honest."""
        b = engine.from_grid([[2, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        return self.choose_move(b, engine.legal_moves(b))

    def close(self) -> None:
        self.session.close()
        if self.call_log:
            self.call_log.close()

    # -- backends -----------------------------------------------------------

    def _complete(self, system: str, user: str, schema: dict[str, Any], max_tokens: int) -> LLMResult:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        start = time.perf_counter()
        try:
            if self.cfg.backend == "ollama":
                result = self._ollama(messages, schema, max_tokens, start)
            elif self.cfg.backend == "llamacpp":
                result = self._llamacpp(messages, schema, max_tokens, start)
            else:
                raise LLMError(f"unknown backend {self.cfg.backend!r}")
        except requests.RequestException as e:
            raise LLMError(f"{self.cfg.backend} request failed: {e}") from e

        if result.reasoning_detected:
            msg = (
                "reasoning/thinking block detected in LLM response - thinking mode is still on "
                f"({result.completion_tokens} output tokens, {result.latency_s:.2f}s)"
            )
            if self.cfg.strict_no_think:
                raise ReasoningDetected(msg)
            log.warning(msg)
        log.info(
            "llm %s move=%s latency=%.0fms prompt_tok=%d out_tok=%d gen=%s tok/s",
            self.cfg.backend,
            result.move,
            result.latency_s * 1000,
            result.prompt_tokens,
            result.completion_tokens,
            f"{result.gen_tokens_per_s:.1f}" if result.gen_tokens_per_s else "?",
        )
        return result

    def _ollama(self, messages: list[dict[str, str]], schema: dict[str, Any], max_tokens: int, start: float) -> LLMResult:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": False,
            "format": schema,
            "keep_alive": self.cfg.keep_alive,
            "options": {
                "num_ctx": self.cfg.num_ctx,
                "num_gpu": self.cfg.num_gpu,
                "num_predict": max_tokens,
                "temperature": self.cfg.temperature,
            },
        }
        if self._send_think_flag:
            payload["think"] = False
        r = self.session.post(f"{self.base_url}/api/chat", json=payload, timeout=self.cfg.timeout_s)
        if r.status_code == 400 and "think" in r.text.lower() and self._send_think_flag:
            # Models without a thinking mode may reject the flag; they cannot think anyway.
            log.info("model rejected 'think' parameter (%s); retrying without it", r.text.strip()[:120])
            self._send_think_flag = False
            payload.pop("think")
            r = self.session.post(f"{self.base_url}/api/chat", json=payload, timeout=self.cfg.timeout_s)
        if r.status_code != 200:
            raise LLMError(f"ollama HTTP {r.status_code}: {r.text.strip()[:300]}")
        latency = time.perf_counter() - start
        data = r.json()
        msg = data.get("message", {})
        content: str = msg.get("content", "") or ""
        thinking: str = msg.get("thinking", "") or ""
        move, reason = parse_move(content)
        eval_n = int(data.get("eval_count", 0))
        eval_ns = int(data.get("eval_duration", 0))
        pe_n = int(data.get("prompt_eval_count", 0))
        pe_ns = int(data.get("prompt_eval_duration", 0))
        return LLMResult(
            move=move,
            reason=reason,
            content=content,
            latency_s=latency,
            prompt_tokens=pe_n,
            completion_tokens=eval_n,
            gen_tokens_per_s=(eval_n / (eval_ns / 1e9)) if eval_ns else None,
            prompt_tokens_per_s=(pe_n / (pe_ns / 1e9)) if pe_ns else None,
            reasoning_detected=bool(thinking.strip()) or _has_think_tag(content),
            load_s=int(data.get("load_duration", 0)) / 1e9,
        )

    def _llamacpp(self, messages: list[dict[str, str]], schema: dict[str, Any], max_tokens: int, start: float) -> LLMResult:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": False,
            "temperature": self.cfg.temperature,
            "max_tokens": max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "move", "strict": True, "schema": schema},
            },
            # Qwen chat template switch; needs llama-server --jinja.
            "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": True,  # reuse the KV cache for the shared system-prompt prefix
        }
        r = self.session.post(f"{self.base_url}/v1/chat/completions", json=payload, timeout=self.cfg.timeout_s)
        if r.status_code != 200:
            raise LLMError(f"llama-server HTTP {r.status_code}: {r.text.strip()[:300]}")
        latency = time.perf_counter() - start
        data = r.json()
        msg = (data.get("choices") or [{}])[0].get("message", {})
        content: str = msg.get("content", "") or ""
        reasoning: str = msg.get("reasoning_content", "") or ""
        move, reason = parse_move(content)
        usage = data.get("usage", {})
        timings = data.get("timings", {})
        return LLMResult(
            move=move,
            reason=reason,
            content=content,
            latency_s=latency,
            prompt_tokens=int(usage.get("prompt_tokens", timings.get("prompt_n", 0))),
            completion_tokens=int(usage.get("completion_tokens", timings.get("predicted_n", 0))),
            gen_tokens_per_s=timings.get("predicted_per_second"),
            prompt_tokens_per_s=timings.get("prompt_per_second"),
            reasoning_detected=bool(reasoning.strip()) or _has_think_tag(content),
        )

    # -- logging ------------------------------------------------------------

    def _log_call(self, board: int, legal: list[Move], prompt: str, result: LLMResult) -> None:
        if not self.call_log:
            return
        rec = {"ts": time.time(), "backend": self.cfg.backend, "model": self.cfg.model, "board": engine.to_grid(board),
               "legal": legal, **asdict(result)}
        self.call_log.write(json.dumps(rec) + "\n")
        self.call_log.flush()

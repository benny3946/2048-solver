"""LLM client + LLM-backed policies against a fake in-process HTTP server (no model needed)."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

import engine
from config import LLMConfig
from llm import LLMClient, ReasoningDetected, build_user_prompt, parse_move, scale_scores
from policies import HybridPolicy, LLMPolicy
from solver import ExpectimaxSolver


class FakeServer:
    """Answers Ollama /api/chat and llama-server /v1/chat/completions with a scripted move."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.reply_move = "left"
        self.reply_content: str | None = None  # overrides reply_move
        self.thinking = ""
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, obj: dict[str, Any]) -> None:
                body = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/api/tags":
                    self._send({"models": [{"name": "qwen3.5:4b"}]})
                else:
                    self._send({"data": [{"id": "qwen.gguf"}]})

            def do_POST(self) -> None:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append((self.path, payload))
                content = fake.reply_content or json.dumps(fake.reply_move)
                if self.path == "/api/chat":
                    msg: dict[str, Any] = {"role": "assistant", "content": content}
                    if fake.thinking:
                        msg["thinking"] = fake.thinking
                    self._send({"message": msg, "eval_count": 6, "eval_duration": 200_000_000,
                                "prompt_eval_count": 120, "prompt_eval_duration": 100_000_000})
                else:
                    msg = {"role": "assistant", "content": content}
                    if fake.thinking:
                        msg["reasoning_content"] = fake.thinking
                    self._send({"choices": [{"message": msg}],
                                "usage": {"prompt_tokens": 120, "completion_tokens": 6},
                                "timings": {"predicted_per_second": 30.0, "prompt_per_second": 900.0}})

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()


@pytest.fixture
def server() -> Iterator[FakeServer]:
    s = FakeServer()
    yield s
    s.close()


def _cfg(server: FakeServer, backend: str) -> LLMConfig:
    return LLMConfig(backend=backend, ollama_url=server.url, llamacpp_url=server.url)  # type: ignore[arg-type]


BOARD = engine.from_grid([[1024, 256, 64, 8], [512, 128, 16, 4], [32, 16, 2, 0], [4, 2, 0, 0]])


def test_ollama_request_disables_thinking_and_offloads(server: FakeServer) -> None:
    client = LLMClient(_cfg(server, "ollama"))
    assert "ollama" in client.check()
    res = client.choose_move(BOARD, engine.legal_moves(BOARD))
    assert res.move == "left" and not res.reasoning_detected
    assert res.completion_tokens == 6 and res.gen_tokens_per_s == pytest.approx(30.0)
    path, p = server.requests[-1]
    assert path == "/api/chat"
    assert p["think"] is False and p["stream"] is False
    assert p["keep_alive"] == "30m"
    assert p["options"]["num_gpu"] == 999 and p["options"]["num_ctx"] == 2048
    assert p["options"]["num_predict"] <= 8
    assert p["format"] == {"type": "string", "enum": ["up", "down", "left", "right"]}
    assert len(p["messages"]) == 2  # system + user, no history


def test_llamacpp_request_uses_schema_and_template_switch(server: FakeServer) -> None:
    client = LLMClient(_cfg(server, "llamacpp"))
    res = client.choose_move(BOARD, engine.legal_moves(BOARD))
    assert res.move == "left" and res.gen_tokens_per_s == 30.0
    path, p = server.requests[-1]
    assert path == "/v1/chat/completions"
    assert p["chat_template_kwargs"] == {"enable_thinking": False}
    assert p["response_format"]["type"] == "json_schema"
    assert p["response_format"]["json_schema"]["schema"]["enum"] == ["up", "down", "left", "right"]
    assert p["max_tokens"] <= 8


@pytest.mark.parametrize("backend", ["ollama", "llamacpp"])
def test_reasoning_block_is_detected(server: FakeServer, backend: str) -> None:
    server.thinking = "Let me think about the board..."
    res = LLMClient(_cfg(server, backend)).choose_move(BOARD, engine.legal_moves(BOARD))
    assert res.reasoning_detected
    cfg = _cfg(server, backend)
    cfg.strict_no_think = True
    with pytest.raises(ReasoningDetected):
        LLMClient(cfg).choose_move(BOARD, engine.legal_moves(BOARD))


def test_think_tag_in_content_is_detected(server: FakeServer) -> None:
    server.reply_content = '<think>hmm</think>{"move": "up"}'
    res = LLMClient(_cfg(server, "ollama")).choose_move(BOARD, engine.legal_moves(BOARD))
    assert res.reasoning_detected


def test_llm_policy_falls_back_on_illegal_move(server: FakeServer) -> None:
    board = engine.from_grid([[2, 4, 2, 4], [0, 0, 0, 0], [0, 0, 0, 0], [8, 0, 0, 0]])
    # legal: up, down, right; "left" is illegal on this board
    assert "left" not in engine.legal_moves(board)
    server.reply_move = "left"
    policy = LLMPolicy(LLMClient(_cfg(server, "ollama")), ExpectimaxSolver(depth=2))
    d = policy.choose(board)
    assert d.source == "fallback"
    assert d.move == ExpectimaxSolver(depth=2).best_move(board)
    assert policy.stats.fallbacks == 1 and policy.stats.llm_calls == 1


def test_llm_policy_falls_back_when_server_down() -> None:
    cfg = LLMConfig(backend="ollama", ollama_url="http://127.0.0.1:9", timeout_s=2)
    policy = LLMPolicy(LLMClient(cfg), ExpectimaxSolver(depth=1))
    d = policy.choose(BOARD)
    assert d.source == "fallback" and d.move in engine.legal_moves(BOARD)


def test_hybrid_sends_scores_and_accepts_llm_pick(server: FakeServer) -> None:
    server.reply_move = "down"
    policy = HybridPolicy(LLMClient(_cfg(server, "ollama")), ExpectimaxSolver(depth=2))
    d = policy.choose(BOARD)
    assert d.source == "llm" and d.move == "down"
    assert d.solver_scores and set(d.solver_scores) == set(engine.legal_moves(BOARD))
    user_msg = server.requests[-1][1]["messages"][1]["content"]
    assert "Scores:" in user_msg and "100" in user_msg


def test_hybrid_reason_schema(server: FakeServer) -> None:
    server.reply_content = json.dumps({"move": "right", "reason": "keeps corner"})
    policy = HybridPolicy(LLMClient(_cfg(server, "ollama")), ExpectimaxSolver(depth=1), want_reason=True)
    d = policy.choose(BOARD)
    assert d.move == "right" and d.reason == "keeps corner"
    fmt = server.requests[-1][1]["format"]
    assert fmt["required"] == ["move", "reason"]


def test_forced_move_skips_llm(server: FakeServer) -> None:
    board = engine.from_grid([[2, 4, 2, 4], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    policy = LLMPolicy(LLMClient(_cfg(server, "ollama")))
    d = policy.choose(board)
    assert d.move == "down" and d.source == "forced" and not server.requests


def test_parse_move_variants() -> None:
    assert parse_move('{"move": "up"}') == ("up", None)
    assert parse_move('{"move": "Left", "reason": "x"}') == ("left", "x")
    assert parse_move('{"move": "right", "reason": "trunc') == ("right", None)  # truncated JSON
    assert parse_move('"down"') == ("down", None)
    assert parse_move("nonsense") == (None, None)


def test_prompt_is_compact() -> None:
    text = build_user_prompt(BOARD, engine.legal_moves(BOARD), {"down": 10.0, "right": 20.0})
    assert "1024" in text and "right 100, down 0" in text
    assert len(text) < 200
    assert scale_scores({"up": 5.0, "left": 5.0}) == {"up": 100, "left": 100}
    assert scale_scores({"up": 1000.0, "left": 999.9, "down": 0.0}) == {"up": 100, "left": 99, "down": 0}

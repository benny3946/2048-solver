"""Configuration: dataclass defaults <- config.toml (optional) <- CLI flags."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

Backend = Literal["ollama", "llamacpp"]

DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.toml")


@dataclass
class LLMConfig:
    backend: Backend = "ollama"
    # Small Qwen 3.5 at Q4 (~3 GB). For llama-server the model is whatever the
    # server was started with; this name is only sent for logging.
    model: str = "qwen3.5:4b"
    ollama_url: str = "http://127.0.0.1:11434"
    llamacpp_url: str = "http://127.0.0.1:8080"
    num_ctx: int = 2048
    num_gpu: int = 999  # Ollama: layers to offload; 999 = all layers on the (i)GPU
    keep_alive: str = "30m"  # Ollama: keep the model resident between moves
    temperature: float = 0.0
    max_tokens: int = 8  # "right" is ~4 tokens incl. EOS; leave a little slack
    max_tokens_reason: int = 32  # hybrid with a short reason (~7 tokens/s: each token costs ~0.15 s)
    reason_max_chars: int = 40
    timeout_s: float = 120.0  # first call may include model load
    # Constrain the output enum to the currently legal moves instead of all four.
    # Off by default so illegal picks (and the fallback path) stay measurable.
    legal_only_enum: bool = False
    # Raise instead of warn if a reasoning/thinking block is detected in a response.
    strict_no_think: bool = False


@dataclass
class SolverConfig:
    depth: int = 0  # 0 = adaptive (3, or 4 on crowded boards)
    prob_cutoff: float = 0.0001


@dataclass
class BrowserConfig:
    url: str = "https://play2048.co/"
    headless: bool = False
    keep_going: bool = True  # click "keep going" after reaching 2048
    max_moves: int = 0  # 0 = until game over
    settle_timeout_ms: int = 3000
    slow_mo_ms: int = 0
    block_third_party: bool = True  # abort ad/tracker requests: much less RAM/CPU
    pause_at_end_s: float = 3.0  # headed mode: leave the final board visible briefly
    # Chromium flags to keep RAM low and leave the iGPU to the LLM.
    chromium_args: list[str] = field(
        default_factory=lambda: [
            "--disable-gpu",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-component-update",
            "--no-first-run",
            "--renderer-process-limit=2",
            "--js-flags=--max-old-space-size=256",
        ]
    )


@dataclass
class HybridConfig:
    want_reason: bool = False


@dataclass
class AppConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    browser: BrowserConfig = field(default_factory=BrowserConfig)
    hybrid: HybridConfig = field(default_factory=HybridConfig)


def _apply(section: Any, values: dict[str, Any], name: str) -> None:
    known = {f.name for f in fields(section)}
    for key, value in values.items():
        if key not in known:
            raise ValueError(f"unknown config key [{name}] {key}")
        setattr(section, key, value)


def load_config(path: Path | None = None) -> AppConfig:
    cfg = AppConfig()
    path = path or DEFAULT_CONFIG_PATH
    if path.exists():
        with path.open("rb") as f:
            data = tomllib.load(f)
        for name, values in data.items():
            if not hasattr(cfg, name):
                raise ValueError(f"unknown config section [{name}] in {path}")
            _apply(getattr(cfg, name), values, name)
    return cfg

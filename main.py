"""CLI entry point.

  python main.py simulate --policy all --games 50
  python main.py bench [--hybrid]
  python main.py browser --policy hybrid
"""

from __future__ import annotations

import argparse
import logging
import random
import statistics
import sys
import time
from pathlib import Path

import engine
from config import AppConfig, load_config
from policies import ExpectimaxPolicy, HybridPolicy, LLMPolicy, Policy
from solver import ExpectimaxSolver

POLICY_NAMES = ("llm", "expectimax", "hybrid")
LLM_POLICIES = ("llm", "hybrid")


def make_solver(cfg: AppConfig) -> ExpectimaxSolver:
    return ExpectimaxSolver(depth=cfg.solver.depth, prob_cutoff=cfg.solver.prob_cutoff)


def make_client(cfg: AppConfig, call_log: Path | None = None):  # -> llm.LLMClient
    from llm import LLMClient

    return LLMClient(cfg.llm, call_log=call_log)


def make_policy(name: str, cfg: AppConfig, call_log: Path | None = None) -> Policy:
    if name == "expectimax":
        return ExpectimaxPolicy(make_solver(cfg))
    if name == "llm":
        return LLMPolicy(make_client(cfg, call_log), make_solver(cfg))
    if name == "hybrid":
        return HybridPolicy(make_client(cfg, call_log), make_solver(cfg), want_reason=cfg.hybrid.want_reason)
    raise ValueError(f"unknown policy {name!r}")


def check_backend(cfg: AppConfig) -> str | None:
    """Return None if the LLM backend is usable, else an error message. Also loads the model."""
    from llm import LLMError

    client = make_client(cfg)
    try:
        desc = client.check()
        warm = client.warmup()
        print(f"LLM backend: {desc} (warm-up {warm.latency_s:.1f}s, load {warm.load_s:.1f}s)")
        if warm.reasoning_detected:
            print("WARNING: warm-up response contained a reasoning block; thinking is still on.")
        return None
    except LLMError as e:
        return str(e)
    finally:
        client.close()


# ---------------------------------------------------------------------------
# simulate
# ---------------------------------------------------------------------------

def cmd_simulate(args: argparse.Namespace, cfg: AppConfig) -> int:
    import simulate

    names = list(POLICY_NAMES) if args.policy == "all" else [args.policy]
    if any(n in LLM_POLICIES for n in names):
        err = check_backend(cfg)
        if err:
            if args.policy != "all":
                print(f"error: {err}", file=sys.stderr)
                return 2
            print(f"LLM backend unavailable, skipping llm/hybrid: {err}", file=sys.stderr)
            names = [n for n in names if n not in LLM_POLICIES]

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out)
    call_log = Path(args.llm_log) if args.llm_log else None
    all_results: list[simulate.GameResult] = []
    summaries: list[simulate.Summary] = []

    for name in names:
        workers = args.workers if name == "expectimax" else 1
        print(f"== {name}: {args.games} games (seed={args.seed}, workers={workers}) ==", flush=True)
        results = simulate.run_policy(
            lambda: make_policy(name, cfg, call_log),
            games=args.games,
            base_seed=args.seed,
            max_moves=args.max_moves,
            workers=workers,
            solver_args=(cfg.solver.depth, cfg.solver.prob_cutoff) if name == "expectimax" else None,
            on_result=lambda r: print("  " + simulate.result_line(r), flush=True),
        )
        all_results.extend(results)
        summaries.append(simulate.summarise(results))

    games_csv = out_dir / f"games-{stamp}.csv"
    summary_csv = out_dir / f"summary-{stamp}.csv"
    simulate.write_csv(games_csv, all_results)
    simulate.write_csv(summary_csv, summaries)
    print()
    print(simulate.format_summary_table(summaries))
    print(f"\nWrote {games_csv} and {summary_csv}" + (f" and {call_log}" if call_log else ""))
    return 0


# ---------------------------------------------------------------------------
# bench
# ---------------------------------------------------------------------------

def bench_boards(n: int, seed: int) -> list[int]:
    """Realistic boards from early to late game: play a greedy depth-1 solver for a random number of moves."""
    rng = random.Random(seed)
    quick = ExpectimaxSolver(depth=1)
    boards: list[int] = []
    for i in range(n):
        game = engine.Game(seed=seed * 1000 + i)
        target = rng.randint(10, 700)
        while game.moves < target and not game.is_over():
            game.step(quick.best_move(game.board) or "up")
        if game.is_over():  # keep only boards that still have a decision to make
            game = engine.Game(seed=seed * 1000 + i + 500)
        boards.append(game.board)
    return boards


def _pct(values: list[float], p: float) -> float:
    s = sorted(values)
    k = max(0, min(len(s) - 1, round(p * (len(s) - 1))))
    return s[k]


def ollama_offload_report(cfg: AppConfig) -> str | None:
    """Ask Ollama how much of the loaded model sits in (i)GPU memory."""
    import requests

    try:
        r = requests.get(f"{cfg.llm.ollama_url.rstrip('/')}/api/ps", timeout=5)
        for m in r.json().get("models", []):
            if m.get("name", "").startswith(cfg.llm.model.split(":")[0]):
                size, vram = m.get("size", 0), m.get("size_vram", 0)
                pct = 100 * vram / size if size else 0
                return f"{m['name']}: {size / 2**30:.2f} GiB total, {pct:.0f}% on GPU" + (
                    "" if pct >= 99 else "  <-- NOT fully offloaded"
                )
    except Exception as e:  # informational only
        return f"(could not query /api/ps: {e})"
    return None


def cmd_bench(args: argparse.Namespace, cfg: AppConfig) -> int:
    from llm import LLMError

    client = make_client(cfg, Path(args.llm_log) if args.llm_log else None)
    try:
        print(client.check())
        warm = client.warmup()
        print(f"warm-up: {warm.latency_s * 1000:.0f} ms (model load {warm.load_s:.2f}s)")
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        client.close()
        return 2

    solver = ExpectimaxSolver()
    boards = bench_boards(args.calls, args.seed)
    lat: list[float] = []
    gen_tps: list[float] = []
    prompt_tps: list[float] = []
    prompt_tok: list[int] = []
    out_tok: list[int] = []
    invalid = illegal = reasoning = 0
    try:
        for i, b in enumerate(boards):
            legal = engine.legal_moves(b)
            scores = solver.score_moves(b) if args.hybrid else None
            res = client.choose_move(b, legal, scores, want_reason=args.reason)
            lat.append(res.latency_s)
            prompt_tok.append(res.prompt_tokens)
            out_tok.append(res.completion_tokens)
            if res.gen_tokens_per_s:
                gen_tps.append(res.gen_tokens_per_s)
            if res.prompt_tokens_per_s:
                prompt_tps.append(res.prompt_tokens_per_s)
            invalid += res.move is None
            illegal += res.move is not None and res.move not in legal
            reasoning += res.reasoning_detected
            print(
                f"  {i + 1:2d}/{len(boards)} {res.latency_s * 1000:6.0f} ms  move={res.move!s:<5} "
                f"out_tok={res.completion_tokens:<3} content={res.content!r}"
                + (f" reason={res.reason!r}" if res.reason else ""),
                flush=True,
            )
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        client.close()

    total_out = sum(out_tok)
    ms = [x * 1000 for x in lat]
    print()
    print(f"backend       : {cfg.llm.backend}  model: {cfg.llm.model}  prompt: {'hybrid' if args.hybrid else 'llm'}")
    print(f"calls         : {len(lat)}")
    print(f"latency       : mean {statistics.mean(ms):.0f} ms  p50 {_pct(ms, .5):.0f} ms  p95 {_pct(ms, .95):.0f} ms  max {max(ms):.0f} ms")
    print(f"tokens        : prompt {statistics.mean(prompt_tok):.0f} avg, output {statistics.mean(out_tok):.1f} avg")
    if gen_tps:
        print(f"generation    : {statistics.mean(gen_tps):.1f} tok/s (server-reported)")
    if prompt_tps:
        print(f"prompt eval   : {statistics.mean(prompt_tps):.0f} tok/s (server-reported; low when prefix cache hits)")
    print(f"end-to-end    : {total_out / sum(lat):.1f} output tok/s incl. prompt + HTTP")
    print(f"invalid/illeg.: {invalid} unparseable, {illegal} illegal")
    print(f"reasoning     : {'NONE detected (thinking is off)' if reasoning == 0 else f'{reasoning} responses contained a reasoning block -- thinking is still ON'}")
    if cfg.llm.backend == "ollama":
        rep = ollama_offload_report(cfg)
        if rep:
            print(f"offload       : {rep}")
    return 0 if reasoning == 0 else 1


# ---------------------------------------------------------------------------
# browser
# ---------------------------------------------------------------------------

def cmd_browser(args: argparse.Namespace, cfg: AppConfig) -> int:
    import browser

    if args.policy in LLM_POLICIES:
        err = check_backend(cfg)
        if err:
            print(f"error: {err}", file=sys.stderr)
            return 2
    if args.headless:
        cfg.browser.headless = True
    if args.max_moves is not None:
        cfg.browser.max_moves = args.max_moves
    if args.no_keep_going:
        cfg.browser.keep_going = False
    policy = make_policy(args.policy, cfg, Path(args.llm_log) if args.llm_log else None)
    try:
        result = browser.play(policy, cfg.browser, games=args.games)
    finally:
        policy.close()
    for r in result:
        print(r)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="2048 with a local LLM and an expectimax baseline")
    p.add_argument("--config", type=Path, default=None, help="path to config.toml (default: ./config.toml if present)")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging, incl. every LLM call")

    common = argparse.ArgumentParser(add_help=False)
    g = common.add_argument_group("LLM")
    g.add_argument("--backend", choices=("ollama", "llamacpp"), help="LLM backend")
    g.add_argument("--model", help="model name (Ollama tag, e.g. qwen3.5:4b)")
    g.add_argument("--url", help="backend base URL")
    g.add_argument("--num-gpu", type=int, help="Ollama: layers to offload (999 = all, 0 = CPU only)")
    g.add_argument("--reason", action="store_true", help="hybrid: ask for a short reason with each move")
    g.add_argument("--legal-only-enum", action="store_true", help="constrain the output enum to legal moves only")
    g.add_argument("--llm-log", default=None, help="append every LLM call to this JSONL file")
    g.add_argument("--depth", type=int, default=None, help="solver depth (0 = adaptive)")

    sub = p.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("simulate", parents=[common], help="headless games, results to CSV")
    sim.add_argument("--policy", choices=(*POLICY_NAMES, "all"), default="all")
    sim.add_argument("--games", type=int, default=10)
    sim.add_argument("--seed", type=int, default=None, help="base seed; game i uses seed+i")
    sim.add_argument("--max-moves", type=int, default=0, help="stop each game after N moves (0 = no limit)")
    sim.add_argument("--workers", type=int, default=0, help="processes for expectimax games (0 = cores-1)")
    sim.add_argument("--out", default="results")

    bench = sub.add_parser("bench", parents=[common], help="LLM latency benchmark on random boards")
    bench.add_argument("--calls", type=int, default=20)
    bench.add_argument("--seed", type=int, default=0)
    bench.add_argument("--hybrid", action="store_true", help="benchmark the hybrid prompt (with solver scores)")

    br = sub.add_parser("browser", parents=[common], help="play on play2048.co with Playwright")
    br.add_argument("--policy", choices=POLICY_NAMES, default="hybrid")
    br.add_argument("--games", type=int, default=1)
    br.add_argument("--headless", action="store_true")
    br.add_argument("--max-moves", type=int, default=None)
    br.add_argument("--no-keep-going", action="store_true", help="stop at the 'you win' screen")
    return p


def apply_cli_overrides(args: argparse.Namespace, cfg: AppConfig) -> None:
    if args.backend:
        cfg.llm.backend = args.backend
    if args.model:
        cfg.llm.model = args.model
    if args.url:
        if cfg.llm.backend == "ollama":
            cfg.llm.ollama_url = args.url
        else:
            cfg.llm.llamacpp_url = args.url
    if args.num_gpu is not None:
        cfg.llm.num_gpu = args.num_gpu
    if args.reason:
        cfg.hybrid.want_reason = True
    if args.legal_only_enum:
        cfg.llm.legal_only_enum = True
    if args.depth is not None:
        cfg.solver.depth = args.depth


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("urllib3", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = load_config(args.config)
    apply_cli_overrides(args, cfg)

    if args.command == "simulate":
        import simulate

        # Per-call LLM latency lines are logged at INFO; in long simulations keep them to -v or --llm-log.
        if not args.verbose:
            logging.getLogger("llm").setLevel(logging.WARNING)
        if args.workers <= 0:
            args.workers = simulate.default_workers()
        return cmd_simulate(args, cfg)
    if args.command == "bench":
        logging.getLogger("llm").setLevel(logging.DEBUG if args.verbose else logging.WARNING)
        return cmd_bench(args, cfg)
    if args.command == "browser":
        return cmd_browser(args, cfg)
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())

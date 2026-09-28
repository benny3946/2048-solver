# 2048 with a small local LLM (+ expectimax baseline)

Plays [2048](https://play2048.co/) three ways:

| policy       | what decides the move                                                        |
|--------------|-------------------------------------------------------------------------------|
| `llm`        | a small local LLM sees the board and the legal moves                          |
| `expectimax` | pure-Python expectimax solver (CPU only)                                      |
| `hybrid`     | the solver scores every legal move on the CPU; the LLM sees the scores and picks |

All policies only ever play moves that change the board. If the LLM returns an
illegal/unparseable move (or the call fails), the best legal solver move is played
instead and the fallback is logged and counted.

Built for a laptop with an **integrated GPU and 16 GB shared RAM**: the model is
fully offloaded to the iGPU, the solver runs on the CPU, prompts are tiny, output
is a constrained 4-way enum, and thinking mode is disabled and verified off on
every call.

## Files

| file          | purpose |
|---------------|---------|
| `engine.py`   | 2048 rules. 64-bit bitboard (4-bit log2 per cell) + 65536-entry row tables; grid helpers. No dependencies. |
| `solver.py`   | Expectimax (empty cells, merges, monotonicity, smoothness, max-tile-in-corner). `ExpectimaxSolver.score_moves(board) -> dict[move, float]`. |
| `llm.py`      | Client for Ollama and llama.cpp `llama-server`. Board as a compact text grid, JSON-schema-constrained output, per-call latency logging. |
| `policies.py` | `LLMPolicy`, `ExpectimaxPolicy`, `HybridPolicy` behind one `Policy.choose(board)` interface. |
| `simulate.py` | Headless runner: N games per policy, seeds, CSV output, summary table. |
| `browser.py`  | Playwright (Chromium) controller for play2048.co. |
| `main.py`     | CLI: `simulate`, `bench`, `browser`. |
| `config.py`   | Defaults; override with `config.toml` (see `config.example.toml`) and CLI flags. |

## Setup

Python 3.11+ (uses `tomllib`).

```powershell
pip install -r requirements.txt
python -m playwright install chromium
python -m pytest            # engine / solver / LLM-client / simulator tests (no model needed)
```

Then set up **one or both** LLM backends.

### Backend A: Ollama

1. Install Ollama (Windows: `winget install Ollama.Ollama`, or the installer from ollama.com).
2. **Let Ollama use the iGPU.** Recent Ollama versions ship Vulkan support but *drop integrated
   GPUs by default*. The server log says `dropping integrated GPU; to enable, set OLLAMA_IGPU_ENABLE=1`.
   Set it for your user and restart Ollama (quit the tray app first):
   ```powershell
   [Environment]::SetEnvironmentVariable("OLLAMA_IGPU_ENABLE", "1", "User")
   # restart Ollama, or run the server directly:
   $env:OLLAMA_IGPU_ENABLE = "1"; ollama serve
   ```
   Check the server log (`%LOCALAPPDATA%\Ollama\server.log`) for
   `inference compute ... library=Vulkan ... type=iGPU`.
3. Pull the model: `ollama pull qwen3.5:4b` (Q4_K_M, ~3.4 GB on disk, ~2.9 GiB loaded).
4. Benchmark: `python main.py bench`. The last line should say `100% on GPU`.

Every request sets `options.num_gpu = 999` (all layers on the GPU), `num_ctx = 2048`,
`keep_alive = "30m"` (the model stays loaded between moves) and `think: false`.

### Backend B: llama.cpp `llama-server` (Vulkan)

1. Get a Vulkan build: either download a prebuilt `llama-*-bin-win-vulkan-x64.zip` from the
   llama.cpp GitHub releases, or build it yourself (needs the Vulkan SDK):
   ```powershell
   git clone https://github.com/ggml-org/llama.cpp; cd llama.cpp
   cmake -B build -DGGML_VULKAN=ON
   cmake --build build --config Release -j
   ```
2. Get a Qwen 3.5 4B `Q4_K_M` GGUF from Hugging Face. You can also use `llama-server -hf <repo>:Q4_K_M`
   to download it, or point at the blob Ollama already downloaded.
3. Start the server with all layers on the GPU and thinking off:
   ```powershell
   llama-server -m Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -c 2048 -np 1 --jinja --reasoning-budget 0 --port 8080
   ```
   `--jinja` is needed for the per-request `chat_template_kwargs: {"enable_thinking": false}` the
   client sends. `-np 1` keeps a single slot (less RAM).
4. `python main.py bench --backend llamacpp`

The client uses the OpenAI-compatible `/v1/chat/completions` endpoint with
`response_format: json_schema`. llama-server turns the schema into a grammar, so
the output can only be one of the four moves.

## Usage

```powershell
python main.py bench                                  # 20 LLM calls on random boards: mean/p95 latency, tok/s
python main.py bench --hybrid                         # same, with the hybrid prompt (solver scores)
python main.py bench --num-gpu 0 --calls 8            # compare: CPU only (Ollama)
python main.py bench --backend llamacpp               # compare backends

python main.py simulate --policy all --games 50       # CSVs land in results/
python main.py simulate --policy expectimax --games 20 --seed 0
python main.py simulate --policy llm --games 3 --seed 0 --llm-log results/llm-calls.jsonl
python main.py simulate --policy hybrid --games 3 --max-moves 300 --reason

python main.py browser --policy hybrid                # watch it play on play2048.co
python main.py browser --policy expectimax --headless --games 3
```

Common flags: `--backend {ollama,llamacpp}`, `--model`, `--url`, `--num-gpu`,
`--depth`, `--reason`, `--legal-only-enum`, `--llm-log FILE`, `-v` (logs every
LLM call with its latency).

`simulate` runs expectimax games in parallel worker processes (`--workers`, default
cores-1). LLM games always run sequentially, since there is one GPU. Output:
`results/games-*.csv` (one row per game) and `results/summary-*.csv` (per policy:
mean/median score, max-tile distribution, % reaching 2048, moves/sec, LLM fallback
rate, mean LLM latency, reasoning blocks detected).

## Measured on the development machine

i5-1145G7, Intel Iris Xe (Vulkan), 16 GB RAM, Ollama 0.34.4, `qwen3.5:4b` Q4_K_M:

| setting                         | mean latency | p95     | prompt tok | out tok |
|---------------------------------|--------------|---------|------------|---------|
| iGPU (`num_gpu=999`), llm prompt | ~2.3 s       | ~2.4 s  | 97         | 4       |
| iGPU, hybrid prompt             | ~2.3 s       | ~2.6 s  | 117        | 4       |
| iGPU, hybrid + `--reason`       | ~5.9 s       | ~7.0 s  | 120        | ~30     |
| CPU only (`num_gpu=0`)          | ~3.1 s       | ~3.6 s  | 97         | 4       |

Prompt processing dominates. Qwen 3.5 is a hybrid linear-attention model, so the
server can't reuse a cached system-prompt prefix across different boards, and every
prompt token costs ~10–15 ms on the Iris Xe. That is why the prompts are so short.
Solver: ~10 ms per move on average at the adaptive default (depth 3, depth 4 on
crowded boards), with a worst case under ~200 ms.

## How the browser controller reads the board

play2048.co (2026) is a Svelte app that draws the board on a `<canvas>` from a Web
Worker. There are no tile elements in the DOM and no game state in localStorage.
The page does post its full game state to the render worker on every move
(`{"state": "playing", "board": [[{"value": 2, "position": {"x":0,"y":0}}|null, ...]], "score": ..., "moveCount": ...}`).
`browser.py` injects an init script that wraps `window.Worker` and records the
latest posted object that has a 4×4 `board`. The match is structural, not by call
name. After each keypress the controller waits for a new state message, then for
the worker's reply to that update call (sent when the animation ends), or for 80 ms
of worker silence. Every new board is checked against the engine's prediction plus
exactly one spawned 2/4, and a mismatch is logged.

Overlays are regular DOM and are found by visible button text: "Keep going" after
2048, "New Game" / `N` to restart. Consent dialogs get the most minimal option
("Reject all" / "Decline" / "Only necessary", ...). By default all third-party
requests (ads/trackers) are blocked (`block_third_party`), which also means most
consent machinery never loads. Chromium runs with `--disable-gpu` so it doesn't
compete with the LLM for the iGPU.

## Memory budget (~8 GB target)

Measured: model 2.85 GiB loaded (in shared memory, `ollama ps`), plus the Ollama runtime and a
small KV cache at `num_ctx=2048`, plus headless Chromium with ads blocked (~370 MB across 4
processes), plus Python (~100 MB for the lookup tables and the app). That's about 3.5 GB in
total. Keep the model at ≤ ~4B Q4. If RAM is tight (the iGPU's memory *is* system RAM), close
other apps. With under ~1 GB free, Windows starts paging and latency climbs.

## Troubleshooting

- **Moves take 10+ seconds**: thinking mode is probably still on. `python main.py bench`
  prints `reasoning: NONE detected` when it's off, and it warns and counts on every call where
  the response has a `thinking` / `reasoning_content` field or a `<think>` tag.
  Ollama: make sure the model supports the `think` parameter (`ollama show qwen3.5:4b` lists
  `thinking`). llama-server: start it with `--jinja` (and `--reasoning-budget 0`). Set
  `strict_no_think = true` to abort instead of warning.
- **GPU speedup disappears / `bench` says "NOT fully offloaded"**: check `ollama ps` (should be
  `100% GPU`) and that `OLLAMA_IGPU_ENABLE=1` is set for the server process. If it is offloaded
  but slow, check the **BIOS/UEFI iGPU memory allocation (UMA frame buffer size / DVMT
  pre-allocated)**. A small or changed allocation can make the driver fall back or thrash. Also
  make sure enough RAM is free, since the model lives in shared system memory.
- **Browser: "could not read the board"**: the site changed how it renders. Run with
  `--policy expectimax -v` headed and see the notes at the top of `browser.py`.
- **First call slow**: model load (several seconds). `bench` and the LLM policies send a warm-up
  call first, and `keep_alive` keeps the model loaded afterwards.

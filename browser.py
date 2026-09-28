"""Playwright (Chromium) controller for https://play2048.co/.

What the site actually looks like (inspected 2026-09): a Svelte app whose board is
a single <canvas> rendered from a Web Worker (OffscreenCanvas). There are no tile
elements in the DOM, and no game state in localStorage/IndexedDB. Each move, the
page posts the full game state to the render worker:

    {"type": "call", "call": "update", "id": "...", "args": [{
        "state": "playing", "moveCount": 3, "score": 12,
        "board": [[{"value": 2, "position": {"x": 0, "y": 0}, ...} | null, ...] x4], ...}]}

and the worker replies to that call id once the animation has finished, streaming
``fps`` events while it animates. So we install an init script that wraps
``window.Worker`` and records (a) the latest state object that looks like a 4x4
board and (b) worker activity. That is the site's own authoritative state, not a
scrape of pixels. The detector is structural (any posted object with a 4x4
``board`` of null/{value}), so renamed calls or extra fields don't break it.

Settling after a keypress: wait for a new state (moveCount or board changed), then
for the worker's reply to that update call / the end of the fps stream.

Overlays (win / game over / consent / tutorial) are ordinary DOM and are found by
visible button text, not class names.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import engine
from config import BrowserConfig
from engine import Move
from policies import GameOver, Policy

log = logging.getLogger("browser")

KEYS: dict[Move, str] = {"up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight"}

# Injected before any page script runs.
HOOK_JS = r"""
(() => {
  if (window.__g2048) return;
  const S = window.__g2048 = { state: null, seq: 0, updateId: null, doneIds: {}, lastActivity: 0, workers: 0 };
  const isBoard = (b) => Array.isArray(b) && b.length === 4 && b.every(r => Array.isArray(r) && r.length === 4 &&
      r.every(c => c === null || typeof c === 'number' || (typeof c === 'object' && typeof c.value === 'number')));
  const findState = (d, depth) => {
    if (!d || typeof d !== 'object' || depth > 4) return null;
    if (isBoard(d.board)) return d;
    for (const k of Object.keys(d)) { const r = findState(d[k], depth + 1); if (r) return r; }
    return null;
  };
  const record = (d) => {
    let st = null;
    try { st = findState(d, 0); } catch (e) { return; }
    if (!st) return;
    const cells = [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]];
    st.board.forEach((row, y) => row.forEach((c, x) => {
      if (c === null) return;
      if (typeof c === 'number') { cells[y][x] = c; return; }
      const px = c.position && Number.isInteger(c.position.x) ? c.position.x : x;
      const py = c.position && Number.isInteger(c.position.y) ? c.position.y : y;
      if (px >= 0 && px < 4 && py >= 0 && py < 4) cells[py][px] = Math.max(cells[py][px], c.value);
    }));
    S.seq += 1;
    S.updateId = d && d.id !== undefined ? d.id : null;
    S.state = { seq: S.seq, t: performance.now(), grid: cells, status: String(st.state ?? ''),
                moveCount: st.moveCount ?? null, score: st.score ?? null };
  };
  const Orig = window.Worker;
  if (!Orig) return;
  function Wrapped(url, opts) {
    const w = new Orig(url, opts);
    S.workers += 1;
    const post = w.postMessage.bind(w);
    w.postMessage = function (d, t) { record(d); return post(d, t); };
    w.addEventListener('message', (e) => {
      S.lastActivity = performance.now();
      const d = e.data;
      if (d && d.id !== undefined && d.event === undefined) S.doneIds[d.id] = true;  // reply to a call
    });
    return w;
  }
  Wrapped.prototype = Orig.prototype;
  window.Worker = Wrapped;
})();
"""

# Consent: choose the minimal option. Ordered most-minimal first.
CONSENT_BUTTONS = [
    "Reject all", "Reject All", "Decline all", "Decline", "Reject", "Only necessary",
    "Necessary only", "Use necessary cookies only", "Do not consent", "Disagree",
    "Do Not Sell or Share My Personal Information", "Continue without accepting",
]
# Seen on the site (2026-09): win overlay "You Win" with [Keep Going] [Start Over]; game-over
# overlay "Game Over" with [Play Again] [Undo]. Never click Undo. Variants kept for robustness.
KEEP_GOING_BUTTONS = ["Keep Going", "Keep going", "Continue", "Keep playing"]
NEW_GAME_BUTTONS = ["Play Again", "Play again", "Start Over", "New Game", "New game", "Try again", "Try Again", "Restart"]


@dataclass
class SiteState:
    grid: list[list[int]]
    status: str  # site's own label, e.g. "playing"
    move_count: int | None
    score: int | None
    seq: int

    @property
    def board(self) -> int:
        return engine.from_grid(self.grid)


@dataclass
class BrowserGameResult:
    score: int
    max_tile: int
    moves: int
    seconds: float
    won_overlay_seen: bool
    ended_by: str  # "game_over" | "won" (keep_going off) | "max_moves" | "stuck"
    llm_calls: int
    fallbacks: int
    mean_llm_latency_ms: float

    def __str__(self) -> str:
        extra = (
            f", llm {self.mean_llm_latency_ms:.0f} ms avg, {self.fallbacks}/{self.llm_calls} fallbacks"
            if self.llm_calls else ""
        )
        return (
            f"browser game: score {self.score}, max tile {self.max_tile}, {self.moves} moves in "
            f"{self.seconds:.0f}s ({self.ended_by}){extra}"
        )


class BrowserError(RuntimeError):
    pass


class Play2048:
    def __init__(self, cfg: BrowserConfig) -> None:
        self.cfg = cfg
        self._pw: Any = None
        self._browser: Any = None
        self.page: Any = None

    # -- lifecycle ------------------------------------------------------------

    def __enter__(self) -> Play2048:
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(
            channel="msedge", headless=self.cfg.headless, args=self.cfg.chromium_args, slow_mo=self.cfg.slow_mo_ms
        )
        ctx = self._browser.new_context(viewport={"width": 900, "height": 900}, reduced_motion="reduce")
        ctx.add_init_script(HOOK_JS)
        if self.cfg.block_third_party:
            ctx.route("**/*", self._route)
        self.page = ctx.new_page()
        return self

    def __exit__(self, *exc: object) -> None:
        try:
            if self._browser:
                self._browser.close()
        finally:
            if self._pw:
                self._pw.stop()

    def _route(self, route: Any) -> None:
        host = urlparse(route.request.url).hostname or ""
        site = urlparse(self.cfg.url).hostname or ""
        if host == site or host.endswith("." + site):
            route.continue_()
        else:  # ads/trackers: cuts RAM and CPU a lot and avoids most consent machinery
            route.abort()

    # -- page helpers ---------------------------------------------------------

    def open(self) -> SiteState:
        log.info("opening %s", self.cfg.url)
        self.page.goto(self.cfg.url, wait_until="domcontentloaded", timeout=60_000)
        self.handle_popups()
        state = self.wait_for_state(timeout_ms=15_000)
        if state is None:
            # The page only posts a state on render; a no-op keypress-free nudge is a resize.
            self.page.set_viewport_size({"width": 901, "height": 900})
            state = self.wait_for_state(timeout_ms=10_000)
        if state is None:
            n = self.page.evaluate("window.__g2048 ? window.__g2048.workers : -1")
            raise BrowserError(
                "could not read the board: no state message seen "
                f"(render workers created: {n}). The site's rendering may have changed; see browser.py docstring."
            )
        return state

    def read_state(self) -> SiteState | None:
        s = self.page.evaluate("window.__g2048 && window.__g2048.state")
        if not s:
            return None
        return SiteState(grid=s["grid"], status=s["status"], move_count=s["moveCount"], score=s["score"], seq=s["seq"])

    def wait_for_state(self, timeout_ms: int, after_seq: int = 0) -> SiteState | None:
        try:
            self.page.wait_for_function(
                "(seq) => window.__g2048 && window.__g2048.state && window.__g2048.state.seq > seq",
                arg=after_seq, timeout=timeout_ms, polling=20,
            )
        except Exception:
            return None
        return self.read_state()

    def wait_for_settle(self, timeout_ms: int) -> None:
        """Animation done: the worker answered the latest update call, or went quiet for 80 ms."""
        try:
            self.page.wait_for_function(
                """() => { const S = window.__g2048;
                           if (S.updateId !== null && S.doneIds[S.updateId]) return true;
                           return performance.now() - Math.max(S.lastActivity, S.state ? S.state.t : 0) > 80; }""",
                timeout=timeout_ms, polling=15,
            )
        except Exception:
            log.debug("settle wait timed out after %d ms", timeout_ms)

    def _click_button(self, labels: list[str], timeout_ms: int = 300) -> str | None:
        """Click the first visible button/link whose text matches one of labels (any frame)."""
        for frame in self.page.frames:
            for label in labels:
                loc = frame.get_by_role("button", name=label, exact=True)
                try:
                    if loc.count() and loc.first.is_visible():
                        loc.first.click(timeout=timeout_ms)
                        return label
                except Exception:
                    continue
        return None

    def handle_popups(self) -> None:
        clicked = self._click_button(CONSENT_BUTTONS)
        if clicked:
            log.info("consent popup: clicked %r", clicked)
        # The welcome/tutorial prompt and similar toasts: Escape closes them without taking focus.
        self.page.keyboard.press("Escape")

    def press(self, move: Move) -> None:
        self.page.keyboard.press(KEYS[move])

    def keep_going(self) -> bool:
        label = self._click_button(KEEP_GOING_BUTTONS, timeout_ms=1000)
        if label:
            log.info("win overlay: clicked %r", label)
            self.page.keyboard.press("Escape")
        return label is not None

    def new_game(self) -> SiteState | None:
        seq = self.read_state().seq if self.read_state() else 0
        if not self._click_button(NEW_GAME_BUTTONS, timeout_ms=1000):
            self.page.keyboard.press("n")  # site hint: "N or R  New Game"
        self._click_button(["Yes", "Confirm", "Start new game", "New Game"], timeout_ms=500)
        return self.wait_for_state(timeout_ms=5000, after_seq=seq)

    def win_overlay_visible(self) -> bool:
        for label in KEEP_GOING_BUTTONS:
            loc = self.page.get_by_role("button", name=label, exact=True)
            try:
                if loc.count() and loc.first.is_visible():
                    return True
            except Exception:
                pass
        return False


def is_prediction_plus_spawn(expected: int, actual: int) -> bool:
    """True if ``actual`` equals ``expected`` except for one new 2 or 4 in an empty cell."""
    changed = [i for i in range(16) if (expected >> (4 * i)) & 0xF != (actual >> (4 * i)) & 0xF]
    if len(changed) != 1:
        return False
    i = changed[0]
    return (expected >> (4 * i)) & 0xF == 0 and (actual >> (4 * i)) & 0xF in (1, 2)


def play_one(site: Play2048, policy: Policy, cfg: BrowserConfig, state: SiteState) -> BrowserGameResult:
    policy.stats = type(policy.stats)()
    start = time.perf_counter()
    moves = 0
    won_seen = False
    desyncs = 0
    ended_by = "game_over"
    while True:
        board = state.board
        status = state.status.lower()  # site labels seen: fresh, playing, gameWon, gameOver
        if engine.is_game_over(board) or "over" in status or "lost" in status:
            log.info("game over (status=%r)", state.status)
            break
        if cfg.max_moves and moves >= cfg.max_moves:
            ended_by = "max_moves"
            break
        if not won_seen and ("won" in status or (engine.max_tile(board) >= 2048 and site.win_overlay_visible())):
            won_seen = True
            log.info("reached 2048: 'You Win' overlay")
            if not cfg.keep_going:
                ended_by = "won"
                break
            site.wait_for_settle(cfg.settle_timeout_ms)
            if site.keep_going():  # the site posts a fresh state (status back to "playing")
                state = site.wait_for_state(cfg.settle_timeout_ms, after_seq=state.seq) or state
            continue

        try:
            decision = policy.choose(board)
        except GameOver:
            break
        expected, _ = engine.apply_move(board, decision.move)
        site.press(decision.move)
        new_state = site.wait_for_state(cfg.settle_timeout_ms, after_seq=state.seq)
        if new_state is None:
            # Keypress not taken (overlay, lost focus, ...): clear popups and retry once.
            log.warning("no board update after %s; clearing overlays and retrying", decision.move)
            site.keep_going() or site.handle_popups()
            site.press(decision.move)
            new_state = site.wait_for_state(cfg.settle_timeout_ms, after_seq=state.seq)
            if new_state is None:
                ended_by = "stuck"
                break
        site.wait_for_settle(cfg.settle_timeout_ms)
        new_state = site.read_state() or new_state  # latest after animation
        moves += 1

        # Sanity check: the site board must be our predicted board plus one spawned 2/4.
        if not is_prediction_plus_spawn(expected, new_state.board):
            desyncs += 1
            log.warning("board differs from engine prediction after %s (#%d):\n%s\nexpected (pre-spawn):\n%s",
                        decision.move, desyncs, engine.render(new_state.board), engine.render(expected))
        if decision.source in ("llm", "fallback") and decision.llm_latency_s is not None:
            log.info("move %d: %s (%s, llm %.0f ms)%s", moves, decision.move, decision.source,
                     decision.llm_latency_s * 1000, f" - {decision.reason}" if decision.reason else "")
        else:
            log.debug("move %d: %s (%s)", moves, decision.move, decision.source)
        state = new_state

    st = policy.stats
    return BrowserGameResult(
        score=int(state.score or 0),
        max_tile=engine.max_tile(state.board),
        moves=moves,
        seconds=time.perf_counter() - start,
        won_overlay_seen=won_seen,
        ended_by=ended_by,
        llm_calls=st.llm_calls,
        fallbacks=st.fallbacks,
        mean_llm_latency_ms=st.mean_llm_latency_s * 1000,
    )


def play(policy: Policy, cfg: BrowserConfig, games: int = 1) -> list[BrowserGameResult]:
    results: list[BrowserGameResult] = []
    with Play2048(cfg) as site:
        state = site.open()
        log.info("board read OK (status=%r, moves=%s):\n%s", state.status, state.move_count, engine.render(state.board))
        for i in range(games):
            if i > 0 or engine.is_game_over(state.board):
                new = site.new_game()
                if new is None:
                    raise BrowserError("could not start a new game")
                state = new
            result = play_one(site, policy, cfg, state)
            log.info("%s", result)
            results.append(result)
            if cfg.pause_at_end_s and not cfg.headless:
                site.page.wait_for_timeout(int(cfg.pause_at_end_s * 1000))
            state = site.read_state() or state
    return results

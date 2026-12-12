"""Gymnasium environment wrapping the real Chrome T-Rex game (chrome://dino).

Each env owns a Chrome instance driven by Playwright. We take over the game loop:
`requestAnimationFrame` and `performance.now` are replaced inside the page, so the
game advances only when we step it, by a fixed 1/60 s per frame. Training thus runs
faster than real time, is independent of machine load, and is reproducible (Math.random
is also seeded). The game logic itself (physics, obstacles, collisions) is Chrome's own.

Two observation modes:
  obs_mode="state"   19 numbers read from the game's internals (positions, speed...).
  obs_mode="pixels"  only the image: the game canvas as grayscale, 4x downscaled to
                     37x138, last 4 frames stacked. Pixels are read from the canvas
                     inside the page (much faster than a PNG screenshot); night mode is a
                     CSS filter on top of the canvas, so this is equivalent to a screenshot
                     with colors normalized. Reward / game-over still come from the game.
"""

from __future__ import annotations

import base64
import time
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

FRAME_MS = 1000 / 60
N_OBSTACLES = 2
OBS_DIM = 5 + 7 * N_OBSTACLES
JUMP_COST = 0.03  # discourages pointless hopping
PIX_DOWN = 4      # downscale factor
PIX_H, PIX_W = 37, 138   # (148 rows x 552 cols canvas area) / PIX_DOWN
N_STACK = 4

# Injected once after the page loads. Exposes window.__dino with init/reset/step.
HARNESS_JS = r"""
(touch) => {
  const r = Runner.getInstance();
  // Window resizes are handled on a real-time setInterval (mobile emulation fires one
  // at load), which would redraw/update the game mid-episode at a random moment. Apply
  // any pending one now; a non-undefined timer id makes the game ignore later resizes.
  if (r.resizeTimerId) r.adjustDimensions();
  clearInterval(r.resizeTimerId);
  r.resizeTimerId = null;
  // Stop the real animation loop and take over time.
  cancelAnimationFrame(r.raqId);
  r.raqId = 0;
  r.updatePending = false;
  let now = performance.now();
  performance.now = () => now;
  Date.now = () => now;
  window.requestAnimationFrame = () => 1;
  window.cancelAnimationFrame = () => {};

  // Seedable PRNG (mulberry32) for obstacle generation.
  let s = 1;
  Math.random = () => {
    s |= 0; s = (s + 0x6D2B79F5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const UP = 38, DOWN = 40;
  let held = {up: false, down: false};
  // Keyboard: arrow keys. Touch: the finger on the screen is the jump "key" (the mobile
  // game has no duck); touchstart/touchend go through the same handler a real tap uses.
  const key = touch
    ? (type) => r.handleEvent(new TouchEvent(type === 'keydown' ? 'touchstart' : 'touchend',
                                             {cancelable: true}))
    : (type, code) => r.handleEvent(new KeyboardEvent(type, {keyCode: code}));
  const press = (k, code, on) => {
    if (held[k] === on) return;
    held[k] = on;
    key(on ? 'keydown' : 'keyup', code);
  };
  const frame = () => { now += %FRAME_MS%; r.update(); };

  // Canvas -> "ink" (darkness x opacity), score digits blanked, box-downscaled.
  const acc = new Float64Array(%PIX_W% * %PIX_H%);
  const pixels = () => {
    const D = %PIX_DOWN%, oh = %PIX_H%, ow = %PIX_W%, W = ow * D;
    const d = r.canvasCtx.getImageData(0, 0, W, oh * D).data;
    for (let y = 0; y < oh * D; y++) {
      // the score / high score sit in the top-right band; the dino's jump stays left
      const xEnd = y < 28 ? 300 : W, row = ((y / D) | 0) * ow;
      for (let x = 0; x < xEnd; x++) {
        const i = (y * W + x) * 4;
        acc[row + ((x / D) | 0)] += (255 - d[i]) * d[i + 3];
      }
    }
    // darkest sprite color is 83 -> ink 172*255 per pixel; block mean -> 0..255
    const k = 255 / (172 * 255 * D * D);
    let bin = '';
    for (let j = 0; j < acc.length; j++) {
      bin += String.fromCharCode(Math.min(255, acc[j] * k) | 0);
      acc[j] = 0;
    }
    return btoa(bin);
  };

  const state = () => {
    const t = r.tRex;
    const obs = [];
    for (const o of r.horizon.obstacles) {
      if (o.xPos + o.width < t.xPos) continue;  // already passed
      obs.push(o);
      if (obs.length === %N_OBS%) break;
    }
    return {
      crashed: r.crashed,
      score: r.distanceMeter.getActualDistance(Math.ceil(r.distanceRan)),
      speed: r.currentSpeed,
      t: [t.yPos, t.groundYPos, t.jumping ? 1 : 0, t.ducking ? 1 : 0,
          t.jumpVelocity, t.speedDrop ? 1 : 0, t.xPos, t.config.width],
      obs: obs.map(o => [o.xPos, o.yPos, o.width, o.typeConfig.height,
                         o.typeConfig.type === 'PTERODACTYL' ? 1 : 0, o.speedOffset || 0]),
    };
  };

  window.__dino = {
    reset(seed, wantPixels) {
      press('up', UP, false); press('down', DOWN, false);
      now = 1e6;  // same clock values every episode -> bit-identical float math
      if (!r.activated) {
        // First game: activate like a keypress would, but skip the CSS intro
        // animation (it runs on wall-clock time and would restart the clock later).
        r.loadSounds(); r.setPlayStatus(true); r.activated = true;
        r.containerEl.style.width = r.dimensions.width + 'px';
        r.playingIntro = false; r.tRex.playingIntro = false;
        r.time = now;
      }
      // restart() only works from the game-over state, so every reset goes through
      // gameOver() -> restart(); this makes all episodes start identically.
      if (!r.crashed) r.gameOver();
      // restart() keeps clouds and obstacle history, which consume Math.random,
      // and draws a first frame, so clear them and seed before it.
      r.horizon.clouds = [];
      r.horizon.obstacleHistory = [];
      if (seed !== null) s = seed;
      r.raqId = 0;
      r.restart();
      r.tRex.reachedMinHeight = false;  // restart() leaves it set from the last game
      const st = state();
      if (wantPixels) st.pix = pixels();
      return st;
    },
    step(action, frames, wantPixels) {
      // Release before press: Chrome ignores a jump keydown while ducking.
      if (action !== 1) press('up', UP, false);
      if (action !== 2) press('down', DOWN, false);
      if (action === 1) {
        // Still holding up after landing: re-press (lift and tap again) so
        // "jump" always means jump.
        if (held.up && !r.tRex.jumping) press('up', UP, false);
        press('up', UP, true);
      }
      if (action === 2) press('down', DOWN, true);
      const jumped = action === 1 && r.tRex.jumping && r.tRex.jumpVelocity < 0 &&
                     r.tRex.yPos === r.tRex.groundYPos;  // take-off happened this step
      for (let i = 0; i < frames && !r.crashed; i++) frame();
      const st = state();
      st.jumped = jumped;
      if (wantPixels) st.pix = pixels();
      return st;
    },
  };
}
"""
for _k, _v in {"%FRAME_MS%": repr(FRAME_MS), "%N_OBS%": N_OBSTACLES, "%PIX_DOWN%": PIX_DOWN,
               "%PIX_H%": PIX_H, "%PIX_W%": PIX_W}.items():
    HARNESS_JS = HARNESS_JS.replace(_k, str(_v))


MOBILE_UA = ("Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 "
             "(KHTML, like Gecko) Chrome/159.0.0.0 Mobile Safari/537.36")


class DinoEnv(gym.Env):
    """control="keyboard": 0 = run (release keys), 1 = jump (hold up), 2 = duck (hold down).
    control="touch":    0 = finger off the screen, 1 = finger on the screen (jump).

    Holding jump across steps gives a full-height jump; releasing early cuts it short.
    Ducking in the air (keyboard only) triggers a fast drop.

    Touch mode runs the game as Chrome on an Android device (mobile user agent, touch
    screen, IS_MOBILE=true in the game) in a 700x400 landscape viewport, so the canvas is
    the same 552x150 as in keyboard mode; only the controls differ.
    """

    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, frame_skip: int = 2, max_steps: int | None = 6000,
                 render_mode: str | None = None, obs_mode: str = "state",
                 control: str = "keyboard"):
        super().__init__()
        assert obs_mode in ("state", "pixels")
        assert control in ("keyboard", "touch")
        self.control = control
        self.obs_mode = obs_mode
        self._pix = obs_mode == "pixels"
        self._frames: deque[np.ndarray] = deque(maxlen=N_STACK)
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(2 if control == "touch" else 3)
        if self._pix:
            self.observation_space = spaces.Box(0, 255, shape=(N_STACK, PIX_H, PIX_W),
                                                dtype=np.uint8)
        else:
            self.observation_space = spaces.Box(-5.0, 5.0, shape=(OBS_DIM,), dtype=np.float32)
        self._pw = self._browser = self._page = None
        self._last_obs = None
        self._last_score = 0
        self._steps = 0
        self._last_wall = 0.0

    # -- browser ----------------------------------------------------------------
    def _launch(self):
        self._pw = sync_playwright().start()
        headless = self.render_mode != "human"
        self._browser = self._pw.chromium.launch(
            channel="chrome", headless=headless,
            args=["--mute-audio", "--disable-background-timer-throttling",
                  "--disable-renderer-backgrounding"])
        if self.control == "touch":
            ctx = self._browser.new_context(
                viewport={"width": 700, "height": 400}, device_scale_factor=1,
                is_mobile=True, has_touch=True, user_agent=MOBILE_UA)
        else:
            ctx = self._browser.new_context(viewport={"width": 700, "height": 400})
        self._page = ctx.new_page()
        try:  # chrome://dino is served as a network-error page, so goto "fails".
            self._page.goto("chrome://dino", timeout=15000)
        except Exception:
            pass
        self._page.wait_for_function("() => typeof Runner !== 'undefined' && Runner.getInstance()")
        self._page.evaluate(HARNESS_JS, self.control == "touch")

    # -- gym API ----------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        js_seed = int(self.np_random.integers(1, 2**31 - 1))
        for attempt in range(3):
            try:
                if self._page is None:
                    self._launch()
                st = self._page.evaluate("([s, p]) => window.__dino.reset(s, p)",
                                         [js_seed, self._pix])
                break
            except PlaywrightError as e:
                self._crashed_browser(e)
                if attempt == 2:
                    raise
        self._steps = 0
        self._last_wall = time.perf_counter()
        if self._pix:
            self._frames.clear()
            self._frames.extend([self._decode(st)] * N_STACK)
        self._last_obs, self._last_score = self._observe(st), st["score"]
        return self._last_obs, {"score": st["score"]}

    def step(self, action):
        try:
            st = self._page.evaluate(
                "([a, f, p]) => window.__dino.step(a, f, p)",
                [int(action), self.frame_skip, self._pix])
        except PlaywrightError as e:
            # A Chrome renderer can crash after hours of play. End the episode as
            # truncated (not a game loss); the next reset() launches a fresh Chrome.
            self._crashed_browser(e)
            return (self._last_obs, 0.0, False, True,
                    {"score": self._last_score, "chrome_crash": True})
        self._steps += 1
        crashed = st["crashed"]
        reward = -1.0 if crashed else 0.1 - JUMP_COST * st["jumped"]
        truncated = self.max_steps is not None and self._steps >= self.max_steps and not crashed
        if self.render_mode == "human":  # play back at real-time speed
            target = self._last_wall + self.frame_skip * FRAME_MS / 1000
            time.sleep(max(0.0, target - time.perf_counter()))
            self._last_wall = time.perf_counter()
        if self._pix:
            self._frames.append(self._decode(st))
        self._last_obs, self._last_score = self._observe(st), st["score"]
        return self._last_obs, reward, crashed, truncated, {"score": st["score"]}

    def _crashed_browser(self, err: Exception):
        print(f"[DinoEnv] Chrome error, relaunching: {str(err).splitlines()[0]}", flush=True)
        self.close()

    def close(self):
        for fn in (self._browser and self._browser.close, self._pw and self._pw.stop):
            if fn:
                try:
                    fn()
                except Exception:
                    pass  # browser may already be dead
        self._pw = self._browser = self._page = None

    # -- observations -----------------------------------------------------------
    def _observe(self, st) -> np.ndarray:
        return np.stack(self._frames) if self._pix else self._obs(st)

    @staticmethod
    def _decode(st) -> np.ndarray:
        return np.frombuffer(base64.b64decode(st["pix"]), dtype=np.uint8).reshape(PIX_H, PIX_W)

    @staticmethod
    def _obs(st) -> np.ndarray:
        y, ground_y, jumping, ducking, jump_v, _speed_drop, tx, tw = st["t"]
        speed = st["speed"]
        f = [
            (ground_y - y) / 100.0,      # height above ground
            jumping, ducking,
            jump_v / 10.0,
            speed / 13.0,                # 13 = max speed
        ]
        for i in range(N_OBSTACLES):
            if i < len(st["obs"]):
                ox, oy, ow, oh, is_bird, off = st["obs"][i]
                f += [
                    (ox - (tx + tw)) / 600.0,      # gap from dino's front edge
                    # frames until it reaches the dino (/30 ~ one jump's airtime):
                    # unlike raw distance, the right take-off value barely depends on speed
                    (ox - (tx + tw)) / max(speed + off, 1.0) / 30.0,
                    ow / 100.0,
                    oy / 150.0,
                    oh / 100.0,
                    is_bird,
                    (speed + off) / 13.0,          # obstacle's own approach speed
                ]
            else:
                f += [1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        return np.clip(np.asarray(f, dtype=np.float32), -5.0, 5.0)

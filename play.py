"""Watch (or benchmark) a trained agent playing the Chrome T-Rex game.

    uv run python play.py                                   # keyboard pixel model, real-time
    uv run python play.py --headless --episodes 20          # fast benchmark, prints scores
    uv run python play.py --model runs/touch_pixels/best_model.zip      # touch-screen model

Observation mode and controls (keyboard / touch) are read from the model itself.
"""

import argparse

import numpy as np
import torch
from stable_baselines3 import PPO

from dino_env import DinoEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/keyboard_pixels/final_model.zip")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--headless", action="store_true", help="no window, run as fast as possible")
    ap.add_argument("--max-steps", type=int, default=50000)
    ap.add_argument("--frame-skip", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()

    torch.set_num_threads(1)  # batch-of-one inference; more threads just starve Chrome
    model = PPO.load(args.model, device="cpu")
    obs_mode = "pixels" if len(model.observation_space.shape) == 3 else "state"
    control = "touch" if model.action_space.n == 2 else "keyboard"
    print(f"{args.model}: {control} / {obs_mode} model")
    env = DinoEnv(frame_skip=args.frame_skip, max_steps=args.max_steps,
                  render_mode=None if args.headless else "human",
                  obs_mode=obs_mode, control=control)
    scores = []
    try:
        for ep in range(args.episodes):
            obs, info = env.reset(seed=args.seed + ep)
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, term, trunc, info = env.step(action)
                done = term or trunc
            if info.get("chrome_crash"):
                if not args.headless:  # the user closed the window: stop watching
                    print(f"episode {ep}: Chrome window closed at score {info['score']}, stopping")
                    break
                print(f"episode {ep}: Chrome crashed at score {info['score']}, not counted")
                continue
            scores.append(info["score"])
            print(f"episode {ep}: score {info['score']}" + ("  (hit step cap)" if trunc else ""), flush=True)
    finally:
        env.close()
    if scores:
        print(f"mean {np.mean(scores):.0f}  median {np.median(scores):.0f}  max {max(scores)}")


if __name__ == "__main__":
    main()

"""Train a PPO agent on the real Chrome T-Rex game.

    uv run python train.py                       # keyboard, pixel mode: CNN on GPU, 10M steps
    uv run python train.py --control touch       # touch-screen game, jump only
    uv run python train.py --obs state           # reads game internals (not real play): 3M steps, CPU
    uv run python train.py --obs pixels --resume runs/keyboard_pixels/best_model.zip
    uv run python train.py --timesteps 2e6 --n-envs 8
    uv run tensorboard --logdir runs             # watch curves
"""

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from cnn import DinoCNN
from dino_env import DinoEnv


class ScoreLogger(BaseCallback):
    """Log the in-game score (the number shown top-right) of finished episodes."""

    def __init__(self):
        super().__init__()
        self.scores: list[int] = []

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.scores.append(info["score"])
        return True

    def _on_rollout_end(self) -> None:
        if self.scores:
            self.logger.record("rollout/score_mean", float(np.mean(self.scores)))
            self.logger.record("rollout/score_max", float(np.max(self.scores)))
            self.scores.clear()


def linear(start: float):
    return lambda progress_remaining: start * progress_remaining


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", choices=["state", "pixels"], default="pixels",
                    help="pixels: only the screen image; state: game internals (cheating)")
    ap.add_argument("--control", choices=["keyboard", "touch"], default="keyboard",
                    help="keyboard: run/jump/duck with arrow keys; touch: mobile game, tap to jump")
    ap.add_argument("--timesteps", type=float, default=None,
                    help="default: 3M for state, 10M for pixels")
    ap.add_argument("--n-envs", type=int, default=12)
    ap.add_argument("--frame-skip", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=6000,
                    help="truncate training episodes after this many agent steps")
    ap.add_argument("--run", default=None, help="default: <control>_<obs>, e.g. touch_pixels")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", help="continue from a saved model .zip up to --timesteps total")
    args = ap.parse_args()
    pixels = args.obs == "pixels"
    if args.timesteps is None:
        args.timesteps = 10e6 if pixels else 3e6
    if args.run is None:
        args.run = f"{args.control}_{args.obs}"

    out = Path("runs") / args.run
    out.mkdir(parents=True, exist_ok=True)

    def make(max_steps):
        return lambda: DinoEnv(frame_skip=args.frame_skip, max_steps=max_steps,
                               obs_mode=args.obs, control=args.control)

    env = VecMonitor(SubprocVecEnv([make(args.max_steps)] * args.n_envs))
    eval_env = VecMonitor(SubprocVecEnv([make(20000)] * 4))

    if args.resume:
        # The saved model carries its hyperparameters, step count and LR schedule.
        model = PPO.load(args.resume, env=env, device="cuda" if pixels else "cpu",
                         tensorboard_log=str(out / "tb"))
        n_steps = model.n_steps
        print(f"resuming {args.resume} at {model.num_timesteps} steps")
    elif pixels:
        # Atari-style PPO settings; the CNN is where a GPU actually helps.
        n_steps = 256
        model = PPO(
            "CnnPolicy", env,
            n_steps=n_steps, batch_size=512, n_epochs=4,
            learning_rate=linear(2.5e-4), clip_range=0.1,
            gamma=0.99, gae_lambda=0.95, ent_coef=0.01, vf_coef=0.5,
            policy_kwargs=dict(features_extractor_class=DinoCNN,
                               features_extractor_kwargs=dict(features_dim=256)),
            tensorboard_log=str(out / "tb"), device="cuda", seed=args.seed, verbose=1,
        )
    else:
        # A ~20k-parameter MLP: CPU is faster than GPU here.
        n_steps = 1024
        model = PPO(
            "MlpPolicy", env,
            n_steps=n_steps, batch_size=2048, n_epochs=10,
            learning_rate=linear(3e-4), clip_range=0.2,
            gamma=0.99, gae_lambda=0.95, ent_coef=0.01,
            policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
            tensorboard_log=str(out / "tb"), device="cpu", seed=args.seed, verbose=1,
        )

    # evaluate roughly every 120k steps
    eval_every = max(120_000 // (n_steps * args.n_envs), 1) * n_steps
    start = model.num_timesteps if args.resume else 0
    eval_cb = EvalCallback(eval_env, n_eval_episodes=8, deterministic=True, eval_freq=eval_every,
                           best_model_save_path=str(out),
                           log_path=str(out / (f"eval_from_{start}" if start else "eval")))
    if args.resume:
        # Don't let the first post-resume eval overwrite a better best_model.zip.
        prev = sorted(out.glob("eval*/evaluations.npz"))
        if prev:
            eval_cb.best_mean_reward = max(
                float(np.load(f)["results"].mean(axis=1).max()) for f in prev)
            print(f"best eval reward so far: {eval_cb.best_mean_reward:.2f}")
    callbacks = [
        ScoreLogger(),
        CheckpointCallback(save_freq=max(500_000 // args.n_envs, 1),
                           save_path=str(out / "checkpoints"), name_prefix="ppo"),
        eval_cb,
    ]
    try:
        model.learn(total_timesteps=int(args.timesteps) - start, callback=callbacks,
                    reset_num_timesteps=not args.resume)
    finally:
        model.save(out / "final_model")
        env.close()
        eval_env.close()
    print(f"saved {out / 'final_model.zip'} and best model {out / 'best_model.zip'}")


if __name__ == "__main__":
    main()

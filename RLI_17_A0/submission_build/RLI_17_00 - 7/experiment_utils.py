import csv
import json
import os
import random
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def ensure_headless_mode():
    if "SDL_VIDEODRIVER" not in os.environ:
        os.environ["SDL_VIDEODRIVER"] = "dummy"


def set_global_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def import_and_register_envs():
    import gym_race  # noqa: F401


def build_env(env_variant, render=False):
    import_and_register_envs()
    if env_variant == "original":
        env_id = "PyraceOriginal-v1"
    elif env_variant == "shaped":
        env_id = "PyraceShaped-v1"
    elif env_variant == "improved":
        env_id = "Pyrace-v4"
    else:
        raise ValueError(f"Unsupported env variant: {env_variant}")
    render_mode = "human" if render else None
    return gym.make(env_id, render_mode=render_mode)


def make_experiment_dir(results_root, agent_name, env_variant, seed, experiment_id=None):
    results_root = Path(results_root)
    if experiment_id is None:
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        experiment_id = f"{agent_name}_{env_variant}_seed{seed}_{timestamp}"
    experiment_dir = results_root / experiment_id
    (experiment_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    return experiment_dir


def write_json(path, payload):
    path = Path(path)
    path.write_text(json.dumps(payload, indent=2))


class MetricsWriter:
    FIELDNAMES = [
        "episode",
        "seed",
        "agent",
        "env_variant",
        "reward",
        "steps",
        "success",
        "crash",
        "max_checkpoint",
        "eval",
        "epsilon",
        "learning_rate",
        "mean_reward",
        "success_rate",
        "crash_rate",
        "mean_steps_success",
        "best_completion_steps",
        "first_success_episode",
        "loss",
    ]

    def __init__(self, path):
        self.path = Path(path)
        self.file = self.path.open("w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=self.FIELDNAMES)
        self.writer.writeheader()

    def write(self, row):
        payload = {key: row.get(key, "") for key in self.FIELDNAMES}
        self.writer.writerow(payload)
        self.file.flush()

    def close(self):
        self.file.close()


def transform_observation(observation, obs_mode):
    if obs_mode == "full":
        return observation
    if obs_mode == "radar":
        return np.asarray(observation, dtype=np.float32)[:5]
    raise ValueError(f"Unsupported obs_mode: {obs_mode}")


def evaluate_agent(agent, env_variant, episodes, seed, render=False, obs_mode="full"):
    env = build_env(env_variant, render=render)
    episode_rows = []
    first_success_episode = None
    first_episode_trajectory = []

    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        observation = transform_observation(observation, obs_mode)
        done = False
        total_reward = 0.0
        steps = 0
        max_checkpoint = 0
        crash = False
        success = False

        while not done:
            action = agent.act(observation, epsilon=0.0)
            next_observation, reward, terminated, truncated, info = env.step(action)
            next_observation = transform_observation(next_observation, obs_mode)
            done = terminated or truncated
            total_reward += float(reward)
            steps += 1
            max_checkpoint = max(max_checkpoint, int(info.get("check", 0)))
            crash = bool(info.get("crash", False))
            success = bool(info.get("lap_complete", False))
            if episode == 0:
                first_episode_trajectory.append(
                    {
                        "step": steps,
                        "x": float(info.get("center_x", 0.0)),
                        "y": float(info.get("center_y", 0.0)),
                        "checkpoint": int(info.get("check", 0)),
                    }
                )
            observation = next_observation
            if render:
                env.render()

        if success and first_success_episode is None:
            first_success_episode = episode

        episode_rows.append(
            {
                "episode": episode,
                "reward": total_reward,
                "steps": steps,
                "success": success,
                "crash": crash,
                "max_checkpoint": max_checkpoint,
            }
        )

    env.close()
    rewards = [row["reward"] for row in episode_rows]
    successes = [row["success"] for row in episode_rows]
    crashes = [row["crash"] for row in episode_rows]
    success_steps = [row["steps"] for row in episode_rows if row["success"]]

    summary = {
        "episodes": episodes,
        "mean_reward": float(np.mean(rewards) if rewards else 0.0),
        "success_rate": float(np.mean(successes) if successes else 0.0),
        "crash_rate": float(np.mean(crashes) if crashes else 0.0),
        "mean_steps_success": float(np.mean(success_steps) if success_steps else 0.0),
        "best_completion_steps": int(min(success_steps)) if success_steps else None,
        "first_success_episode": first_success_episode,
    }
    return summary, episode_rows, first_episode_trajectory


def summarize_training_rewards(rewards):
    if not rewards:
        return 0.0
    return float(np.trapz(np.asarray(rewards, dtype=np.float32)))

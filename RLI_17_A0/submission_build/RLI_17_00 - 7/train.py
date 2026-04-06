import argparse
import os
from pathlib import Path

import numpy as np

from agents import DQNAgent, QTableAgent
from agents.dqn import DQNConfig
from agents.q_table import QTableConfig
from experiment_utils import (
    MetricsWriter,
    build_env,
    ensure_headless_mode,
    evaluate_agent,
    make_experiment_dir,
    set_global_seeds,
    str2bool,
    summarize_training_rewards,
    transform_observation,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train RL agents on the Pyrace assignment.")
    parser.add_argument("--agent", choices=["qtable", "dqn"], required=True)
    parser.add_argument("--env", choices=["original", "shaped", "improved"], required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--render", type=str2bool, default=False)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--reward-clip", type=float, default=100.0)
    parser.add_argument("--obs-mode", choices=["full", "radar"], default="full")
    return parser.parse_args()


def build_agent(agent_name, env_variant, observation_space, action_space, obs_mode):
    observation_size = int(np.prod(observation_space.shape))
    if obs_mode == "radar":
        observation_size = 5
    if agent_name == "qtable":
        return QTableAgent(QTableConfig(env_variant=env_variant, action_size=action_space.n))
    if agent_name == "dqn":
        if env_variant == "improved":
            config = DQNConfig(
                observation_size=observation_size,
                action_size=action_space.n,
                hidden_sizes=(128, 128),
                learning_rate=5e-4,
                batch_size=64,
                replay_capacity=100_000,
                warmup_steps=1_500,
                target_sync_steps=1_500,
                gradient_clip=10.0,
                double_dqn=True,
                dueling=True,
            )
        else:
            config = DQNConfig(
                observation_size=observation_size,
                action_size=action_space.n,
            )
        return DQNAgent(
            config
        )
    raise ValueError(f"Unsupported agent: {agent_name}")


def checkpoint_path(experiment_dir, name, agent_name):
    extension = ".npz" if agent_name == "qtable" else ".pt"
    return experiment_dir / "checkpoints" / f"{name}{extension}"


def main():
    args = parse_args()
    if not args.render:
        ensure_headless_mode()

    os.environ.setdefault("MPLCONFIGDIR", str(Path(args.results_dir).resolve() / ".mplconfig"))
    set_global_seeds(args.seed)

    env = build_env(args.env, render=args.render)
    agent = build_agent(args.agent, args.env, env.observation_space, env.action_space, args.obs_mode)
    experiment_variant = f"{args.env}:{args.obs_mode}"
    experiment_dir = make_experiment_dir(args.results_dir, args.agent, experiment_variant, args.seed, args.experiment_id)
    metrics_writer = MetricsWriter(experiment_dir / "metrics.csv")

    best_eval = {"success_rate": -1.0, "mean_reward": -float("inf")}
    first_success_episode = None
    training_rewards = []

    for episode in range(args.episodes):
        observation, _ = env.reset(seed=args.seed + episode)
        observation = transform_observation(observation, args.obs_mode)
        done = False
        episode_reward = 0.0
        steps = 0
        max_checkpoint = 0
        crash = False
        success = False
        losses = []

        if args.agent == "qtable":
            epsilon = agent.epsilon_at(episode, args.episodes)
            learning_rate = agent.learning_rate_at(episode, args.episodes)
        else:
            progress = episode / float(max(args.episodes - 1, 1))
            epsilon_end = 0.05
            epsilon = 1.0 + progress * (epsilon_end - 1.0)
            learning_rate = agent.config.learning_rate

        while not done:
            action = agent.act(observation, epsilon=epsilon)
            next_observation, reward, terminated, truncated, info = env.step(action)
            next_observation = transform_observation(next_observation, args.obs_mode)
            done = terminated or truncated

            if args.agent == "qtable":
                agent.learn(observation, action, reward, next_observation, done, learning_rate)
            else:
                reward_clip = 150.0 if args.env == "improved" and args.reward_clip == 100.0 else args.reward_clip
                clipped_reward = float(np.clip(reward, -reward_clip, reward_clip))
                agent.remember(observation, action, clipped_reward, next_observation, done)
                loss = agent.learn()
                if loss is not None:
                    losses.append(loss)

            episode_reward += float(reward)
            steps += 1
            crash = bool(info.get("crash", False))
            success = bool(info.get("lap_complete", False))
            max_checkpoint = max(max_checkpoint, int(info.get("check", 0)))
            observation = next_observation
            if args.render:
                env.render()

        if success and first_success_episode is None:
            first_success_episode = episode

        training_rewards.append(episode_reward)
        metrics_writer.write(
            {
                "episode": episode,
                "seed": args.seed,
                "agent": args.agent,
                "env_variant": experiment_variant,
                "reward": episode_reward,
                "steps": steps,
                "success": int(success),
                "crash": int(crash),
                "max_checkpoint": max_checkpoint,
                "eval": 0,
                "epsilon": epsilon,
                "learning_rate": learning_rate,
                "first_success_episode": first_success_episode if first_success_episode is not None else "",
                "loss": float(np.mean(losses)) if losses else "",
            }
        )

        if (episode + 1) % args.eval_every == 0 or episode == args.episodes - 1:
            summary, _, _ = evaluate_agent(
                agent,
                args.env,
                args.eval_episodes,
                args.seed + 10_000 + episode,
                render=False,
                obs_mode=args.obs_mode,
            )
            metrics_writer.write(
                {
                    "episode": episode,
                    "seed": args.seed,
                    "agent": args.agent,
                    "env_variant": experiment_variant,
                    "eval": 1,
                    "mean_reward": summary["mean_reward"],
                    "success_rate": summary["success_rate"],
                    "crash_rate": summary["crash_rate"],
                    "mean_steps_success": summary["mean_steps_success"],
                    "best_completion_steps": summary["best_completion_steps"],
                    "first_success_episode": summary["first_success_episode"],
                }
            )
            if (
                summary["success_rate"] > best_eval["success_rate"]
                or (
                    summary["success_rate"] == best_eval["success_rate"]
                    and summary["mean_reward"] > best_eval["mean_reward"]
                )
            ):
                best_eval = summary
                agent.save(checkpoint_path(experiment_dir, "best", args.agent))

    agent.save(checkpoint_path(experiment_dir, "last", args.agent))
    env.close()
    metrics_writer.close()

    summary = {
        "agent": args.agent,
        "env_variant": experiment_variant,
        "seed": args.seed,
        "episodes": args.episodes,
        "eval_every": args.eval_every,
        "eval_episodes": args.eval_episodes,
        "first_success_episode": first_success_episode,
        "training_reward_auc": summarize_training_rewards(training_rewards),
        "final_training_reward": training_rewards[-1] if training_rewards else 0.0,
        "best_eval": best_eval,
        "experiment_dir": str(experiment_dir),
    }
    write_json(experiment_dir / "summary.json", summary)
    print(f"Training complete. Results saved to {experiment_dir}")


if __name__ == "__main__":
    main()

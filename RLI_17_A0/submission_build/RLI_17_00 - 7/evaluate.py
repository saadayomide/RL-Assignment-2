import argparse
import csv
from pathlib import Path

import pandas as pd

from agents import DQNAgent, QTableAgent
from experiment_utils import ensure_headless_mode, evaluate_agent, str2bool, write_json


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained Pyrace agents.")
    parser.add_argument("--agent", choices=["qtable", "dqn"], required=True)
    parser.add_argument("--env", choices=["original", "shaped", "improved"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--render", type=str2bool, default=False)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--obs-mode", choices=["full", "radar"], default="full")
    return parser.parse_args()


def load_agent(agent_name, checkpoint_path):
    if agent_name == "qtable":
        return QTableAgent.load(checkpoint_path)
    return DQNAgent.load(checkpoint_path)


def main():
    args = parse_args()
    if not args.render:
        ensure_headless_mode()

    checkpoint_path = Path(args.checkpoint)
    agent = load_agent(args.agent, checkpoint_path)
    summary, episodes, trajectory = evaluate_agent(
        agent,
        args.env,
        args.episodes,
        args.seed,
        render=args.render,
        obs_mode=args.obs_mode,
    )

    output_dir = Path(args.output_dir) if args.output_dir else checkpoint_path.parent.parent / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "evaluation_summary.json", summary)

    with (output_dir / "evaluation_episodes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["episode", "reward", "steps", "success", "crash", "max_checkpoint"])
        writer.writeheader()
        writer.writerows(episodes)

    if trajectory:
        pd.DataFrame(trajectory).to_csv(output_dir / "trajectory_first_episode.csv", index=False)

    print(f"Evaluation complete. Summary written to {output_dir / 'evaluation_summary.json'}")


if __name__ == "__main__":
    main()

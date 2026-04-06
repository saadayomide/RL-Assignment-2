import argparse
import subprocess
import sys


EXPERIMENTS = [
    {"agent": "qtable", "env": "original", "obs_mode": "full"},
    {"agent": "qtable", "env": "shaped", "obs_mode": "full"},
    {"agent": "dqn", "env": "shaped", "obs_mode": "full"},
    {"agent": "dqn", "env": "shaped", "obs_mode": "radar"},
    {"agent": "dqn", "env": "original", "obs_mode": "full"},
    {"agent": "dqn", "env": "improved", "obs_mode": "full"},
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run the full Pyrace experiment matrix.")
    parser.add_argument("--results-dir", default="results_final")
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    return parser.parse_args()


def main():
    args = parse_args()
    for experiment in EXPERIMENTS:
        for seed in args.seeds:
            cmd = [
                sys.executable,
                "train.py",
                "--agent",
                experiment["agent"],
                "--env",
                experiment["env"],
                "--obs-mode",
                experiment["obs_mode"],
                "--episodes",
                str(args.episodes),
                "--seed",
                str(seed),
                "--render",
                "false",
                "--eval-every",
                str(args.eval_every),
                "--eval-episodes",
                str(args.eval_episodes),
                "--results-dir",
                args.results_dir,
            ]
            print("Running:", " ".join(cmd))
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

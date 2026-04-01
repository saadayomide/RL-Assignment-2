import argparse
import os
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate Pyrace experiment results.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "aggregate"
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str((output_dir / ".mplconfig").resolve()))
    os.environ.setdefault("XDG_CACHE_HOME", str((output_dir / ".cache").resolve()))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary_rows = []
    metrics_frames = []
    for summary_path in results_dir.glob("*/summary.json"):
        summary = pd.read_json(summary_path, typ="series")
        summary_rows.append(
            {
                "agent": summary["agent"],
                "env_variant": summary["env_variant"],
                "seed": summary["seed"],
                "episodes": summary["episodes"],
                "first_success_episode": summary["first_success_episode"],
                "training_reward_auc": summary["training_reward_auc"],
                "final_training_reward": summary["final_training_reward"],
                "best_eval_success_rate": summary["best_eval"]["success_rate"],
                "best_eval_mean_reward": summary["best_eval"]["mean_reward"],
                "best_eval_crash_rate": summary["best_eval"]["crash_rate"],
                "best_eval_mean_steps_success": summary["best_eval"]["mean_steps_success"],
                "best_eval_best_completion_steps": summary["best_eval"]["best_completion_steps"],
            }
        )
        metrics_path = summary_path.parent / "metrics.csv"
        if metrics_path.exists():
            frame = pd.read_csv(metrics_path)
            frame["run_id"] = summary_path.parent.name
            metrics_frames.append(frame)

    if not summary_rows:
        raise SystemExit("No summary.json files found under the results directory.")

    summary_df = pd.DataFrame(summary_rows)
    aggregate_df = (
        summary_df.groupby(["agent", "env_variant"])
        .agg(
            seeds=("seed", "count"),
            mean_success_rate=("best_eval_success_rate", "mean"),
            std_success_rate=("best_eval_success_rate", "std"),
            mean_reward=("best_eval_mean_reward", "mean"),
            std_reward=("best_eval_mean_reward", "std"),
            mean_auc=("training_reward_auc", "mean"),
            mean_first_success=("first_success_episode", "mean"),
        )
        .reset_index()
    )
    summary_df.to_csv(output_dir / "per_run_summary.csv", index=False)
    aggregate_df.to_csv(output_dir / "aggregate_summary.csv", index=False)

    if metrics_frames:
        metrics_df = pd.concat(metrics_frames, ignore_index=True)
        train_df = metrics_df[metrics_df["eval"] == 0].copy()
        eval_df = metrics_df[metrics_df["eval"] == 1].copy()

        if not train_df.empty:
            plt.figure(figsize=(12, 6))
            for (agent, env_variant), group in train_df.groupby(["agent", "env_variant"]):
                averaged = group.groupby("episode")["reward"].mean().rolling(window=10, min_periods=1).mean()
                plt.plot(averaged.index, averaged.values, label=f"{agent}-{env_variant}")
            plt.title("Training Reward")
            plt.xlabel("Episode")
            plt.ylabel("Reward")
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_dir / "training_reward.png")
            plt.close()

        if not eval_df.empty and "success_rate" in eval_df.columns:
            plt.figure(figsize=(12, 6))
            for (agent, env_variant), group in eval_df.groupby(["agent", "env_variant"]):
                averaged = group.groupby("episode")["success_rate"].mean()
                plt.plot(averaged.index, averaged.values, label=f"{agent}-{env_variant}")
            plt.title("Evaluation Success Rate")
            plt.xlabel("Episode")
            plt.ylabel("Success Rate")
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_dir / "evaluation_success_rate.png")
            plt.close()

    print(f"Aggregate outputs written to {output_dir}")


if __name__ == "__main__":
    main()

import argparse
import shutil
from pathlib import Path


FILES_TO_INCLUDE = [
    "Pyrace_RL_QTable.py",
    "Pyrace_RL_DQN.py",
    "Pyrace_Assignment_17_00.ipynb",
    "FINAL_REPORT.md",
    "README.md",
    "SUBMISSION_READY.md",
    "requirements.txt",
    "train.py",
    "evaluate.py",
    "aggregate_results.py",
    "generate_report.py",
    "run_experiments.py",
    "plot_trajectory.py",
    "experiment_utils.py",
    "gym_race",
    "agents",
    "results_submission/aggregate",
    "results_submission/dqn_shaped:radar_seed1_20260406_124045/checkpoints/best.pt",
    "results_submission/dqn_shaped_radar_seed1_eval20/evaluation_summary.json",
    "results_submission/dqn_shaped_radar_seed1_eval20/trajectory_first_episode.png",
]

IGNORE_NAMES = {
    "__pycache__",
    ".DS_Store",
    ".cache",
    ".mplconfig",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare assignment submission zip")
    parser.add_argument("--group-number", required=True, help="Mini-group number from teams file")
    parser.add_argument("--output-dir", default="submission_build")
    return parser.parse_args()


def copy_item(src_root: Path, dst_root: Path, rel_path: str):
    src = src_root / rel_path
    dst = dst_root / rel_path
    if not src.exists():
        print(f"[WARN] Missing path skipped: {rel_path}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*IGNORE_NAMES, "*.pyc"))
    else:
        shutil.copy2(src, dst)


def main():
    args = parse_args()
    base = Path(__file__).resolve().parent
    out_dir = (base / args.output_dir).resolve()
    package_name = f"RLI_17_00 - {args.group_number}"
    staging_dir = out_dir / package_name

    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    for rel in FILES_TO_INCLUDE:
        copy_item(base, staging_dir, rel)

    zip_base = out_dir / package_name
    zip_file = shutil.make_archive(str(zip_base), "zip", root_dir=out_dir, base_dir=package_name)
    print(f"Submission folder: {staging_dir}")
    print(f"Submission zip: {zip_file}")


if __name__ == "__main__":
    main()

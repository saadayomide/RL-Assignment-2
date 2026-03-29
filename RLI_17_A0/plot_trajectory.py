import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Plot a trajectory on top of the Pyrace track.")
    parser.add_argument("--trajectory", required=True)
    parser.add_argument("--track", default="race_track_ie.png")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    trajectory = pd.read_csv(args.trajectory)
    track = plt.imread(args.track)

    plt.figure(figsize=(14, 8))
    plt.imshow(track)
    plt.plot(trajectory["x"], trajectory["y"], color="deepskyblue", linewidth=2)
    plt.scatter(trajectory["x"].iloc[0], trajectory["y"].iloc[0], color="yellow", s=80, label="Start")
    plt.scatter(trajectory["x"].iloc[-1], trajectory["y"].iloc[-1], color="red", s=80, label="End")
    plt.legend()
    plt.title("First Evaluation Episode Trajectory")
    plt.xlim(0, track.shape[1])
    plt.ylim(track.shape[0], 0)
    plt.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output)
    plt.close()
    print(f"Trajectory plot written to {args.output}")


if __name__ == "__main__":
    main()

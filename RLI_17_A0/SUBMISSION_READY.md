# Submission Readiness (Assignment 17.00)

This project is aligned with the assignment brief extracted from:
`RLI_17_0A - ASSIGNMENT - Pit lane repairs.pdf`.

## Requirement Mapping

1. Part 01: Convert QTable to vanilla DQN (60%)
- Implemented in `Pyrace_RL_DQN.py`.
- Uses NN + replay buffer.
- Target network is optional (`--use-target-network`), disabled by default.

2. Part 02: Discuss and test model improvements (40%)
- State/reward/action engineering done in:
  - `gym_race/envs/pyrace_2d.py`
  - `gym_race/envs/race_env.py`
- Enhanced environment registered as:
  - `Pyrace-v3` (assignment suggestion compatible alias)

3. Explanation and analysis artifacts
- Report: `FINAL_REPORT.md`
- Notebook summary: `Pyrace_Assignment_17_00.ipynb`
- Aggregate experiment outputs:
  - `results_final/aggregate/aggregate_summary.csv`
  - `results_final/aggregate/per_run_summary.csv`
  - `results_final/aggregate/training_reward.png`
  - `results_final/aggregate/evaluation_success_rate.png`
- Best policy verification:
  - `results_final/dqn_original_seed4_eval20/evaluation_summary.json`
  - `results_final/dqn_original_seed4_eval20/trajectory_first_episode.png`

## Packaging Rule from Brief

- Submit one zip per mini-group named exactly:
  - `RLI_17_00 - mini-group number.zip`

Use:
`python prepare_submission.py --group-number <N>`

The script creates:
- `submission_build/RLI_17_00 - mini-group number/` (staging folder)
- `submission_build/RLI_17_00 - mini-group number.zip`

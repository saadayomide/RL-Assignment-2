# Submission Readiness (Assignment 17.00)

This project is aligned with the assignment brief from:
`RLI_17_0A - ASSIGNMENT - Pit lane repairs.pdf`

## Requirement Mapping

### Part 01: Convert QTable to vanilla DQN
- Implemented in `Pyrace_RL_DQN.py`
- Uses a neural network plus replay buffer
- Optional target network support is exposed without changing the vanilla baseline requirement

### Part 02: Discuss and test improvements
Implemented and evaluated in:
- `gym_race/envs/pyrace_2d.py`
- `gym_race/envs/race_env.py`
- `train.py`
- `run_experiments.py`

Improvements covered:
- shaped reward design
- compact vs engineered state design
- continuous radar support
- improved action space with `BRAKE`

## Final Submission Result
The final recommended model for submission is:
- `DQN-Shaped-Radar`

Supporting artifacts:
- Aggregate table: `results_submission/aggregate/aggregate_summary.csv`
- Per-run table: `results_submission/aggregate/per_run_summary.csv`
- Reward plot: `results_submission/aggregate/training_reward.png`
- Success-rate plot: `results_submission/aggregate/evaluation_success_rate.png`
- Stable 20-episode evaluation:
  - `results_submission/dqn_shaped_radar_seed1_eval20/evaluation_summary.json`
  - `results_submission/dqn_shaped_radar_seed1_eval20/trajectory_first_episode.png`

Verified result:
- `20/20` successful laps
- mean reward `14722.408`
- mean completion time `568` steps

## Environment IDs
- `Pyrace-v1` / `PyraceOriginal-v1`: original environment
- `PyraceShaped-v1` / `Pyrace-v3`: shaped environment
- `PyraceImproved-v1` / `Pyrace-v4`: improved environment

## Packaging Rule From Brief
Submit one zip per mini-group named exactly:
- `RLI_17_00 - mini-group number.zip`

Use:
- `python3 prepare_submission.py --group-number <N>`

The script creates:
- `submission_build/RLI_17_00 - <N>/`
- `submission_build/RLI_17_00 - <N>.zip`

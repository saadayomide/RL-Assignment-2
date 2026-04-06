# Pyrace RL Assignment Upgrade

This repository turns the starter `Pyrace-v1` material into a reproducible RL experiment suite for `Assignment 17.00 - Pit lane repairs`.

## What Is Included
- `Pyrace_RL_QTable.py`: original starter-style tabular baseline.
- `Pyrace_RL_DQN.py`: assignment-facing vanilla DQN conversion for Part 01.
- `train.py`: unified training entry point.
- `evaluate.py`: deterministic checkpoint evaluation.
- `aggregate_results.py`: aggregate tables and plots.
- `run_experiments.py`: run the full comparison matrix.
- `gym_race/`: original, shaped, and improved environment variants.
- `agents/`: reusable Q-table and DQN implementations.

## Final Result
The strongest final model is `DQN-Shaped-Radar`.

Unified 5-seed result set:
- `results_submission/aggregate/aggregate_summary.csv`
- `results_submission/aggregate/training_reward.png`
- `results_submission/aggregate/evaluation_success_rate.png`

Best verified checkpoint:
- `results_submission/dqn_shaped:radar_seed1_20260406_124045/checkpoints/best.pt`
- `results_submission/dqn_shaped_radar_seed1_eval20/evaluation_summary.json`
- `results_submission/dqn_shaped_radar_seed1_eval20/trajectory_first_episode.png`

The best checkpoint was re-evaluated over `20` episodes and achieved `20/20` successful laps.

## Assignment Alignment
The brief asks for:
- Part 01: convert the Q-table agent to vanilla DQN.
- Part 02: discuss and/or implement improvements to state, actions, or reward.

This repository addresses both:
- Vanilla DQN: `Pyrace_RL_DQN.py`
- Improvement study: shaped rewards, compact vs engineered observations, and an improved action-space variant with `BRAKE`
- Final discussion: `FINAL_REPORT.md`

## Main Commands
- `python3 train.py --agent qtable --env original --episodes 300 --seed 0 --render false`
- `python3 train.py --agent dqn --env shaped --obs-mode radar --episodes 300 --seed 1 --render false`
- `python3 evaluate.py --agent dqn --env shaped --obs-mode radar --checkpoint results_submission/dqn_shaped:radar_seed1_20260406_124045/checkpoints/best.pt --episodes 20 --seed 4242 --render false --output-dir results_submission/dqn_shaped_radar_seed1_eval20`
- `python3 run_experiments.py --results-dir results_submission --episodes 300 --eval-every 50 --eval-episodes 10 --seeds 0 1 2 3 4`
- `python3 aggregate_results.py --results-dir results_submission`
- `python3 prepare_submission.py --group-number <N>`

## Environment Variants
- `original`: original sparse reward and original 3-action control.
- `shaped`: dense progress reward and richer state support.
- `improved`: continuous radar features plus an extra `BRAKE` action.

The final experiments showed that the best-performing setup was the shaped environment with the radar-only DQN observation.

## Submission Notes
- Final report: `FINAL_REPORT.md`
- Submission checklist: `SUBMISSION_READY.md`
- Notebook summary: `Pyrace_Assignment_17_00.ipynb`

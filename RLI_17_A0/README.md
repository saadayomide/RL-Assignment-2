# Pyrace RL Assignment Upgrade

This workspace turns the starter `Pyrace-v1` code into a small RL experiment suite with:

- `QTable-Original`: baseline tabular Q-learning on the original sparse-reward environment.
- `QTable-Shaped`: tabular Q-learning on a shaped reward variant.
- `DQN-Shaped`: DQN on the shaped reward variant.

## Entry Points

- `python train.py --agent qtable --env original --episodes 200 --seed 0 --render false`
- `python train.py --agent qtable --env shaped --episodes 200 --seed 0 --render false`
- `python train.py --agent dqn --env shaped --episodes 200 --seed 0 --render false`
- `python evaluate.py --agent dqn --env shaped --checkpoint results/<run>/checkpoints/best.pt --episodes 10 --seed 42 --render false`
- `python aggregate_results.py --results-dir results`

## Outputs

Each training run writes:

- `results/<experiment_id>/metrics.csv`
- `results/<experiment_id>/summary.json`
- `results/<experiment_id>/checkpoints/best.*`
- `results/<experiment_id>/checkpoints/last.*`

The aggregation script writes:

- `results/aggregate/per_run_summary.csv`
- `results/aggregate/aggregate_summary.csv`
- `results/aggregate/training_reward.png`
- `results/aggregate/evaluation_success_rate.png`

## Notes

- The original starter script `Pyrace_RL_QTable.py` is left in place as reference.
- The shaped environment keeps the same dynamics and action space but adds denser rewards and extra observation features.
- DQN uses clipped rewards for replay stability while still logging raw episode rewards.

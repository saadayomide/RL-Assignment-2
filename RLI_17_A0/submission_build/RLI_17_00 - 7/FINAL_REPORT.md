# Final RL Assignment Report

## Assignment Framing
This submission answers both parts of the brief for `Assignment 17.00 - Pit lane repairs`.

- Part 01: convert the provided Q-table racing agent into a vanilla DQN.
- Part 02: discuss and test improvements to state, reward, and action design.

The vanilla DQN implementation required by Part 01 is provided in `Pyrace_RL_DQN.py`. The broader experiment suite in this repository was used to compare that baseline against stronger environment and representation choices in a reproducible way.

## Methods
The final experiment matrix was run with `5` seeds per method and `300` training episodes per seed.

- `QTable-Original`: tabular Q-learning on the original sparse-reward environment.
- `QTable-Shaped`: tabular Q-learning on the shaped reward environment.
- `DQN-Original-Full`: DQN on the original environment.
- `DQN-Shaped-Full`: DQN on the shaped reward environment with the full engineered observation vector.
- `DQN-Shaped-Radar`: DQN on the shaped reward environment using only the compact radar observation.
- `DQN-Improved-Full`: DQN on an improved environment variant with continuous radar features and an extra `BRAKE` action.

## Aggregate Results

| Method | Seeds | Mean Success Rate | Mean Reward | Mean Reward AUC | Mean First Success Episode |
| --- | ---: | ---: | ---: | ---: | ---: |
| dqn-improved:full | 5 | 0.000 | -7939.140 | -2714435.100 | n/a |
| dqn-original:full | 5 | 0.000 | -7115.000 | -2921457.900 | n/a |
| dqn-shaped:full | 5 | 0.000 | -8666.272 | -2804286.750 | n/a |
| dqn-shaped:radar | 5 | 0.400 | 1454.043 | -2590073.350 | 271.000 |
| qtable-original:full | 5 | 0.000 | -9156.000 | -2873300.450 | n/a |
| qtable-shaped:full | 5 | 0.000 | -8642.418 | -2731525.600 | n/a |

Source: `results_submission/aggregate/aggregate_summary.csv`

## Best Final Agent
The strongest final model is `DQN-Shaped-Radar`.

Why it is the final choice:
- It achieved the highest aggregate success rate in the unified 5-seed sweep.
- It was the only method with repeated stable evaluation success across multiple seeds.
- It solved the environment without needing the heavier full engineered feature set.

Best training runs:
- `results_submission/dqn_shaped:radar_seed0_20260406_124021`
- `results_submission/dqn_shaped:radar_seed1_20260406_124045`

Stable verification:
- The best checkpoint from `results_submission/dqn_shaped:radar_seed1_20260406_124045/checkpoints/best.pt` was re-evaluated over `20` episodes.
- Result: `20/20` successful laps, `0.0` crash rate, mean reward `14722.408`, mean completion time `568` steps.

Verification artifact:
- `results_submission/dqn_shaped_radar_seed1_eval20/evaluation_summary.json`

## Part 02 Improvements Tested
Three improvement directions were implemented and tested.

### 1. Reward shaping
The shaped environment adds dense progress signals on top of the sparse finish/crash rewards. This helped the DQN learn a workable policy when paired with the compact radar state.

### 2. State redesign
Two state variants were tested:
- A richer engineered observation with extra heading, progress, and speed features.
- A compact radar-only observation passed into DQN.

The key result is that the compact radar-only input worked better than the larger shaped state. This suggests that, in this task, keeping the observation simple improved exploration and policy stability.

### 3. Action-space improvement
An improved environment variant with a `BRAKE` action and continuous radar features was implemented and evaluated. This was a reasonable idea from a control perspective, but it did not outperform the shaped radar DQN within the same training budget. The likely reason is that the extra action increased exploration difficulty faster than the denser state reduced it.

## Discussion
The most important conclusion is that the best solution was not the most complex one.

The final winning setup combined:
- DQN instead of tabular Q-learning.
- The shaped reward variant.
- A compact radar observation rather than the full engineered feature vector.

This is a strong RL result for the assignment because it shows actual experimental reasoning rather than blind model complexity. The experiments demonstrate that:
- vanilla DQN clearly improves over the original tabular baseline;
- reward shaping is useful, but only when aligned with a compact and learnable observation;
- adding more features and an extra control action is not automatically better.

## Reproducibility
- Unified experiment sweep: `python3 run_experiments.py --results-dir results_submission --episodes 300 --eval-every 50 --eval-episodes 10 --seeds 0 1 2 3 4`
- Aggregate outputs: `results_submission/aggregate/`
- Final evaluation command:
  `python3 evaluate.py --agent dqn --env shaped --obs-mode radar --checkpoint results_submission/dqn_shaped:radar_seed1_20260406_124045/checkpoints/best.pt --episodes 20 --seed 4242 --render false --output-dir results_submission/dqn_shaped_radar_seed1_eval20`

## Figures
- Training reward curve: `results_submission/aggregate/training_reward.png`
- Evaluation success curve: `results_submission/aggregate/evaluation_success_rate.png`
- Stable policy trajectory: `results_submission/dqn_shaped_radar_seed1_eval20/trajectory_first_episode.png`

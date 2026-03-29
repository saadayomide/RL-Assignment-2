# RL Assignment Report Template

## 1. Problem Statement
- Summarize the racing task, state space, action space, and termination conditions.
- State why the starter sparse reward is difficult for learning.

## 2. Environment Design
- Describe the original environment.
- Describe the shaped reward and richer observation.
- Explain why shaping is aligned with the task rather than reward hacking.

## 3. Agents
- `QTable-Original`
- `QTable-Shaped`
- `DQN-Shaped`

Document hyperparameters, state representation, and training schedule.

## 4. Experimental Setup
- Number of training episodes.
- Number of evaluation episodes.
- Number of random seeds.
- Hardware and software environment.

## 5. Results
- Insert the final comparison table from `results/aggregate/aggregate_summary.csv`.
- Include `training_reward.png`.
- Include `evaluation_success_rate.png`.

## 6. Ablations
- Sparse vs shaped reward under Q-learning.
- Reduced shaped observation vs full shaped observation under DQN if run.
- Optional DQN on original sparse reward.

## 7. Failure Analysis
- Describe common crash modes.
- Identify any failure to generalize or unstable training behavior.

## 8. Conclusion
- State which method performed best and why.
- State what remains limited in the current approach.

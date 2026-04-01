"""
Assignment-compatible DQN script derived from `Pyrace_RL_QTable.py`.

Part 01 asks for a "vanilla" DQN with:
- Neural network value approximation
- Basic experience replay
- No target network required (optional)

This script keeps that exact structure. By default `--use-target-network` is
disabled so the behavior is "vanilla" by assignment wording, but it can be
enabled for optional stabilization.
"""

import argparse
from collections import deque
import random

import numpy as np
import torch
from torch import nn

import gymnasium as gym
import gym_race  # noqa: F401


class ReplayBuffer:
    def __init__(self, capacity=50_000):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size),
        )

    def forward(self, x):
        return self.net(x)


def linear_schedule(start, end, step, total_steps):
    progress = min(max(step / float(max(total_steps - 1, 1)), 0.0), 1.0)
    return start + progress * (end - start)


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env_id = "PyraceOriginal-v1" if args.env == "original" else "Pyrace-v3"
    env = gym.make(env_id, render_mode="human" if args.render else None)

    state_size = int(np.prod(env.observation_space.shape))
    action_size = env.action_space.n
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    policy_net = DQN(state_size, action_size).to(device)
    target_net = DQN(state_size, action_size).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=args.learning_rate)
    loss_fn = nn.SmoothL1Loss()
    replay = ReplayBuffer(args.replay_capacity)

    global_step = 0
    all_rewards = []

    for episode in range(args.episodes):
        state, _ = env.reset(seed=args.seed + episode)
        done = False
        total_reward = 0.0

        while not done:
            epsilon = linear_schedule(args.epsilon_start, args.epsilon_end, global_step, args.epsilon_decay_steps)
            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    s = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                    action = int(torch.argmax(policy_net(s), dim=1).item())

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            replay.add(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state
            global_step += 1

            if len(replay) >= max(args.batch_size, args.warmup_steps):
                states, actions, rewards, next_states, dones = replay.sample(args.batch_size)
                states_t = torch.as_tensor(states, dtype=torch.float32, device=device)
                actions_t = torch.as_tensor(actions, dtype=torch.int64, device=device).unsqueeze(1)
                rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
                next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=device)
                dones_t = torch.as_tensor(dones, dtype=torch.float32, device=device).unsqueeze(1)

                q_values = policy_net(states_t).gather(1, actions_t)

                with torch.no_grad():
                    if args.use_target_network:
                        next_q = target_net(next_states_t).max(dim=1, keepdim=True).values
                    else:
                        next_q = policy_net(next_states_t).max(dim=1, keepdim=True).values
                    targets = rewards_t + (1.0 - dones_t) * args.gamma * next_q

                loss = loss_fn(q_values, targets)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy_net.parameters(), 10.0)
                optimizer.step()

                if args.use_target_network and global_step % args.target_sync_steps == 0:
                    target_net.load_state_dict(policy_net.state_dict())

            if args.render:
                env.render()

        all_rewards.append(total_reward)
        if (episode + 1) % args.log_every == 0:
            window = all_rewards[-args.log_every :]
            print(
                f"Episode {episode + 1}/{args.episodes} | "
                f"mean_reward({args.log_every})={np.mean(window):.2f} | "
                f"epsilon={epsilon:.3f}"
            )

    torch.save(policy_net.state_dict(), args.model_out)
    np.save(args.rewards_out, np.asarray(all_rewards, dtype=np.float32))
    print(f"Saved model to {args.model_out}")
    print(f"Saved rewards to {args.rewards_out}")
    env.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Vanilla DQN for Pyrace assignment")
    parser.add_argument("--env", choices=["original", "shaped"], default="original")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--replay-capacity", type=int, default=100_000)
    parser.add_argument("--warmup-steps", type=int, default=2_000)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-steps", type=int, default=200_000)
    parser.add_argument("--use-target-network", action="store_true")
    parser.add_argument("--target-sync-steps", type=int, default=2_000)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--model-out", default="dqn_policy.pt")
    parser.add_argument("--rewards-out", default="dqn_rewards.npy")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())

from collections import deque
from dataclasses import dataclass
import random

import numpy as np
import torch
from torch import nn


@dataclass
class DQNConfig:
    observation_size: int
    action_size: int
    hidden_sizes: tuple[int, int] = (128, 128)
    learning_rate: float = 5e-4
    discount: float = 0.99
    batch_size: int = 64
    replay_capacity: int = 100_000
    warmup_steps: int = 2_000
    target_sync_steps: int = 2_000
    gradient_clip: float = 10.0
    double_dqn: bool = True
    dueling: bool = False


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def add(self, observation, action, reward, next_observation, done):
        self.buffer.append((observation, action, reward, next_observation, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        observations, actions, rewards, next_observations, dones = zip(*batch)
        return (
            np.asarray(observations, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_observations, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class QNetwork(nn.Module):
    def __init__(self, observation_size, action_size, hidden_sizes, dueling=False):
        super().__init__()
        self.dueling = dueling

        layers = []
        input_size = observation_size
        for hidden in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden))
            layers.append(nn.ReLU())
            input_size = hidden
        self.backbone = nn.Sequential(*layers)

        if dueling:
            self.value_head = nn.Linear(input_size, 1)
            self.adv_head = nn.Linear(input_size, action_size)
        else:
            self.q_head = nn.Linear(input_size, action_size)

    def forward(self, x):
        features = self.backbone(x)
        if not self.dueling:
            return self.q_head(features)

        value = self.value_head(features)
        advantage = self.adv_head(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class DQNAgent:
    checkpoint_extension = ".pt"

    def __init__(self, config: DQNConfig, device=None):
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = QNetwork(
            config.observation_size,
            config.action_size,
            config.hidden_sizes,
            dueling=config.dueling,
        ).to(self.device)
        self.target_net = QNetwork(
            config.observation_size,
            config.action_size,
            config.hidden_sizes,
            dueling=config.dueling,
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=config.learning_rate)
        self.loss_fn = nn.SmoothL1Loss()
        self.replay_buffer = ReplayBuffer(config.replay_capacity)
        self.training_steps = 0
        self.gradient_steps = 0

    def act(self, observation, epsilon=0.0):
        if np.random.random() < epsilon:
            return int(np.random.randint(self.config.action_size))
        with torch.no_grad():
            observation_t = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.policy_net(observation_t)
        return int(torch.argmax(q_values, dim=1).item())

    def remember(self, observation, action, reward, next_observation, done):
        self.replay_buffer.add(observation, action, reward, next_observation, done)
        self.training_steps += 1

    def _target_q_values(self, next_observations_t):
        if self.config.double_dqn:
            next_actions = self.policy_net(next_observations_t).argmax(dim=1, keepdim=True)
            return self.target_net(next_observations_t).gather(1, next_actions)
        return self.target_net(next_observations_t).max(dim=1, keepdim=True).values

    def learn(self):
        if len(self.replay_buffer) < max(self.config.batch_size, self.config.warmup_steps):
            return None

        observations, actions, rewards, next_observations, dones = self.replay_buffer.sample(self.config.batch_size)
        observations_t = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_observations_t = torch.as_tensor(next_observations, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_values = self.policy_net(observations_t).gather(1, actions_t)
        with torch.no_grad():
            next_q = self._target_q_values(next_observations_t)
            targets = rewards_t + (1.0 - dones_t) * self.config.discount * next_q

        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.config.gradient_clip)
        self.optimizer.step()

        self.gradient_steps += 1
        if self.gradient_steps % self.config.target_sync_steps == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return float(loss.item())

    def save(self, path):
        torch.save(
            {
                "model_state_dict": self.policy_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": {
                    "observation_size": self.config.observation_size,
                    "action_size": self.config.action_size,
                    "hidden_sizes": self.config.hidden_sizes,
                    "learning_rate": self.config.learning_rate,
                    "discount": self.config.discount,
                    "batch_size": self.config.batch_size,
                    "replay_capacity": self.config.replay_capacity,
                    "warmup_steps": self.config.warmup_steps,
                    "target_sync_steps": self.config.target_sync_steps,
                    "gradient_clip": self.config.gradient_clip,
                    "double_dqn": self.config.double_dqn,
                    "dueling": self.config.dueling,
                },
                "training_steps": self.training_steps,
                "gradient_steps": self.gradient_steps,
            },
            path,
        )

    @classmethod
    def load(cls, path, device=None):
        payload = torch.load(path, map_location=device or "cpu", weights_only=False)
        config = DQNConfig(**payload["config"])
        agent = cls(config, device=device)
        agent.policy_net.load_state_dict(payload["model_state_dict"])
        agent.target_net.load_state_dict(payload["target_state_dict"])
        agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
        agent.training_steps = int(payload.get("training_steps", 0))
        agent.gradient_steps = int(payload.get("gradient_steps", 0))
        return agent

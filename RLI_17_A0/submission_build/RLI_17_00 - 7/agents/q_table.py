from dataclasses import dataclass

import numpy as np


@dataclass
class QTableConfig:
    env_variant: str
    action_size: int
    discount: float = 0.99
    learning_rate_start: float = 0.5
    learning_rate_end: float = 0.05
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05


class QTableAgent:
    checkpoint_extension = ".npz"

    def __init__(self, config: QTableConfig):
        self.config = config
        self.feature_indices, self.bucket_sizes, self.lows, self.highs = self._build_discretizer(config.env_variant)
        self.q_table = np.zeros(tuple(self.bucket_sizes) + (config.action_size,), dtype=np.float32)

    @staticmethod
    def _build_discretizer(env_variant):
        if env_variant == "original":
            return [0, 1, 2, 3, 4], [11, 11, 11, 11, 11], [0, 0, 0, 0, 0], [10, 10, 10, 10, 10]
        if env_variant == "shaped":
            return [0, 1, 2, 3, 4, 5, 7], [11, 11, 11, 11, 11, 5, 9], [0, 0, 0, 0, 0, 0, -1], [1, 1, 1, 1, 1, 1, 1]
        if env_variant == "improved":
            return [0, 1, 2, 3, 4, 5, 7, 9], [8, 8, 8, 8, 8, 6, 11, 6], [0, 0, 0, 0, 0, 0, -1, 0], [1, 1, 1, 1, 1, 1, 1, 1]
        raise ValueError(f"Unsupported env variant: {env_variant}")

    def epsilon_at(self, episode, total_episodes):
        if total_episodes <= 1:
            return self.config.epsilon_end
        progress = min(max(episode / float(total_episodes - 1), 0.0), 1.0)
        return self.config.epsilon_start + progress * (self.config.epsilon_end - self.config.epsilon_start)

    def learning_rate_at(self, episode, total_episodes):
        if total_episodes <= 1:
            return self.config.learning_rate_end
        progress = min(max(episode / float(total_episodes - 1), 0.0), 1.0)
        return self.config.learning_rate_start + progress * (
            self.config.learning_rate_end - self.config.learning_rate_start
        )

    def discretize(self, observation):
        selected = np.asarray(observation, dtype=np.float32)[self.feature_indices]
        bucketed = []
        for value, bucket_count, low, high in zip(selected, self.bucket_sizes, self.lows, self.highs):
            if value <= low:
                bucketed.append(0)
                continue
            if value >= high:
                bucketed.append(bucket_count - 1)
                continue
            span = high - low
            ratio = (value - low) / span if span else 0.0
            bucketed.append(min(bucket_count - 1, int(np.floor(ratio * bucket_count))))
        return tuple(bucketed)

    def act(self, observation, epsilon=0.0):
        state = self.discretize(observation)
        if np.random.random() < epsilon:
            return int(np.random.randint(self.config.action_size))
        return int(np.argmax(self.q_table[state]))

    def learn(self, observation, action, reward, next_observation, done, learning_rate):
        state = self.discretize(observation)
        next_state = self.discretize(next_observation)
        best_q = 0.0 if done else float(np.max(self.q_table[next_state]))
        td_target = reward + self.config.discount * best_q
        td_error = td_target - self.q_table[state + (action,)]
        self.q_table[state + (action,)] += learning_rate * td_error
        return float(td_error)

    def save(self, path):
        np.savez_compressed(
            path,
            q_table=self.q_table,
            env_variant=self.config.env_variant,
            action_size=self.config.action_size,
            discount=self.config.discount,
            learning_rate_start=self.config.learning_rate_start,
            learning_rate_end=self.config.learning_rate_end,
            epsilon_start=self.config.epsilon_start,
            epsilon_end=self.config.epsilon_end,
        )

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=True)
        config = QTableConfig(
            env_variant=str(data["env_variant"]),
            action_size=int(data["action_size"]),
            discount=float(data["discount"]),
            learning_rate_start=float(data["learning_rate_start"]),
            learning_rate_end=float(data["learning_rate_end"]),
            epsilon_start=float(data["epsilon_start"]),
            epsilon_end=float(data["epsilon_end"]),
        )
        agent = cls(config)
        agent.q_table = data["q_table"].astype(np.float32)
        return agent

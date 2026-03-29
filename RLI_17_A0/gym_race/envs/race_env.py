import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from gym_race.envs.pyrace_2d import PyRace2D, check_point


class RaceEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, render_mode="human", variant="original"):
        self.variant = variant
        self.render_mode = render_mode
        self.is_view = render_mode == "human"
        self.msgs = []
        self.memory = []
        self.reward_clip = None

        if variant == "original":
            self.observation_space = spaces.Box(
                low=np.zeros(5, dtype=np.float32),
                high=np.full(5, 10, dtype=np.float32),
                dtype=np.float32,
            )
        elif variant == "shaped":
            self.observation_space = spaces.Box(
                low=np.array([0, 0, 0, 0, 0, 0, 0, -1, 0], dtype=np.float32),
                high=np.array([1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32),
                dtype=np.float32,
            )
        else:
            raise ValueError(f"Unsupported variant: {variant}")

        self.action_space = spaces.Discrete(3)
        self.pyrace = PyRace2D(is_render=self.is_view)
        self.prev_checkpoint_distance = None
        self.max_checkpoint_seen = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.pyrace = PyRace2D(is_render=self.is_view)
        self.msgs = []
        self.memory = []
        self.max_checkpoint_seen = 0
        self.prev_checkpoint_distance = self.pyrace.distance_to_next_checkpoint()
        obs = self._get_observation()
        info = self._build_info(raw_reward=0.0, reward=0.0)
        return obs, info

    def step(self, action):
        self.pyrace.action(action)
        raw_reward = float(self.pyrace.evaluate())
        terminated = self.pyrace.is_done()
        reward = raw_reward if self.variant == "original" else self._shaped_reward(raw_reward)
        self.max_checkpoint_seen = max(self.max_checkpoint_seen, int(self.pyrace.car.current_check))
        obs = self._get_observation()
        info = self._build_info(raw_reward=raw_reward, reward=reward)
        return obs, float(reward), terminated, False, info

    def render(self):
        if self.is_view:
            self.pyrace.view_(self.msgs)

    def set_view(self, flag):
        self.is_view = flag

    def set_msgs(self, msgs):
        self.msgs = msgs

    def save_memory(self, file):
        np.save(file, np.array(self.memory, dtype=object))

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def _get_observation(self):
        radars = np.asarray(self.pyrace.observe(), dtype=np.float32)
        if self.variant == "original":
            return radars

        distance = self.pyrace.distance_to_next_checkpoint()
        max_dist = math.hypot(1500, 800)
        shaped_obs = np.array(
            [
                *(radars / 10.0),
                self.pyrace.car.get_speed_ratio(),
                min(distance / max_dist, 1.0),
                self.pyrace.heading_error(),
                self.pyrace.progress_ratio(),
            ],
            dtype=np.float32,
        )
        return shaped_obs

    def _shaped_reward(self, raw_reward):
        checkpoint_distance = self.pyrace.distance_to_next_checkpoint()
        previous_distance = self.prev_checkpoint_distance
        delta = 0.0 if previous_distance is None else previous_distance - checkpoint_distance
        self.prev_checkpoint_distance = checkpoint_distance

        reward = -1.0
        if delta >= 0:
            reward += 2.0 * delta
        else:
            reward += 1.0 * delta

        if self.pyrace.car.speed < 2:
            reward -= 2.0

        if self.pyrace.car.check_flag:
            reward += 250.0
            self.pyrace.car.check_flag = False
            self.prev_checkpoint_distance = self.pyrace.distance_to_next_checkpoint()

        if self.pyrace.car.goal:
            reward = 10000.0
        elif not self.pyrace.car.is_alive:
            reward = -10000.0 + self.pyrace.car.distance

        return reward

    def _build_info(self, raw_reward, reward):
        snapshot = self.pyrace.snapshot()
        snapshot.update(
            {
                "raw_reward": float(raw_reward),
                "reward": float(reward),
                "max_checkpoint_seen": int(self.max_checkpoint_seen),
                "checkpoint_count": len(check_point),
            }
        )
        return snapshot

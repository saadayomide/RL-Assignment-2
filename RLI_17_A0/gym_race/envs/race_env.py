import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from gym_race.envs.pyrace_2d import MAX_RADAR_DISTANCE, PyRace2D, check_point


class RaceEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, render_mode="human", variant="original"):
        self.variant = variant
        self.render_mode = render_mode
        self.is_view = render_mode == "human"
        self.msgs = []
        self.memory = []
        self.reward_clip = None
        self.max_checkpoint_seen = 0
        self.prev_checkpoint_distance = None
        self.prev_progress_score = 0.0

        self.action_mode = "improved" if variant == "improved" else "basic"
        self.action_space = spaces.Discrete(4 if variant == "improved" else 3)
        self.observation_space = self._make_observation_space(variant)
        self.pyrace = PyRace2D(is_render=self.is_view, action_mode=self.action_mode)

    def _make_observation_space(self, variant):
        if variant == "original":
            return spaces.Box(
                low=np.zeros(5, dtype=np.float32),
                high=np.full(5, 10, dtype=np.float32),
                dtype=np.float32,
            )
        if variant == "shaped":
            return spaces.Box(
                low=np.array([0, 0, 0, 0, 0, 0, 0, -1, 0], dtype=np.float32),
                high=np.array([1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32),
                dtype=np.float32,
            )
        if variant == "improved":
            return spaces.Box(
                low=np.array([0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0], dtype=np.float32),
                high=np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32),
                dtype=np.float32,
            )
        raise ValueError(f"Unsupported variant: {variant}")

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.pyrace = PyRace2D(is_render=self.is_view, action_mode=self.action_mode)
        self.msgs = []
        self.memory = []
        self.max_checkpoint_seen = 0
        self.prev_checkpoint_distance = self.pyrace.distance_to_next_checkpoint()
        self.prev_progress_score = self._progress_score()
        obs = self._get_observation()
        info = self._build_info(raw_reward=0.0, reward=0.0)
        return obs, info

    def step(self, action):
        self.pyrace.action(action)
        raw_reward = float(self.pyrace.evaluate())
        terminated = self.pyrace.is_done()
        if self.variant == "original":
            reward = raw_reward
        elif self.variant == "shaped":
            reward = self._shaped_reward()
        else:
            reward = self._improved_reward(raw_reward)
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
        discrete_radars = np.asarray(self.pyrace.observe(), dtype=np.float32)
        if self.variant == "original":
            return discrete_radars

        distance = self.pyrace.distance_to_next_checkpoint()
        max_dist = math.hypot(1500, 800)

        if self.variant == "shaped":
            return np.array(
                [
                    *(discrete_radars / 10.0),
                    self.pyrace.car.get_speed_ratio(),
                    min(distance / max_dist, 1.0),
                    self.pyrace.heading_error(),
                    self.pyrace.progress_ratio(),
                ],
                dtype=np.float32,
            )

        continuous_radars = np.asarray(self.pyrace.normalized_radars(), dtype=np.float32)
        left_balance = min(max((continuous_radars[4] - continuous_radars[0] + 1.0) / 2.0, 0.0), 1.0)
        return np.array(
            [
                *continuous_radars,
                self.pyrace.car.get_speed_ratio(),
                min(distance / max_dist, 1.0),
                self.pyrace.heading_error(),
                self.pyrace.progress_ratio(),
                1.0 - self.pyrace.track_risk(),
                left_balance,
            ],
            dtype=np.float32,
        )

    def _progress_score(self):
        checkpoint_idx = self.pyrace.car.current_check
        checkpoint_distance = self.pyrace.distance_to_next_checkpoint()
        return checkpoint_idx * 2000.0 - checkpoint_distance

    def _shaped_reward(self):
        checkpoint_distance = self.pyrace.distance_to_next_checkpoint()
        previous_distance = self.prev_checkpoint_distance
        delta = 0.0 if previous_distance is None else previous_distance - checkpoint_distance
        self.prev_checkpoint_distance = checkpoint_distance

        reward = -1.0
        reward += 2.0 * delta if delta >= 0 else 1.0 * delta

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

    def _improved_reward(self, raw_reward):
        if self.pyrace.car.goal or not self.pyrace.car.is_alive:
            self.prev_checkpoint_distance = self.pyrace.distance_to_next_checkpoint()
            self.prev_progress_score = self._progress_score()
            return raw_reward

        checkpoint_distance = self.pyrace.distance_to_next_checkpoint()
        previous_distance = self.prev_checkpoint_distance
        delta = 0.0 if previous_distance is None else previous_distance - checkpoint_distance
        self.prev_checkpoint_distance = checkpoint_distance

        progress_score = self._progress_score()
        progress_delta = progress_score - self.prev_progress_score
        self.prev_progress_score = progress_score

        heading = abs(self.pyrace.heading_error())
        speed_ratio = self.pyrace.car.get_speed_ratio()
        front_clearance = self.pyrace.normalized_radars()[2]

        reward = -0.1
        reward += 0.03 * progress_delta
        reward += 0.75 * delta if delta >= 0 else 0.5 * delta
        reward += 0.5 * (1.0 - heading)
        reward += 0.35 * front_clearance

        if heading < 0.12 and front_clearance > 0.35:
            reward += 0.75 * speed_ratio
        else:
            reward -= 0.75 * speed_ratio * heading

        if self.pyrace.car.last_action == 3:
            reward += 0.6 if heading > 0.25 or front_clearance < 0.2 else -0.1
        elif front_clearance < 0.18 and speed_ratio > 0.35:
            reward -= 0.8

        if self.pyrace.car.speed < 1.5 and front_clearance > 0.55 and heading < 0.2:
            reward -= 0.5

        if self.pyrace.car.check_flag:
            reward += 150.0
            self.pyrace.car.check_flag = False
            self.prev_checkpoint_distance = self.pyrace.distance_to_next_checkpoint()

        return reward

    def _build_info(self, raw_reward, reward):
        snapshot = self.pyrace.snapshot()
        snapshot.update(
            {
                "raw_reward": float(raw_reward),
                "reward": float(reward),
                "max_checkpoint_seen": int(self.max_checkpoint_seen),
                "checkpoint_count": len(check_point),
                "action_count": int(self.action_space.n),
                "action_mode": self.action_mode,
                "progress_score": float(self._progress_score()),
            }
        )
        return snapshot

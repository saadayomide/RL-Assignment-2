import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from agents import DQNAgent, QTableAgent
from agents.dqn import DQNConfig
from agents.q_table import QTableConfig
from experiment_utils import build_env, evaluate_agent, set_global_seeds


class SmokeTests(unittest.TestCase):
    def setUp(self):
        set_global_seeds(123)

    def test_original_env_step(self):
        env = build_env("original", render=False)
        observation, info = env.reset(seed=123)
        self.assertEqual(observation.shape[0], 5)
        self.assertIn("lap_complete", info)
        next_observation, reward, terminated, truncated, info = env.step(0)
        self.assertEqual(next_observation.shape[0], 5)
        self.assertIsInstance(reward, float)
        self.assertIn("speed", info)
        env.close()

    def test_shaped_env_step(self):
        env = build_env("shaped", render=False)
        observation, info = env.reset(seed=123)
        self.assertEqual(observation.shape[0], 9)
        self.assertIn("progress", info)
        next_observation, reward, terminated, truncated, info = env.step(0)
        self.assertEqual(next_observation.shape[0], 9)
        self.assertIn("heading_error", info)
        env.close()

    def test_improved_env_step(self):
        env = build_env("improved", render=False)
        observation, info = env.reset(seed=123)
        self.assertEqual(observation.shape[0], 11)
        self.assertEqual(info["action_count"], 4)
        next_observation, reward, terminated, truncated, info = env.step(3)
        self.assertEqual(next_observation.shape[0], 11)
        self.assertIn("continuous_radars", info)
        self.assertIn("track_risk", info)
        env.close()

    def test_qtable_save_load(self):
        agent = QTableAgent(QTableConfig(env_variant="original", action_size=3))
        observation = [0, 1, 2, 3, 4]
        action = agent.act(observation, epsilon=0.0)
        self.assertIn(action, [0, 1, 2])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "qtable.npz"
            agent.save(path)
            loaded = QTableAgent.load(path)
            self.assertEqual(loaded.q_table.shape, agent.q_table.shape)

    def test_dqn_forward_and_eval(self):
        agent = DQNAgent(DQNConfig(observation_size=9, action_size=3, warmup_steps=2, batch_size=2, replay_capacity=10))
        observation = [0.0] * 9
        action = agent.act(observation, epsilon=0.0)
        self.assertIn(action, [0, 1, 2])
        agent.remember(observation, 0, 1.0, observation, False)
        agent.remember(observation, 1, 0.5, observation, True)
        self.assertIsNotNone(agent.learn())

    def test_improved_dqn_forward(self):
        agent = DQNAgent(
            DQNConfig(
                observation_size=11,
                action_size=4,
                warmup_steps=2,
                batch_size=2,
                replay_capacity=10,
                double_dqn=True,
                dueling=True,
            )
        )
        observation = [0.0] * 11
        action = agent.act(observation, epsilon=0.0)
        self.assertIn(action, [0, 1, 2, 3])

    def test_evaluation_runs(self):
        agent = QTableAgent(QTableConfig(env_variant="original", action_size=3))
        summary, rows, trajectory = evaluate_agent(agent, "original", episodes=2, seed=123, render=False)
        self.assertEqual(len(rows), 2)
        self.assertIn("mean_reward", summary)
        self.assertGreater(len(trajectory), 0)


if __name__ == "__main__":
    unittest.main()

"""Tabular Q-Learning traffic signal controller for single-intersection SUMO."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np


class TabularQAgent:
    """Tabular Q-learning agent with discretized approach congestion states."""

    def __init__(
        self,
        num_lanes: int,
        num_actions: int,
        max_lane_capacity: int = 30,
        alpha: float = 0.1,
        gamma: float = 0.95,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        seed: int = 42,
    ) -> None:
        """Initialize the Tabular Q-learning agent.

        Args:
            num_lanes: Number of incoming controlled lanes in the observation.
            num_actions: Number of discrete green phases.
            max_lane_capacity: Lane capacity used to denormalize queue ratios.
            alpha: Learning rate.
            gamma: Discount factor.
            eps_start: Initial exploration rate.
            eps_end: Final exploration rate after linear decay.
            seed: Random seed for epsilon-greedy action selection.
        """
        self.num_lanes = num_lanes
        self.num_actions = num_actions
        self.max_lane_capacity = max_lane_capacity
        self.alpha = alpha
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.epsilon = eps_start
        self.seed = seed

        self._rng = np.random.default_rng(seed)
        # 4 approaches x 4 congestion bins (4^4 = 256) x num_actions phases
        self.num_states = (4**4) * num_actions
        self.q_table = np.zeros((self.num_states, num_actions), dtype=np.float64)

    @staticmethod
    def _bin_queue(halted_sum: float) -> int:
        """Map an approach halted vehicle count to 4 discrete congestion levels."""
        if halted_sum < 0.5:
            return 0
        if halted_sum < 3.5:
            return 1
        if halted_sum < 8.5:
            return 2
        return 3

    def discretize(self, obs: np.ndarray) -> int:
        """Discretize a continuous SingleIntersectionEnv observation to a state index."""
        halted_counts = obs[: self.num_lanes] * float(self.max_lane_capacity)
        approach_groups = np.array_split(halted_counts, 4)
        bins = [self._bin_queue(float(np.sum(group))) for group in approach_groups]

        phase_idx = int(np.argmax(obs[-self.num_actions :]))
        state_idx = (
            ((bins[0] * 4 + bins[1]) * 4 + bins[2]) * 4 + bins[3]
        ) * self.num_actions + phase_idx
        return int(state_idx)

    def predict(
        self,
        obs: np.ndarray,
        deterministic: bool = True,
        epsilon: float | None = None,
    ) -> int:
        """Select an action for the given observation."""
        eps = self.epsilon if epsilon is None else epsilon
        if not deterministic and self._rng.random() < eps:
            return int(self._rng.integers(0, self.num_actions))
        state_idx = self.discretize(obs)
        return int(np.argmax(self.q_table[state_idx]))

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """Perform a single Q-learning Bellman update."""
        s = self.discretize(obs)
        s_next = self.discretize(next_obs)
        best_next = 0.0 if done else float(np.max(self.q_table[s_next]))
        td_target = reward + self.gamma * best_next
        self.q_table[s, action] += self.alpha * (td_target - self.q_table[s, action])

    def train(
        self,
        env: Any,
        episodes: int = 300,
        log_csv: str = "results/logs/tabular_q_train.csv",
    ) -> dict[str, Any]:
        """Train the Tabular Q-learning agent on SingleIntersectionEnv.

        Args:
            env: An instance of ``SingleIntersectionEnv``.
            episodes: Number of training episodes.
            log_csv: Destination CSV path for per-episode training metrics.

        Returns:
            Dictionary summarizing training results.
        """
        records: list[dict[str, float | int]] = []

        for ep in range(1, episodes + 1):
            frac = (ep - 1) / max(1, episodes - 1)
            self.epsilon = self.eps_start + frac * (self.eps_end - self.eps_start)

            obs, info = env.reset(seed=self.seed + ep)
            done = False
            ep_reward = 0.0
            queues: list[int] = []

            while not done:
                action = self.predict(obs, deterministic=False, epsilon=self.epsilon)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                self.update(obs, action, float(reward), next_obs, done)

                obs = next_obs
                ep_reward += float(reward)
                queues.append(int(info.get("queue_length", 0)))

            mean_queue = float(np.mean(queues)) if queues else 0.0
            record: dict[str, float | int] = {
                "episode": ep,
                "episode_reward": round(ep_reward, 4),
                "mean_queue": round(mean_queue, 4),
                "waiting_time": round(float(info.get("waiting_time", 0.0)), 4),
                "throughput": int(info.get("throughput", 0)),
                "epsilon": round(self.epsilon, 4),
            }
            records.append(record)

            if ep % 25 == 0 or ep == 1 or ep == episodes:
                print(
                    f"[TabularQ] Ep {ep:>3}/{episodes} | "
                    f"Reward: {ep_reward:>8.2f} | "
                    f"MeanQueue: {mean_queue:>5.2f} | "
                    f"Throughput: {record['throughput']:>4} | "
                    f"Eps: {self.epsilon:.3f}"
                )

        out_path = Path(log_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "episode",
            "episode_reward",
            "mean_queue",
            "waiting_time",
            "throughput",
            "epsilon",
        ]
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

        return {
            "episodes": episodes,
            "final_epsilon": self.epsilon,
            "mean_reward": float(np.mean([r["episode_reward"] for r in records])),
            "log_csv": str(out_path),
        }

    def save(self, path: str | Path) -> Path:
        """Save the Q-table and agent hyperparameters to an ``.npz`` archive."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            np.savez(
                f,
                q_table=self.q_table,
                num_lanes=np.array(self.num_lanes, dtype=np.int64),
                num_actions=np.array(self.num_actions, dtype=np.int64),
                max_lane_capacity=np.array(self.max_lane_capacity, dtype=np.int64),
                alpha=np.array(self.alpha, dtype=np.float64),
                gamma=np.array(self.gamma, dtype=np.float64),
                eps_start=np.array(self.eps_start, dtype=np.float64),
                eps_end=np.array(self.eps_end, dtype=np.float64),
                seed=np.array(self.seed, dtype=np.int64),
            )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> TabularQAgent:
        """Load a saved ``TabularQAgent`` from an ``.npz`` archive."""
        with np.load(Path(path)) as data:
            agent = cls(
                num_lanes=int(data["num_lanes"]),
                num_actions=int(data["num_actions"]),
                max_lane_capacity=int(data["max_lane_capacity"]),
                alpha=float(data["alpha"]),
                gamma=float(data["gamma"]),
                eps_start=float(data["eps_start"]),
                eps_end=float(data["eps_end"]),
                seed=int(data["seed"]),
            )
            agent.q_table = np.array(data["q_table"], dtype=np.float64)
            agent.epsilon = agent.eps_end
        return agent

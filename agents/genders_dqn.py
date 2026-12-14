"""Reproduction of Genders & Razavi (2016) DQTSCA (arXiv:1611.01142)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class GendersDualCNNQNet(nn.Module):
    """Dual-stream 2D CNN Q-network for DTSE presence and speed matrices."""

    def __init__(
        self,
        num_lanes: int,
        num_cells: int,
        num_phases: int,
        num_actions: int,
    ) -> None:
        super().__init__()
        self.num_lanes = num_lanes
        self.num_cells = num_cells
        self.num_phases = num_phases
        self.dtse_size = num_lanes * num_cells

        self.presence_cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=2, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.speed_cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=2, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, num_lanes, num_cells)
            cnn_out_dim = int(self.presence_cnn(dummy).shape[1])

        fc_in = cnn_out_dim * 2 + num_phases
        self.head = nn.Sequential(
            nn.Linear(fc_in, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute Q-values for all discrete green phases."""
        bsz = obs.shape[0]
        pres = obs[:, : self.dtse_size].view(bsz, 1, self.num_lanes, self.num_cells)
        spd = obs[:, self.dtse_size : 2 * self.dtse_size].view(
            bsz, 1, self.num_lanes, self.num_cells
        )
        phase = obs[:, -self.num_phases :]

        pres_emb = self.presence_cnn(pres)
        spd_emb = self.speed_cnn(spd)
        return self.head(torch.cat([pres_emb, spd_emb, phase], dim=-1))


class _ReplayBuffer:
    """Fixed-capacity NumPy ring replay buffer."""

    def __init__(self, capacity: int, obs_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            self.obs[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_obs[idx],
            self.dones[idx],
        )


class GendersDQTSCAAgent:
    """Faithful PyTorch implementation of Genders & Razavi (2016) DQTSCA."""

    def __init__(
        self,
        num_lanes: int,
        num_cells: int,
        num_phases: int,
        num_actions: int,
        obs_dim: int,
        lr: float = 2.5e-4,
        gamma: float = 0.95,
        buffer_size: int = 100_000,
        min_replay_size: int = 2_000,
        batch_size: int = 32,
        target_sync_freq: int = 500,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.num_lanes = num_lanes
        self.num_cells = num_cells
        self.num_phases = num_phases
        self.num_actions = num_actions
        self.obs_dim = obs_dim
        self.lr = lr
        self.gamma = gamma
        self.buffer_size = buffer_size
        self.min_replay_size = min_replay_size
        self.batch_size = batch_size
        self.target_sync_freq = target_sync_freq
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.seed = seed
        self.device = torch.device(device)

        torch.manual_seed(seed)
        self._rng = np.random.default_rng(seed)

        self.q_net = GendersDualCNNQNet(
            num_lanes=num_lanes,
            num_cells=num_cells,
            num_phases=num_phases,
            num_actions=num_actions,
        ).to(self.device)
        self.target_net = GendersDualCNNQNet(
            num_lanes=num_lanes,
            num_cells=num_cells,
            num_phases=num_phases,
            num_actions=num_actions,
        ).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.RMSprop(self.q_net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    @torch.no_grad()
    def predict(
        self,
        obs: np.ndarray,
        deterministic: bool = True,
        epsilon: float = 0.05,
    ) -> int:
        """Select a discrete green phase using greedy or epsilon-greedy policy."""
        if not deterministic and float(self._rng.random()) < epsilon:
            return int(self._rng.integers(0, self.num_actions))
        obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=self.device)
        q_vals = self.q_net(obs_t)
        return int(torch.argmax(q_vals, dim=-1).item())

    def _train_step(self, replay: _ReplayBuffer) -> float:
        b_obs, b_act, b_rew, b_next, b_done = replay.sample(self.batch_size, self._rng)
        obs_t = torch.as_tensor(b_obs, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(b_act, dtype=torch.long, device=self.device)
        rew_t = torch.as_tensor(b_rew, dtype=torch.float32, device=self.device)
        next_t = torch.as_tensor(b_next, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(b_done, dtype=torch.float32, device=self.device)

        q_pred = self.q_net(obs_t).gather(1, act_t.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_t).max(dim=1).values
            target = rew_t + self.gamma * next_q * (1.0 - done_t)

        loss = self.loss_fn(q_pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()
        return float(loss.item())

    def train(
        self,
        env: Any,
        timesteps: int = 150_000,
        log_csv: str = "results/logs/genders_dqn_train.csv",
    ) -> dict[str, Any]:
        """Train Genders-2016 DQTSCA for a fixed number of RL decision steps."""
        replay = _ReplayBuffer(capacity=self.buffer_size, obs_dim=self.obs_dim)
        records: list[dict[str, float | int]] = []

        obs, _ = env.reset(seed=self.seed)
        ep_reward = 0.0
        episode = 0
        grad_steps = 0

        for step in range(1, timesteps + 1):
            frac = min(1.0, step / max(1, int(0.8 * timesteps)))
            eps = self.eps_start + frac * (self.eps_end - self.eps_start)

            action = self.predict(obs, deterministic=False, epsilon=eps)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)

            replay.add(obs, action, float(reward), next_obs, bool(terminated))
            obs = next_obs
            ep_reward += float(reward)

            if replay.size >= self.min_replay_size:
                self._train_step(replay)
                grad_steps += 1
                if grad_steps % self.target_sync_freq == 0:
                    self.target_net.load_state_dict(self.q_net.state_dict())

            if done:
                episode += 1
                kpis = env.get_episode_kpis()
                rec = {
                    "episode": episode,
                    "timesteps": step,
                    "episode_reward": round(ep_reward, 4),
                    "avg_waiting_time": float(kpis["avg_waiting_time"]),
                    "avg_queue_length": float(kpis["avg_queue_length"]),
                    "total_throughput": int(kpis["total_throughput"]),
                    "epsilon": round(eps, 4),
                }
                records.append(rec)
                if episode % 10 == 0 or episode == 1:
                    print(
                        f"[Genders-DQN] Ep {episode:>3} | Step {step:>6}/{timesteps} | "
                        f"Reward: {ep_reward:>8.2f} | Wait: {rec['avg_waiting_time']:>5.2f}s | "
                        f"Queue: {rec['avg_queue_length']:>5.2f} | Eps: {eps:.3f}"
                    )
                obs, _ = env.reset(seed=self.seed + episode)
                ep_reward = 0.0

        log_path = Path(log_csv)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "episode",
            "timesteps",
            "episode_reward",
            "avg_waiting_time",
            "avg_queue_length",
            "total_throughput",
            "epsilon",
        ]
        with log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

        return {"episodes": episode, "timesteps": timesteps, "log_csv": str(log_path)}

    def save(self, path: str | Path = "results/checkpoints/genders_dqn_single.pt") -> Path:
        """Save model weights and architecture metadata to a .pt checkpoint."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "num_lanes": self.num_lanes,
                "num_cells": self.num_cells,
                "num_phases": self.num_phases,
                "num_actions": self.num_actions,
                "obs_dim": self.obs_dim,
                "lr": self.lr,
                "gamma": self.gamma,
                "seed": self.seed,
            },
            "q_net_state_dict": self.q_net.state_dict(),
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load(
        cls, path: str | Path = "results/checkpoints/genders_dqn_single.pt", device: str = "cpu"
    ) -> GendersDQTSCAAgent:
        """Load a saved GendersDQTSCAAgent checkpoint."""
        payload = torch.load(Path(path), map_location=device, weights_only=True)
        agent = cls(device=device, **payload["config"])
        agent.q_net.load_state_dict(payload["q_net_state_dict"])
        agent.target_net.load_state_dict(payload["q_net_state_dict"])
        agent.q_net.eval()
        return agent

"""Parameter-Sharing IPPO and CTDE MAPPO for multi-intersection ATSC."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

if TYPE_CHECKING:
    from envs.sumo_multi_env import MultiIntersectionEnv


class ActorNet(nn.Module):
    """Shared MLP policy network mapping local observation to action logits."""

    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return unnormalized action logits."""
        return self.net(obs)


class CriticNet(nn.Module):
    """Value network for IPPO (local obs) or MAPPO (global state + agent ID)."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return scalar state value estimate."""
        return self.net(x).squeeze(-1)


class MARLController:
    """Parameter-sharing IPPO and CTDE MAPPO controller."""

    def __init__(
        self,
        algo: str,
        obs_dim: int,
        act_dim: int,
        num_agents: int,
        global_state_dim: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        n_epochs: int = 10,
        batch_size: int = 128,
        rollout_steps: int = 240,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        """Initialize the IPPO or MAPPO controller."""
        if algo not in ("ippo", "mappo"):
            raise ValueError(f"Unsupported algo '{algo}'. Use 'ippo' or 'mappo'.")

        self.algo = algo
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_agents = num_agents
        self.global_state_dim = global_state_dim
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.rollout_steps = rollout_steps
        self.device = torch.device(device)
        self.seed = seed

        torch.manual_seed(seed)
        np.random.seed(seed)

        critic_in_dim = obs_dim if algo == "ippo" else (global_state_dim + num_agents)
        self.actor = ActorNet(obs_dim=obs_dim, act_dim=act_dim).to(self.device)
        self.critic = CriticNet(in_dim=critic_in_dim).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=lr,
        )

        self._agent_eye = np.eye(num_agents, dtype=np.float32)

    def _build_critic_inputs(
        self,
        obs_batch: np.ndarray,
        global_state: np.ndarray | None,
    ) -> np.ndarray:
        """Build critic input array of shape (N, critic_in_dim)."""
        if self.algo == "ippo":
            return obs_batch
        assert global_state is not None
        gs_tiled = np.broadcast_to(global_state[None, :], (self.num_agents, self.global_state_dim))
        return np.concatenate([gs_tiled, self._agent_eye], axis=-1).astype(np.float32)

    @torch.no_grad()
    def predict(
        self,
        obs_dict: dict[str, np.ndarray],
        agent_order: list[str],
        deterministic: bool = True,
    ) -> dict[str, int]:
        """Select actions for all agents in a single batched forward pass."""
        obs_arr = np.stack([obs_dict[aid] for aid in agent_order], axis=0)
        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
        logits = self.actor(obs_t)
        if deterministic:
            acts = torch.argmax(logits, dim=-1).cpu().numpy()
        else:
            dist = Categorical(logits=logits)
            acts = dist.sample().cpu().numpy()
        return {aid: int(acts[i]) for i, aid in enumerate(agent_order)}

    @torch.no_grad()
    def _act_and_value(
        self,
        obs_arr: np.ndarray,
        critic_arr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample actions and compute log-probs and critic values."""
        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
        crit_t = torch.as_tensor(critic_arr, dtype=torch.float32, device=self.device)

        logits = self.actor(obs_t)
        dist = Categorical(logits=logits)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        values = self.critic(crit_t)

        return (
            actions.cpu().numpy(),
            log_probs.cpu().numpy(),
            values.cpu().numpy(),
        )

    def _update_ppo(
        self,
        obs_buf: np.ndarray,
        crit_buf: np.ndarray,
        act_buf: np.ndarray,
        logp_buf: np.ndarray,
        val_buf: np.ndarray,
        rew_buf: np.ndarray,
        done_buf: np.ndarray,
        last_values: np.ndarray,
    ) -> None:
        """Compute GAE advantages and perform clipped surrogate PPO updates."""
        t_steps, n_agents = rew_buf.shape
        adv_buf = np.zeros((t_steps, n_agents), dtype=np.float32)
        last_gae = np.zeros(n_agents, dtype=np.float32)

        for t in reversed(range(t_steps)):
            next_val = last_values if t == t_steps - 1 else val_buf[t + 1]
            non_terminal = 1.0 - done_buf[t]
            delta = rew_buf[t] + self.gamma * next_val * non_terminal - val_buf[t]
            last_gae = delta + self.gamma * self.gae_lambda * non_terminal * last_gae
            adv_buf[t] = last_gae

        ret_buf = adv_buf + val_buf

        # Flatten (T, N, ...) -> (T * N, ...)
        b_obs = torch.as_tensor(obs_buf.reshape(-1, self.obs_dim), dtype=torch.float32, device=self.device)
        b_crit = torch.as_tensor(
            crit_buf.reshape(-1, crit_buf.shape[-1]), dtype=torch.float32, device=self.device
        )
        b_act = torch.as_tensor(act_buf.reshape(-1), dtype=torch.long, device=self.device)
        b_old_logp = torch.as_tensor(logp_buf.reshape(-1), dtype=torch.float32, device=self.device)
        b_adv = torch.as_tensor(adv_buf.reshape(-1), dtype=torch.float32, device=self.device)
        b_ret = torch.as_tensor(ret_buf.reshape(-1), dtype=torch.float32, device=self.device)

        if b_adv.numel() > 1:
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        total_samples = b_obs.shape[0]
        indices = np.arange(total_samples)

        for _ in range(self.n_epochs):
            np.random.shuffle(indices)
            for start in range(0, total_samples, self.batch_size):
                mb_idx = torch.as_tensor(
                    indices[start : start + self.batch_size],
                    dtype=torch.long,
                    device=self.device,
                )
                logits = self.actor(b_obs[mb_idx])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(b_act[mb_idx])
                entropy = dist.entropy().mean()
                new_val = self.critic(b_crit[mb_idx])

                ratio = torch.exp(new_logp - b_old_logp[mb_idx])
                surr1 = ratio * b_adv[mb_idx]
                surr2 = (
                    torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range)
                    * b_adv[mb_idx]
                )
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * ((new_val - b_ret[mb_idx]) ** 2).mean()

                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.max_grad_norm,
                )
                self.optimizer.step()

    def train(
        self,
        env: MultiIntersectionEnv,
        total_timesteps: int = 150_000,
        log_csv: str = "results/logs/marl_train.csv",
        save_path: str | None = None,
    ) -> dict[str, Any]:
        """Train IPPO or MAPPO on MultiIntersectionEnv."""
        agent_order = list(env.possible_agents)
        n_agents = len(agent_order)
        critic_dim = self.obs_dim if self.algo == "ippo" else (self.global_state_dim + n_agents)

        obs_buf = np.zeros((self.rollout_steps, n_agents, self.obs_dim), dtype=np.float32)
        crit_buf = np.zeros((self.rollout_steps, n_agents, critic_dim), dtype=np.float32)
        act_buf = np.zeros((self.rollout_steps, n_agents), dtype=np.int64)
        logp_buf = np.zeros((self.rollout_steps, n_agents), dtype=np.float32)
        val_buf = np.zeros((self.rollout_steps, n_agents), dtype=np.float32)
        rew_buf = np.zeros((self.rollout_steps, n_agents), dtype=np.float32)
        done_buf = np.zeros((self.rollout_steps, n_agents), dtype=np.float32)

        records: list[dict[str, float | int]] = []
        episode = 0
        env_steps = 0

        obs_dict, _ = env.reset(seed=self.seed)
        ep_reward = 0.0
        buf_idx = 0

        while env_steps < total_timesteps:
            obs_arr = np.stack([obs_dict[aid] for aid in agent_order], axis=0)
            g_state = env.get_global_state() if self.algo == "mappo" else None
            crit_arr = self._build_critic_inputs(obs_arr, g_state)

            acts, logps, vals = self._act_and_value(obs_arr, crit_arr)
            act_dict = {aid: int(acts[i]) for i, aid in enumerate(agent_order)}

            next_obs_dict, rew_dict, term_dict, trunc_dict, _ = env.step(act_dict)
            rew_arr = np.array([rew_dict[aid] for aid in agent_order], dtype=np.float32)
            term_arr = np.array([float(term_dict[aid]) for aid in agent_order], dtype=np.float32)
            ep_done = any(term_dict.values()) or any(trunc_dict.values())

            obs_buf[buf_idx] = obs_arr
            crit_buf[buf_idx] = crit_arr
            act_buf[buf_idx] = acts
            logp_buf[buf_idx] = logps
            val_buf[buf_idx] = vals
            rew_buf[buf_idx] = rew_arr
            done_buf[buf_idx] = term_arr

            buf_idx += 1
            env_steps += 1
            ep_reward += float(np.mean(rew_arr))
            obs_dict = next_obs_dict

            if buf_idx == self.rollout_steps or env_steps == total_timesteps:
                next_obs_arr = np.stack([obs_dict[aid] for aid in agent_order], axis=0)
                next_gs = env.get_global_state() if self.algo == "mappo" else None
                next_crit = self._build_critic_inputs(next_obs_arr, next_gs)
                with torch.no_grad():
                    last_vals = (
                        self.critic(torch.as_tensor(next_crit, dtype=torch.float32, device=self.device))
                        .cpu()
                        .numpy()
                    )
                self._update_ppo(
                    obs_buf=obs_buf[:buf_idx],
                    crit_buf=crit_buf[:buf_idx],
                    act_buf=act_buf[:buf_idx],
                    logp_buf=logp_buf[:buf_idx],
                    val_buf=val_buf[:buf_idx],
                    rew_buf=rew_buf[:buf_idx],
                    done_buf=done_buf[:buf_idx],
                    last_values=last_vals,
                )
                buf_idx = 0

            if ep_done:
                episode += 1
                kpis = env.get_episode_kpis()
                rec: dict[str, float | int] = {
                    "episode": episode,
                    "env_steps": env_steps,
                    "episode_reward": round(ep_reward, 4),
                    "mean_queue": float(kpis["avg_queue_length"]),
                    "avg_waiting_time": float(kpis["avg_waiting_time"]),
                    "total_throughput": int(kpis["total_throughput"]),
                    "avg_travel_time": float(kpis["avg_travel_time"]),
                    "phase_switches": float(kpis["phase_switches"]),
                }
                records.append(rec)
                print(
                    f"[{self.algo.upper()}] Ep {episode:>3} | Steps {env_steps:>6}/{total_timesteps} | "
                    f"Reward: {ep_reward:>8.2f} | Queue: {rec['mean_queue']:>6.2f} | "
                    f"Wait: {rec['avg_waiting_time']:>6.2f}s | Thr: {rec['total_throughput']:>4}"
                )
                obs_dict, _ = env.reset(seed=self.seed + episode)
                ep_reward = 0.0

        log_path = Path(log_csv)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "episode",
            "env_steps",
            "episode_reward",
            "mean_queue",
            "avg_waiting_time",
            "total_throughput",
            "avg_travel_time",
            "phase_switches",
        ]
        with log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

        if save_path is not None:
            self.save(save_path)

        return {
            "episodes": episode,
            "env_steps": env_steps,
            "log_csv": str(log_path),
        }

    def save(self, path: str | Path) -> Path:
        """Save actor/critic weights and architecture config to a .pt file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "algo": self.algo,
                "obs_dim": self.obs_dim,
                "act_dim": self.act_dim,
                "num_agents": self.num_agents,
                "global_state_dim": self.global_state_dim,
                "lr": self.lr,
                "gamma": self.gamma,
                "gae_lambda": self.gae_lambda,
                "clip_range": self.clip_range,
                "ent_coef": self.ent_coef,
                "vf_coef": self.vf_coef,
                "max_grad_norm": self.max_grad_norm,
                "n_epochs": self.n_epochs,
                "batch_size": self.batch_size,
                "rollout_steps": self.rollout_steps,
                "seed": self.seed,
            },
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> MARLController:
        """Load a saved MARLController checkpoint."""
        payload = torch.load(Path(path), map_location=device, weights_only=True)
        cfg = payload["config"]
        controller = cls(device=device, **cfg)
        controller.actor.load_state_dict(payload["actor_state_dict"])
        controller.critic.load_state_dict(payload["critic_state_dict"])
        controller.actor.eval()
        controller.critic.eval()
        return controller

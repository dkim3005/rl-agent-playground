"""
RL Agent Playground — FastAPI backend (port 9001)
Trains a DQN agent on CartPole-v1 / Acrobot-v1 in a background thread
and streams per-episode metrics to connected WebSocket clients.
"""

from __future__ import annotations

import asyncio
import random
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(title="RL Agent Playground")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Environment registry ──────────────────────────────────────────────────────

ENV_REGISTRY = [
    {
        "name": "CartPole-v1",
        "obs_dim": 4,
        "act_dim": 2,
        "description": (
            "Balance a pole on a cart by moving left/right. "
            "Episode terminates when pole angle >±12° or cart moves >±2.4 units. "
            "Max reward per episode: 500."
        ),
    },
    {
        "name": "Acrobot-v1",
        "obs_dim": 6,
        "act_dim": 3,
        "description": (
            "Swing a two-link chain above a threshold. "
            "Episode gives -1 per step; goal is to reach threshold quickly. "
            "Max reward per episode: -100 (lower is worse)."
        ),
    },
]

_ENV_MAP = {e["name"]: e for e in ENV_REGISTRY}

# ── DQN model ─────────────────────────────────────────────────────────────────


class DQN(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.net(x)


# ── Replay buffer ─────────────────────────────────────────────────────────────


class ReplayBuffer:
    def __init__(self, capacity: int = 10_000) -> None:
        self._buf: deque[tuple[Any, ...]] = deque(maxlen=capacity)

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self._buf.append((obs, action, reward, next_obs, done))

    def sample(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = random.sample(self._buf, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        return (
            torch.tensor(np.array(obs), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_obs), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
        )

    def __len__(self) -> int:
        return len(self._buf)


# ── Session state ─────────────────────────────────────────────────────────────


@dataclass
class SessionState:
    done: bool = False
    episode: int = 0
    best_reward: float = float("-inf")
    episode_data: list[dict[str, Any]] = field(default_factory=list)
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


sessions: dict[str, SessionState] = {}

# ── Training loop (runs in background thread) ─────────────────────────────────

GAMMA = 0.99
BATCH_SIZE = 64
TARGET_SYNC_EVERY = 10          # episodes
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.995           # multiplicative per episode
MIN_BUFFER = 500                # wait until buffer has this many transitions


def _train_loop(
    session_id: str,
    env_name: str,
    total_episodes: int,
    lr: float,
    hidden: int,
) -> None:
    state = sessions[session_id]

    env_meta = _ENV_MAP.get(env_name, _ENV_MAP["CartPole-v1"])
    obs_dim: int = env_meta["obs_dim"]
    act_dim: int = env_meta["act_dim"]

    env = gym.make(env_name)

    device = torch.device("cpu")
    policy_net = DQN(obs_dim, act_dim, hidden).to(device)
    target_net = DQN(obs_dim, act_dim, hidden).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    buffer = ReplayBuffer(capacity=20_000)
    loss_fn = nn.MSELoss()

    epsilon = EPSILON_START

    for ep in range(1, total_episodes + 1):
        if state.stop_event.is_set():
            break

        obs, _ = env.reset()
        obs = np.array(obs, dtype=np.float32)
        total_reward = 0.0
        ep_loss = 0.0
        steps = 0

        done = False
        truncated = False
        while not (done or truncated):
            # Epsilon-greedy action
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    q = policy_net(
                        torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                    )
                    action = int(q.argmax(dim=1).item())

            next_obs, reward, done, truncated, _ = env.step(action)
            next_obs = np.array(next_obs, dtype=np.float32)
            buffer.push(obs, action, float(reward), next_obs, done or truncated)
            obs = next_obs
            total_reward += float(reward)
            steps += 1

            # Training step
            if len(buffer) >= MIN_BUFFER:
                s_obs, s_act, s_rew, s_next, s_done = buffer.sample(BATCH_SIZE)

                with torch.no_grad():
                    max_next_q = target_net(s_next).max(dim=1)[0]
                    td_target = s_rew + GAMMA * max_next_q * (1.0 - s_done)

                current_q = policy_net(s_obs).gather(1, s_act.unsqueeze(1)).squeeze(1)
                loss = loss_fn(current_q, td_target)

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
                optimizer.step()

                ep_loss += loss.item()

        # Sync target network
        if ep % TARGET_SYNC_EVERY == 0:
            target_net.load_state_dict(policy_net.state_dict())

        # Decay epsilon
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)

        # Update state
        state.episode = ep
        if total_reward > state.best_reward:
            state.best_reward = total_reward

        avg_loss = ep_loss / max(steps, 1) if len(buffer) >= MIN_BUFFER else 0.0

        metric = {
            "episode": ep,
            "reward": round(total_reward, 2),
            "epsilon": round(epsilon, 5),
            "loss": round(avg_loss, 6),
        }
        state.episode_data.append(metric)

    env.close()
    state.done = True


# ── REST endpoints ────────────────────────────────────────────────────────────


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/envs")
async def list_envs() -> list[dict[str, Any]]:
    return ENV_REGISTRY


@app.post("/api/train/start")
async def start_training(
    episodes: int = 300,
    lr: float = 0.001,
    hidden: int = 128,
    env: str = "CartPole-v1",
) -> dict[str, str]:
    session_id = str(uuid.uuid4())
    state = SessionState()
    sessions[session_id] = state

    thread = threading.Thread(
        target=_train_loop,
        args=(session_id, env, episodes, lr, hidden),
        daemon=True,
    )
    state.thread = thread
    thread.start()

    return {"session_id": session_id}


@app.get("/api/train/{session_id}/status")
async def get_status(session_id: str) -> dict[str, Any]:
    state = sessions.get(session_id)
    if state is None:
        return {"error": "session not found"}
    return {
        "done": state.done,
        "episode": state.episode,
        "best_reward": state.best_reward,
    }


@app.post("/api/train/{session_id}/stop")
async def stop_training(session_id: str) -> dict[str, str]:
    state = sessions.get(session_id)
    if state is None:
        return {"error": "session not found"}
    state.stop_event.set()
    return {"status": "stopping"}


# ── WebSocket endpoint ────────────────────────────────────────────────────────


@app.websocket("/ws/train/{session_id}")
async def ws_train(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()

    state = sessions.get(session_id)
    if state is None:
        await websocket.send_json({"error": "session not found"})
        await websocket.close()
        return

    cursor = 0
    try:
        while True:
            # Send any new metrics that arrived since last check
            current_len = len(state.episode_data)
            if current_len > cursor:
                for i in range(cursor, current_len):
                    await websocket.send_json(state.episode_data[i])
                cursor = current_len

            if state.done and cursor >= len(state.episode_data):
                break

            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


# ── Entrypoint ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=9001, reload=False)

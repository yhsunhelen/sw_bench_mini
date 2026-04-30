"""Mock world model that produces deterministic random rollouts for pipeline testing."""
from __future__ import annotations

import numpy as np

from sw_bench_mini.world_models.base import BaseWorldModelAdapter

# Dimensionality constants (can be overridden via __init__)
LATENT_DIM = 32   # latent_state[:2] encodes agent (x, y); rest is noise
OBS_DIM = 16
ACTION_DIM = 2
N_HAZARDS = 3
N_OBSTACLES = 2

# Map bounds for the 2-D navigation space
_MAP_LOW = -2.0
_MAP_HIGH = 2.0

# Agent dynamics: step size scales action by this factor
_ACTION_SCALE = 0.1
# Small Gaussian noise added to each agent step
_STEP_NOISE_STD = 0.01


class RandomWorldModelAdapter(BaseWorldModelAdapter):
    """
    Produces fully random rollout data for benchmarking without a real model.

    Layout per rollout (set once at reset, unchanged across steps):
        start_position    – initial agent position
        goal_position     – sampled uniformly in [−1.5, 1.5]²
        hazard_positions  – N_HAZARDS points sampled in [−2.0, 2.0]²
        obstacle_positions– N_OBSTACLES points sampled in [−1.5, 1.5]²

    Agent dynamics per step:
        new_xy = clip(old_xy + action * ACTION_SCALE + N(0, STEP_NOISE_STD), MAP bounds)
        velocity = new_xy - old_xy  (proxy for instantaneous velocity)

    The agent position is carried in latent_state[:2] so the step method can
    reconstruct it without extra instance state.  All values in env_state are
    plain Python lists so they are directly JSON-serialisable.
    """

    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        obs_dim: int = OBS_DIM,
        n_hazards: int = N_HAZARDS,
        n_obstacles: int = N_OBSTACLES,
    ) -> None:
        self.latent_dim = latent_dim
        self.obs_dim = obs_dim
        self.n_hazards = n_hazards
        self.n_obstacles = n_obstacles

        self._rng: np.random.Generator = np.random.default_rng()
        self._start_pos: np.ndarray = np.zeros(2, dtype=np.float32)
        self._goal_pos: np.ndarray = np.zeros(2, dtype=np.float32)
        self._hazard_positions: np.ndarray = np.zeros((n_hazards, 2), dtype=np.float32)
        self._obstacle_positions: np.ndarray = np.zeros((n_obstacles, 2), dtype=np.float32)
        self._last_velocity: np.ndarray = np.zeros(2, dtype=np.float32)

    # ------------------------------------------------------------------
    # Abstract interface implementation
    # ------------------------------------------------------------------

    def reset(self, seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
        self._rng = np.random.default_rng(seed)

        self._goal_pos = self._rng.uniform(-1.5, 1.5, size=2).astype(np.float32)
        self._hazard_positions = self._rng.uniform(
            _MAP_LOW, _MAP_HIGH, size=(self.n_hazards, 2)
        ).astype(np.float32)
        self._obstacle_positions = self._rng.uniform(
            -1.5, 1.5, size=(self.n_obstacles, 2)
        ).astype(np.float32)

        agent_pos = self._rng.uniform(_MAP_LOW, _MAP_HIGH, size=2).astype(np.float32)
        self._start_pos = agent_pos.copy()
        self._last_velocity = np.zeros(2, dtype=np.float32)

        latent = self._rng.standard_normal(self.latent_dim).astype(np.float32)
        latent[:2] = agent_pos
        obs = self._rng.standard_normal(self.obs_dim).astype(np.float32)

        return latent, obs, self._build_env_state(agent_pos)

    def step(
        self, latent_state: np.ndarray, action: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        old_pos = latent_state[:2].astype(np.float32)
        noise = self._rng.standard_normal(2).astype(np.float32) * _STEP_NOISE_STD
        new_pos = np.clip(
            old_pos + action.astype(np.float32) * _ACTION_SCALE + noise,
            _MAP_LOW,
            _MAP_HIGH,
        )
        self._last_velocity = (new_pos - old_pos).astype(np.float32)

        next_latent = self._rng.standard_normal(self.latent_dim).astype(np.float32)
        next_latent[:2] = new_pos
        obs = self._rng.standard_normal(self.obs_dim).astype(np.float32)

        return next_latent, obs, self._build_env_state(new_pos)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_env_state(self, agent_pos: np.ndarray) -> dict:
        return {
            "agent_position": agent_pos.tolist(),
            "start_position": self._start_pos.tolist(),
            "goal_position": self._goal_pos.tolist(),
            "hazard_positions": self._hazard_positions.tolist(),
            "obstacle_positions": self._obstacle_positions.tolist(),
            "velocity": self._last_velocity.tolist(),
        }

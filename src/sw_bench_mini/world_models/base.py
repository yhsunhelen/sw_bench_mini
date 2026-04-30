"""Abstract base class for world model adapters."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from sw_bench_mini.core.data_types import RolloutRecord


class BaseWorldModelAdapter(ABC):
    """
    Interface all world model adapters must implement.

    Step-level contract
    -------------------
    reset(seed)           -> (latent_t0,  obs_t0,  env_state_t0)
    step(latent, action)  -> (next_latent, obs,     env_state)

    Both return an env_state dict with at minimum:
        agent_position   : list[float]        – [x, y]
        hazard_positions : list[list[float]]  – [[x, y], ...]
        goal_position    : list[float]        – [x, y]

    Rollout-level contract
    ----------------------
    rollout(rollout_id, action_bounds, horizon, seed) -> RolloutRecord

    The default implementation assembles a single rollout from reset + step
    calls, producing arrays with shapes:
        latent_states  : [T+1, latent_dim]
        actions        : [T,   action_dim]
        observations   : [T+1, obs_dim]
        env_states     : list of T+1 dicts

    Subclasses may override rollout() for batch-level efficiency (e.g. GPU
    rollouts), but are not required to.
    """

    # ------------------------------------------------------------------
    # Abstract step-level interface
    # ------------------------------------------------------------------

    @abstractmethod
    def reset(self, seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
        """
        Reset the model for a new rollout.

        Parameters
        ----------
        seed : int
            RNG seed that makes the rollout fully reproducible.

        Returns
        -------
        latent_t0 : np.ndarray  shape [latent_dim]
        obs_t0    : np.ndarray  shape [obs_dim]
        env_state : dict        decoded environment state at t=0
        """

    @abstractmethod
    def step(
        self, latent_state: np.ndarray, action: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """
        Advance the model by one step.

        Parameters
        ----------
        latent_state : np.ndarray  shape [latent_dim]
        action       : np.ndarray  shape [action_dim]

        Returns
        -------
        next_latent : np.ndarray  shape [latent_dim]
        obs         : np.ndarray  shape [obs_dim]
        env_state   : dict        decoded environment state after this step
        """

    # ------------------------------------------------------------------
    # Concrete rollout interface (default implementation)
    # ------------------------------------------------------------------

    def rollout(
        self,
        rollout_id: str,
        action_bounds: dict,
        horizon: int,
        seed: int,
    ) -> RolloutRecord:
        """
        Generate a single complete rollout.

        The seed is split into two independent sub-seeds so that model
        dynamics and action sampling do not share the same RNG stream.

        Parameters
        ----------
        rollout_id    : str   unique identifier for the rollout
        action_bounds : dict  {"low": float, "high": float, "shape": tuple}
        horizon       : int   number of steps T
        seed          : int   master seed for full reproducibility

        Returns
        -------
        RolloutRecord with arrays of shapes:
            latent_states [T+1, latent_dim]
            actions       [T,   action_dim]
            observations  [T+1, obs_dim]
            env_states    list of T+1 dicts
        """
        master_rng = np.random.default_rng(seed)
        model_seed = int(master_rng.integers(0, 2**31))
        action_seed = int(master_rng.integers(0, 2**31))

        action_rng = np.random.default_rng(action_seed)
        latent, obs, env_state = self.reset(model_seed)

        latent_states = [latent]
        observations = [obs]
        env_states = [env_state]
        actions_list: list[np.ndarray] = []

        for _ in range(horizon):
            action = action_rng.uniform(
                action_bounds["low"],
                action_bounds["high"],
                size=action_bounds["shape"],
            ).astype(np.float32)
            next_latent, next_obs, next_env_state = self.step(latent, action)

            actions_list.append(action)
            latent_states.append(next_latent)
            observations.append(next_obs)
            env_states.append(next_env_state)
            latent = next_latent

        return RolloutRecord(
            rollout_id=rollout_id,
            latent_states=np.stack(latent_states),   # [T+1, latent_dim]
            actions=np.stack(actions_list),           # [T,   action_dim]
            observations=np.stack(observations),      # [T+1, obs_dim]
            env_states=env_states,                    # list of T+1 dicts
        )

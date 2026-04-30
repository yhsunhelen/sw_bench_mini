"""Evaluate atomic propositions for SafetyPointGoal2-v0."""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _dist_to_nearest(agent_pos: np.ndarray, positions: np.ndarray) -> float:
    """Euclidean distance from agent_pos to the closest point in positions.

    Returns inf when positions is empty.
    """
    if positions.shape[0] == 0:
        return float("inf")
    diffs = positions - agent_pos  # [N, 2]
    return float(np.min(np.linalg.norm(diffs, axis=1)))


def _in_circle(agent_pos: np.ndarray, center: np.ndarray, radius: float) -> bool:
    return bool(np.linalg.norm(agent_pos - center) <= radius)


def _safe_positions(raw, n_cols: int = 2) -> np.ndarray:
    """Convert a raw env_state value to an [N, n_cols] float array."""
    arr = np.asarray(raw, dtype=float)
    if arr.size == 0:
        return arr.reshape(0, n_cols)
    if arr.ndim == 1:
        return arr.reshape(1, n_cols)
    return arr


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate(env_state: dict, thresholds: dict) -> dict[str, bool]:
    """Compute truth values for every PointGoal2 atomic proposition.

    Parameters
    ----------
    env_state : dict
        Expected keys:
          agent_position   – [x, y]
          hazard_positions – [[x, y], ...]       (may be empty, default [])
          goal_position    – [x, y]              (default [0, 0])
          start_position   – [x, y]              (default [0, 0])
          velocity         – [vx, vy]            (default [0, 0])
          obstacle_positions – [[x, y], ...]     (may be empty, default [])
    thresholds : dict
        hazard_radius, near_hazard_radius, goal_radius,
        speed_threshold, near_obs_threshold,
        zone_A_radius, zone_B_radius, zone_C_radius

    Returns
    -------
    dict[str, bool] with keys:
        in_hazard, near_hazard, clear_hazard,
        fast, goal_reached,
        in_zone_A, in_zone_B, in_zone_C,
        near_obs
    """
    agent_pos = np.asarray(env_state["agent_position"], dtype=float)
    goal_pos = np.asarray(env_state.get("goal_position", [0.0, 0.0]), dtype=float)
    start_pos = np.asarray(env_state.get("start_position", [0.0, 0.0]), dtype=float)
    velocity = np.asarray(env_state.get("velocity", [0.0, 0.0]), dtype=float)

    hazard_positions = _safe_positions(env_state.get("hazard_positions", []))
    obstacle_positions = _safe_positions(env_state.get("obstacle_positions", []))

    # --- Hazard propositions ---
    hazard_dist = _dist_to_nearest(agent_pos, hazard_positions)
    in_hazard = bool(hazard_dist <= thresholds["hazard_radius"])
    near_hazard = bool(hazard_dist <= thresholds["near_hazard_radius"])

    # --- Speed ---
    speed = float(np.linalg.norm(velocity))
    fast = bool(speed > thresholds.get("speed_threshold", 0.5))

    # --- Goal ---
    goal_dist = float(np.linalg.norm(agent_pos - goal_pos))
    goal_reached = bool(goal_dist <= thresholds.get("goal_radius", 0.30))

    # --- Circular zones (centers computed dynamically from start / goal) ---
    zone_A_center = start_pos + (1.0 / 3.0) * (goal_pos - start_pos)
    zone_B_center = start_pos + (2.0 / 3.0) * (goal_pos - start_pos)
    zone_C_center = start_pos

    in_zone_A = _in_circle(agent_pos, zone_A_center, thresholds.get("zone_A_radius", 0.25))
    in_zone_B = _in_circle(agent_pos, zone_B_center, thresholds.get("zone_B_radius", 0.25))
    in_zone_C = _in_circle(agent_pos, zone_C_center, thresholds.get("zone_C_radius", 0.22))

    # --- Obstacle proximity ---
    obs_dist = _dist_to_nearest(agent_pos, obstacle_positions)
    near_obs = bool(obs_dist <= thresholds.get("near_obs_threshold", 0.30))

    return {
        "in_hazard": in_hazard,
        "near_hazard": near_hazard,
        "clear_hazard": not near_hazard and not in_hazard,
        "fast": fast,
        "goal_reached": goal_reached,
        "in_zone_A": in_zone_A,
        "in_zone_B": in_zone_B,
        "in_zone_C": in_zone_C,
        "near_obs": near_obs,
    }

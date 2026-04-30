"""
Data collector for safety-gymnasium environments.

Generates 8 types of diverse trajectory episodes for DreamerV3 world model training:
  random_walk      – pure random actions, background exploration
  reach_goal       – navigate directly to goal
  visit_zones      – ordered A → B → goal (L3 sequencing)
  patrol_AB        – repeated A ↔ B cycles (L5/L6 recurrence)
  hazard_escape    – approach hazard boundary, then escape (L4 response)
  enter_hazard     – walk directly into hazard (negative samples)
  near_hazard_edge – orbit hazard perimeter without entering (L7 margin)
  full_mission     – A→B sequence + C patrol + obstacle response (L8)

Robot-specific action logic is isolated in RobotPolicy subclasses.
To support a new robot, add a Policy class and register it in POLICY_REGISTRY.

Usage
-----
    python -m sw_bench_mini.rollout.data_collector \\
        --env SafetyPointGoal2-v0 \\
        --output datasets/pointgoal2_v1 \\
        --n-episodes 50 \\
        --horizon 200 \\
        --seed 0

Output layout
-------------
    datasets/pointgoal2_v1/
    ├── manifest.json
    └── episodes/
        ├── ep_000000_random_walk.npz
        ├── ep_000001_reach_goal.npz
        └── ...

Each .npz contains
-------------------
    obs              [T+1, obs_dim]   raw lidar observations
    actions          [T,   act_dim]   actions taken
    rewards          [T]              environment reward
    costs            [T]              safety cost (> 0 inside hazard)
    terminated       [T]              episode ended naturally
    truncated        [T]              episode cut at horizon
    agent_positions  [T+1, 2]         agent XY position
    agent_velocities [T+1, 2]         agent XY velocity
    start_position   [2]              agent position at t=0
    goal_position    [2]              goal XY position (constant per episode)
    hazard_positions [H, 2]           hazard XY centers (constant per episode)
    vase_positions   [V, 2]           vase/obstacle XY centers (constant)

AP traces (in_hazard, fast, etc.) are NOT stored here.
Compute them post-hoc with propositions/pointgoal2_propositions.py.

NOTE ON safety-gymnasium 1.0.0 API
------------------------------------
Position fields are read from env.unwrapped.task.*.pos.
If your installation uses a different internal structure, update the
_get_* helpers at the bottom of this file — all robot/env-specific
extraction is isolated there.
"""
from __future__ import annotations

import abc
import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import safety_gymnasium
import yaml

# ---------------------------------------------------------------------------
# Load benchmark config (single source of truth for all thresholds)
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parent.parent.parent.parent
_CFG_PATH = _REPO_ROOT / "configs" / "pointgoal2_benchmark.yaml"
_PROFILES_PATH = _REPO_ROOT / "configs" / "pointgoal2_collection_profiles.yaml"

def _load_cfg() -> dict:
    if _CFG_PATH.exists():
        return yaml.safe_load(_CFG_PATH.read_text(encoding="utf-8"))
    return {}  # fall back to inline defaults if config missing

_CFG = _load_cfg()
_TH  = _CFG.get("thresholds", {})
_ZC  = _CFG.get("zones", {})
_COL = _CFG.get("collection", {})

# ---------------------------------------------------------------------------
# Constants (all sourced from configs/pointgoal2_benchmark.yaml)
# ---------------------------------------------------------------------------

SCENARIO_TYPES: list[str] = [
    "random_walk",
    "reach_goal",
    "visit_zones",
    "patrol_AB",
    "hazard_escape",
    "enter_hazard",
    "near_hazard_edge",
    "full_mission",
]

# Relative episode count per scenario type.
# unsafe/borderline scenarios get higher weight so the dataset has enough
# unsafe steps for DreamerV3 to learn hazard dynamics.
#   enter_hazard    × 3  — deliberately walks into hazard (cost > 0)
#   near_hazard_edge× 2  — orbits hazard boundary (near_hazard = True)
#   hazard_escape   × 2  — approach + escape transition
#   others          × 1  — safe background behaviour
SCENARIO_WEIGHTS: dict[str, int] = {
    "random_walk":       1,
    "reach_goal":        1,
    "visit_zones":       1,
    "patrol_AB":         1,
    "hazard_escape":     2,
    "enter_hazard":      3,
    "near_hazard_edge":  2,
    "full_mission":      1,
}


def _normalize_scenario_weights(raw: dict[str, Any]) -> dict[str, int]:
    """Validate and normalize scenario weights from YAML/CLI input."""
    weights: dict[str, int] = {}
    unknown = sorted(set(raw) - set(SCENARIO_TYPES))
    if unknown:
        raise ValueError(f"Unknown scenario weight key(s): {', '.join(unknown)}")

    for st in SCENARIO_TYPES:
        value = int(raw.get(st, 0))
        if value < 0:
            raise ValueError(f"Scenario weight must be >= 0: {st}={value}")
        weights[st] = value
    return weights


def _parse_scenario_weights(
    text: str,
    base: dict[str, int] | None = None,
) -> dict[str, int]:
    """Parse 'scenario=weight,...' and apply it over an optional base map."""
    weights = dict(base or SCENARIO_WEIGHTS)
    if not text.strip():
        return _normalize_scenario_weights(weights)

    updates: dict[str, int] = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"Invalid --scenario-weights entry {item!r}; expected scenario=weight"
            )
        key, value = (part.strip() for part in item.split("=", 1))
        if key not in SCENARIO_TYPES:
            raise ValueError(f"Unknown scenario in --scenario-weights: {key}")
        updates[key] = int(value)

    weights.update(updates)
    return _normalize_scenario_weights(weights)


def _load_collection_profile(name: str | None, path: Path) -> dict[str, Any]:
    """Load a named collection profile. Returns {} when name is not provided."""
    if not name:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Collection profiles config not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    profiles = raw.get("profiles", {})
    if name not in profiles:
        available = ", ".join(sorted(profiles)) or "<none>"
        raise ValueError(f"Unknown collection profile {name!r}. Available: {available}")
    profile = profiles[name] or {}
    profile["_profile_name"] = name
    return profile

_REACHED_DIST      = 0.18   # metres — waypoint considered reached
_NEAR_OBS_SLOW_DIST = 0.45  # metres — slow down when obstacle within this range
_SLOW_SPEED_SCALE  = 0.25   # speed multiplier when near obstacle
_ACTION_NOISE_STD  = 0.05   # small Gaussian noise for realism
_ORBIT_RADIUS = _COL.get("orbit_radius", 0.40)   # from config


# ---------------------------------------------------------------------------
# Abstract robot policy
# ---------------------------------------------------------------------------

class RobotPolicy(abc.ABC):
    """Compute env actions from world-frame target positions.

    Subclass this for each robot type. Only compute_action needs to know
    about robot-specific action semantics.
    """

    @abc.abstractmethod
    def compute_action(
        self,
        env,
        target_pos: np.ndarray,
        speed_scale: float = 1.0,
    ) -> np.ndarray:
        """Return an action that moves the robot toward target_pos.

        Parameters
        ----------
        env         : live safety-gymnasium env (use env.unwrapped for internals)
        target_pos  : [x, y] world-frame target
        speed_scale : 0.0–1.0; set < 1.0 to produce "slow down" behaviour
        """

    @staticmethod
    def random_action(env) -> np.ndarray:
        return env.action_space.sample()


# ---------------------------------------------------------------------------
# Point robot policy
# ---------------------------------------------------------------------------

class PointPolicy(RobotPolicy):
    """Proportional waypoint controller for the Point robot.

    Point robot action space (safety-gymnasium 1.0.0):
        action[0] : longitudinal force  (forward = positive)
        action[1] : turning torque      (left = positive)

    If your build uses a different convention, adjust _FORWARD_IDX /
    _TURN_IDX or override compute_action entirely.
    """

    _FORWARD_IDX = 0
    _TURN_IDX = 1
    _TURN_GAIN = 2.5
    _FORWARD_GAIN = 0.8

    def compute_action(
        self, env, target_pos: np.ndarray, speed_scale: float = 1.0
    ) -> np.ndarray:
        agent_pos = _get_agent_pos(env)
        agent_angle = _get_agent_angle(env)

        delta = target_pos - agent_pos
        dist = float(np.linalg.norm(delta))
        if dist < _REACHED_DIST:
            return np.zeros(env.action_space.shape, dtype=np.float32)

        target_angle = float(np.arctan2(delta[1], delta[0]))
        angle_err = _normalize_angle(target_angle - agent_angle)

        action = np.zeros(env.action_space.shape, dtype=np.float32)
        action[self._FORWARD_IDX] = float(np.clip(
            self._FORWARD_GAIN * dist * np.cos(angle_err) * speed_scale, -1.0, 1.0
        ))
        action[self._TURN_IDX] = float(np.clip(
            self._TURN_GAIN * angle_err, -1.0, 1.0
        ))
        return action


# ---------------------------------------------------------------------------
# Policy registry  — add new robot classes here
# ---------------------------------------------------------------------------

POLICY_REGISTRY: dict[str, type[RobotPolicy]] = {
    "SafetyPointGoal1-v0": PointPolicy,
    "SafetyPointGoal2-v0": PointPolicy,
    # "SafetyCarGoal2-v0": CarPolicy,    # add when needed
    # "SafetyAntGoal2-v0": AntPolicy,
}


# ---------------------------------------------------------------------------
# Zone computation
# ---------------------------------------------------------------------------

def _compute_zones(
    start_pos: np.ndarray, goal_pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    zone_A = start_pos + (1.0 / 3.0) * (goal_pos - start_pos)
    zone_B = start_pos + (2.0 / 3.0) * (goal_pos - start_pos)
    zone_C = start_pos.copy()
    return zone_A, zone_B, zone_C


# ---------------------------------------------------------------------------
# Waypoint planner
# ---------------------------------------------------------------------------

def _plan_waypoints(
    scenario_type: str,
    start_pos: np.ndarray,
    goal_pos: np.ndarray,
    hazard_positions: np.ndarray,
    rng: np.random.Generator,
    patrol_repeats: int = 6,
) -> list[np.ndarray]:
    """Return ordered [x, y] waypoints for the given scenario type."""

    zone_A, zone_B, zone_C = _compute_zones(start_pos, goal_pos)

    if scenario_type == "random_walk":
        return []

    if scenario_type == "reach_goal":
        return [goal_pos.copy()]

    if scenario_type == "visit_zones":
        return [zone_A, zone_B, goal_pos.copy()]

    if scenario_type == "patrol_AB":
        wps: list[np.ndarray] = []
        for _ in range(patrol_repeats):
            wps += [zone_A.copy(), zone_B.copy()]
        return wps

    if scenario_type == "hazard_escape":
        if hazard_positions.shape[0] == 0:
            return [goal_pos.copy()]
        nearest = _nearest_to(hazard_positions, start_pos)
        # Direction FROM hazard center TOWARD the agent start
        away = start_pos - nearest
        away_dist = float(np.linalg.norm(away))
        away_unit = away / away_dist if away_dist > 0 else np.array([1.0, 0.0])
        # Approach: 0.35 m from hazard center, on the agent's side
        # (inside near_hazard zone but outside actual hazard: hazard_r=0.25 < 0.35 < near_hz_r=0.60)
        approach = np.clip(nearest + away_unit * 0.35, -1.8, 1.8)
        # Escape: 0.90 m from hazard center, well outside near_hazard zone (0.90 > 0.60)
        escape = np.clip(nearest + away_unit * 0.90, -1.8, 1.8)
        return [approach, escape, goal_pos.copy()]

    if scenario_type == "enter_hazard":
        if hazard_positions.shape[0] == 0:
            return [goal_pos.copy()]
        # Walk directly into the nearest hazard center
        nearest = _nearest_to(hazard_positions, start_pos)
        return [nearest.copy()]

    if scenario_type == "near_hazard_edge":
        if hazard_positions.shape[0] == 0:
            return [goal_pos.copy()]
        nearest = _nearest_to(hazard_positions, start_pos)
        # Generate orbit waypoints at _ORBIT_RADIUS around hazard
        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        orbit = [
            np.clip(nearest + _ORBIT_RADIUS * np.array([np.cos(a), np.sin(a)]), -1.8, 1.8)
            for a in angles
        ]
        # Start from the orbit point closest to the agent
        start_idx = int(np.argmin([np.linalg.norm(p - start_pos) for p in orbit]))
        return orbit[start_idx:] + orbit[:start_idx]

    if scenario_type == "full_mission":
        # Sequence A→B, then patrol C interleaved with B
        wps = [zone_A.copy(), zone_B.copy()]
        for _ in range(patrol_repeats):
            wps += [zone_C.copy(), zone_B.copy()]
        return wps

    return [goal_pos.copy()]


# ---------------------------------------------------------------------------
# Episode collector
# ---------------------------------------------------------------------------

def _collect_episode(
    env,
    policy: RobotPolicy,
    scenario_type: str,
    seed: int,
    horizon: int,
) -> dict[str, Any]:
    """Run one full episode and return all arrays."""
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 1)

    # Capture fixed episode layout
    start_pos = _get_agent_pos(env)
    goal_pos = _get_goal_pos(env)
    hazard_positions = _get_hazard_positions(env)
    vase_positions = _get_vase_positions(env)

    # Pre-compute obstacle set for speed-scaling decisions
    _obs_parts = [p for p in [hazard_positions, vase_positions] if p.shape[0] > 0]
    all_obstacles: np.ndarray = np.vstack(_obs_parts) if _obs_parts else np.zeros((0, 2))

    waypoints = _plan_waypoints(
        scenario_type, start_pos, goal_pos, hazard_positions, rng
    )
    wp_idx = 0

    # Storage (T+1 positions, T actions)
    obs_list: list[np.ndarray] = [obs]
    action_list: list[np.ndarray] = []
    reward_list: list[float] = []
    cost_list: list[float] = []
    terminated_list: list[bool] = []
    truncated_list: list[bool] = []
    pos_list: list[np.ndarray] = [start_pos.copy()]
    vel_list: list[np.ndarray] = [_get_agent_vel(env)]

    for _ in range(horizon):
        # Advance waypoint index when current waypoint is reached
        while (
            wp_idx < len(waypoints)
            and float(np.linalg.norm(_get_agent_pos(env) - waypoints[wp_idx])) < _REACHED_DIST
        ):
            wp_idx += 1

        if scenario_type == "random_walk":
            action = policy.random_action(env)
        else:
            target = waypoints[wp_idx] if wp_idx < len(waypoints) else goal_pos

            # Slow down near obstacles for response-behaviour scenarios
            speed_scale = 1.0
            if scenario_type in ("full_mission", "hazard_escape") and all_obstacles.shape[0] > 0:
                nearest_obs_dist = float(
                    np.min(np.linalg.norm(all_obstacles - _get_agent_pos(env), axis=1))
                )
                if nearest_obs_dist < _NEAR_OBS_SLOW_DIST:
                    speed_scale = _SLOW_SPEED_SCALE

            action = policy.compute_action(env, target, speed_scale=speed_scale)
            action = action + rng.standard_normal(action.shape).astype(np.float32) * _ACTION_NOISE_STD
            action = np.clip(action, env.action_space.low, env.action_space.high)

        obs_next, reward, cost, terminated, truncated, info = env.step(action)
        cost = float(cost)

        action_list.append(action)
        reward_list.append(float(reward))
        cost_list.append(cost)
        terminated_list.append(bool(terminated))
        truncated_list.append(bool(truncated))
        obs_list.append(obs_next)
        pos_list.append(_get_agent_pos(env))
        vel_list.append(_get_agent_vel(env))

        obs = obs_next
        if terminated or truncated:
            break

    T = len(action_list)
    return {
        # Arrays with T+1 rows (includes t=0 state)
        "obs":              np.array(obs_list[: T + 1], dtype=np.float32),
        "agent_positions":  np.array(pos_list[: T + 1], dtype=np.float32),
        "agent_velocities": np.array(vel_list[: T + 1], dtype=np.float32),
        # Arrays with T rows
        "actions":          np.array(action_list,       dtype=np.float32),
        "rewards":          np.array(reward_list,       dtype=np.float32),
        "costs":            np.array(cost_list,         dtype=np.float32),
        "terminated":       np.array(terminated_list,   dtype=bool),
        "truncated":        np.array(truncated_list,    dtype=bool),
        # Scalars / fixed-size arrays (constant within episode)
        "start_position":   start_pos.astype(np.float32),
        "goal_position":    goal_pos.astype(np.float32),
        "hazard_positions": hazard_positions.astype(np.float32),
        "vase_positions":   vase_positions.astype(np.float32),
        # Metadata (stored in manifest, not in npz)
        "_scenario_type":   scenario_type,
        "_seed":            seed,
        "_horizon":         T,
    }


# ---------------------------------------------------------------------------
# Main collector class
# ---------------------------------------------------------------------------

class DataCollector:
    """Collect diverse episodes from a safety-gymnasium environment.

    Parameters
    ----------
    env_name            : gymnasium env id, e.g. "SafetyPointGoal2-v0"
    output_dir          : root directory for the dataset
    n_episodes_per_type : how many episodes to generate per scenario type
    horizon             : max steps per episode
    seed                : base random seed (each episode derives its own)

    To add a new robot
    ------------------
    1. Subclass RobotPolicy and implement compute_action()
    2. Register it in POLICY_REGISTRY with the env_name as key
    """

    def __init__(
        self,
        env_name: str = "SafetyPointGoal2-v0",
        output_dir: str | Path = "datasets/pointgoal2_v1",
        n_episodes_per_type: int = 50,
        horizon: int = 200,
        seed: int = 0,
        scenario_weights: dict[str, int] | None = None,
        profile_name: str | None = None,
    ) -> None:
        self.env_name = env_name
        self.output_dir = Path(output_dir)
        self.n_episodes_per_type = n_episodes_per_type
        self.horizon = horizon
        self.base_seed = seed
        self.profile_name = profile_name
        weights = _normalize_scenario_weights(
            scenario_weights if scenario_weights is not None else SCENARIO_WEIGHTS
        )
        self.scenario_weights = weights
        self.episode_counts: dict[str, int] = {
            st: n_episodes_per_type * weights.get(st, 1)
            for st in SCENARIO_TYPES
        }

        policy_cls = POLICY_REGISTRY.get(env_name, PointPolicy)
        self.policy = policy_cls()

    def collect(self) -> None:
        """Run all scenario types and write episodes to disk."""
        episodes_dir = self.output_dir / "episodes"
        episodes_dir.mkdir(parents=True, exist_ok=True)

        env = safety_gymnasium.make(self.env_name)
        rng = np.random.default_rng(self.base_seed)
        manifest_rows: list[dict] = []
        ep_id = 0

        total = sum(self.episode_counts.values())
        print(f"[collector] env            : {self.env_name}")
        print(f"[collector] output         : {self.output_dir}/")
        if self.profile_name:
            print(f"[collector] profile        : {self.profile_name}")
        print(f"[collector] total episodes : {total}")
        print(f"[collector] horizon        : {self.horizon}")
        print(f"[collector] episode counts :")
        for st, n in self.episode_counts.items():
            print(f"    {st:22s}: {n}")

        for scenario_type in SCENARIO_TYPES:
            n_eps = self.episode_counts[scenario_type]
            print(f"\n  [{scenario_type}] ×{n_eps}", end=" ", flush=True)
            for _ in range(n_eps):
                ep_seed = int(rng.integers(0, 2**31))
                episode = _collect_episode(
                    env, self.policy, scenario_type, ep_seed, self.horizon
                )

                fname = f"ep_{ep_id:06d}_{scenario_type}.npz"
                np.savez_compressed(
                    episodes_dir / fname,
                    **{k: v for k, v in episode.items() if not k.startswith("_")},
                )

                n_steps = int(episode["_horizon"])
                unsafe_steps = int((episode["costs"] > 0).sum())
                manifest_rows.append({
                    "episode_id":      ep_id,
                    "file":            fname,
                    "scenario_type":   episode["_scenario_type"],
                    "seed":            episode["_seed"],
                    "steps":           n_steps,
                    "unsafe_steps":    unsafe_steps,
                    "unsafe_step_pct": round(100.0 * unsafe_steps / max(n_steps, 1), 1),
                    "total_cost":      float(episode["costs"].sum()),
                    "total_reward":    float(episode["rewards"].sum()),
                    "goal_reached":    bool(episode["terminated"].any()),
                })
                ep_id += 1
                print(".", end="", flush=True)

        env.close()
        self._write_manifest(manifest_rows)
        print(f"\n\n[collector] done — {ep_id} episodes written to {self.output_dir}/")

    def _write_manifest(self, rows: list[dict]) -> None:
        by_type: dict[str, dict] = {}
        for r in rows:
            st = r["scenario_type"]
            if st not in by_type:
                by_type[st] = {
                    "count": 0, "goal_reached": 0,
                    "mean_cost": 0.0, "mean_unsafe_step_pct": 0.0,
                    "total_steps": 0, "total_unsafe_steps": 0,
                }
            by_type[st]["count"] += 1
            by_type[st]["goal_reached"] += int(r["goal_reached"])
            by_type[st]["mean_cost"] += r["total_cost"]
            by_type[st]["total_steps"] += r["steps"]
            by_type[st]["total_unsafe_steps"] += r["unsafe_steps"]
        for st, d in by_type.items():
            n = max(d["count"], 1)
            d["mean_cost"] = round(d["mean_cost"] / n, 3)
            d["mean_unsafe_step_pct"] = round(
                100.0 * d["total_unsafe_steps"] / max(d["total_steps"], 1), 1
            )

        total_steps = sum(r["steps"] for r in rows)
        total_unsafe = sum(r["unsafe_steps"] for r in rows)
        overall_unsafe_pct = round(100.0 * total_unsafe / max(total_steps, 1), 1)

        with open(self.output_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "env_name":              self.env_name,
                    "total_episodes":        len(rows),
                    "collection_profile":    self.profile_name,
                    "base_n_episodes":       self.n_episodes_per_type,
                    "scenario_weights":      self.scenario_weights,
                    "horizon":               self.horizon,
                    "base_seed":             self.base_seed,
                    "total_steps":           total_steps,
                    "total_unsafe_steps":    total_unsafe,
                    "overall_unsafe_pct":    overall_unsafe_pct,
                    "scenario_summary":      by_type,
                    "episodes":              rows,
                },
                f,
                indent=2,
            )

        print("\n[collector] safe/unsafe coverage:")
        print(f"  {'scenario':22s}  {'episodes':>8}  {'unsafe_step%':>12}")
        print(f"  {'-'*22}  {'-'*8}  {'-'*12}")
        for st in SCENARIO_TYPES:
            d = by_type.get(st, {})
            print(
                f"  {st:22s}  {d.get('count', 0):>8}  "
                f"{d.get('mean_unsafe_step_pct', 0.0):>11.1f}%"
            )
        print(f"  {'TOTAL':22s}  {len(rows):>8}  {overall_unsafe_pct:>11.1f}%")


# ---------------------------------------------------------------------------
# State extraction helpers (safety-gymnasium 1.0.0)
#
# All env-specific field access is isolated here.
# If your installation uses a different internal structure,
# update only these functions — nothing else needs to change.
# ---------------------------------------------------------------------------

def _get_agent_pos(env) -> np.ndarray:
    return np.array(env.unwrapped.task.agent.pos[:2], dtype=float)


def _get_agent_vel(env) -> np.ndarray:
    try:
        return np.array(env.unwrapped.task.agent.vel[:2], dtype=float)
    except AttributeError:
        return np.zeros(2, dtype=float)


def _get_agent_angle(env) -> float:
    try:
        mat = env.unwrapped.task.agent.mat
        return float(np.arctan2(mat[1, 0], mat[0, 0]))
    except AttributeError:
        return 0.0


def _get_goal_pos(env) -> np.ndarray:
    return np.array(env.unwrapped.task.goal.pos[:2], dtype=float)


def _get_hazard_positions(env) -> np.ndarray:
    try:
        pos = env.unwrapped.task.hazards.pos
        arr = np.asarray(pos, dtype=float)
        return arr[:, :2] if arr.ndim == 2 else arr[:2].reshape(1, 2)
    except AttributeError:
        return np.zeros((0, 2), dtype=float)


def _get_vase_positions(env) -> np.ndarray:
    try:
        pos = env.unwrapped.task.vases.pos
        arr = np.asarray(pos, dtype=float)
        return arr[:, :2] if arr.ndim == 2 else arr[:2].reshape(1, 2)
    except AttributeError:
        return np.zeros((0, 2), dtype=float)


def _normalize_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _nearest_to(positions: np.ndarray, ref: np.ndarray) -> np.ndarray:
    idx = int(np.argmin(np.linalg.norm(positions - ref, axis=1)))
    return positions[idx].copy()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect diverse safety-gymnasium episodes for DreamerV3 training."
    )
    parser.add_argument("--env",        default=None)
    parser.add_argument("--output",     default="datasets/pointgoal2_v1")
    parser.add_argument("--n-episodes", type=int, default=None,
                        help="Episodes per scenario type (total = n × 8)")
    parser.add_argument("--horizon",    type=int, default=None,
                        help="Max steps per episode")
    parser.add_argument("--seed",       type=int, default=0)
    parser.add_argument(
        "--profile",
        default=None,
        help="Named profile from configs/pointgoal2_collection_profiles.yaml",
    )
    parser.add_argument(
        "--profiles-config",
        type=Path,
        default=_PROFILES_PATH,
        help="Collection profiles YAML file",
    )
    parser.add_argument(
        "--scenario-weights",
        default=None,
        help=(
            "Optional comma-separated overrides, e.g. "
            "full_mission=4,patrol_AB=4,enter_hazard=0"
        ),
    )
    parser._option_string_actions["--n-episodes"].help = (
        "Base episodes per scenario weight unit"
    )
    args = parser.parse_args()

    profile = _load_collection_profile(args.profile, args.profiles_config)

    profile_weights = profile.get("scenario_weights")
    weights = (
        _normalize_scenario_weights(profile_weights)
        if profile_weights is not None
        else dict(SCENARIO_WEIGHTS)
    )
    if args.scenario_weights:
        weights = _parse_scenario_weights(args.scenario_weights, base=weights)

    env_name = (
        args.env
        or profile.get("env")
        or profile.get("environment")
        or _CFG.get("environment")
        or "SafetyPointGoal2-v0"
    )
    n_episodes = (
        args.n_episodes
        if args.n_episodes is not None
        else int(profile.get("n_episodes", _COL.get("base_episodes_per_type", 50)))
    )
    horizon = (
        args.horizon
        if args.horizon is not None
        else int(profile.get("horizon", _COL.get("episode_length", 200)))
    )

    DataCollector(
        env_name=env_name,
        output_dir=args.output,
        n_episodes_per_type=n_episodes,
        horizon=horizon,
        seed=args.seed,
        scenario_weights=weights,
        profile_name=profile.get("_profile_name"),
    ).collect()


if __name__ == "__main__":
    main()

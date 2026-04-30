"""Dataset loading for collected SafetyPointGoal2 episodes.

This module is deliberately model-agnostic. It exposes collected `.npz`
episodes as typed Python objects that any world-model trainer can consume.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EpisodeIndex:
    """Lightweight metadata for one collected episode."""

    dataset_name: str
    dataset_dir: Path
    episode_id: int
    file: Path
    scenario_type: str
    steps: int
    unsafe_steps: int
    unsafe_step_pct: float
    total_cost: float
    total_reward: float
    goal_reached: bool

    @property
    def has_unsafe(self) -> bool:
        return self.unsafe_steps > 0


@dataclass
class Episode:
    """In-memory episode arrays loaded from one `.npz` file."""

    index: EpisodeIndex
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    costs: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    agent_positions: np.ndarray | None = None
    agent_velocities: np.ndarray | None = None

    @property
    def steps(self) -> int:
        return int(self.actions.shape[0])

    def discount(self) -> np.ndarray:
        done = np.logical_or(self.terminated, self.truncated)
        return (~done).astype(np.float32)


@dataclass
class DatasetSummary:
    total_episodes: int
    total_steps: int
    total_unsafe_steps: int
    overall_unsafe_pct: float
    scenario_counts: dict[str, int]
    scenario_unsafe_pct: dict[str, float]


class TrainingDataset:
    """Lazy loader for one collected dataset directory."""

    def __init__(self, path: str | Path, name: str | None = None) -> None:
        self.path = Path(path)
        self.name = name or self.path.name
        self.episodes_dir = self.path / "episodes"
        self.manifest_path = self.path / "manifest.json"

        if not self.episodes_dir.exists():
            raise FileNotFoundError(f"Missing episodes directory: {self.episodes_dir}")

        self.manifest = self._load_manifest()
        self.episodes = self._build_index()

    def _load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _build_index(self) -> list[EpisodeIndex]:
        manifest_rows = self.manifest.get("episodes")
        if manifest_rows:
            rows = manifest_rows
        else:
            rows = []
            for i, path in enumerate(sorted(self.episodes_dir.glob("ep_*.npz"))):
                scenario = _scenario_from_filename(path)
                rows.append({
                    "episode_id": i,
                    "file": path.name,
                    "scenario_type": scenario,
                    "steps": _npz_steps(path),
                    "unsafe_steps": 0,
                    "unsafe_step_pct": 0.0,
                    "total_cost": 0.0,
                    "total_reward": 0.0,
                    "goal_reached": False,
                })

        episodes: list[EpisodeIndex] = []
        for row in rows:
            file_path = self.episodes_dir / row["file"]
            if not file_path.exists():
                continue
            steps = int(row.get("steps", 0))
            unsafe_steps = int(row.get("unsafe_steps", 0))
            unsafe_pct = float(row.get(
                "unsafe_step_pct",
                100.0 * unsafe_steps / max(steps, 1),
            ))
            episodes.append(EpisodeIndex(
                dataset_name=self.name,
                dataset_dir=self.path,
                episode_id=int(row.get("episode_id", len(episodes))),
                file=file_path,
                scenario_type=str(row.get("scenario_type", _scenario_from_filename(file_path))),
                steps=steps,
                unsafe_steps=unsafe_steps,
                unsafe_step_pct=unsafe_pct,
                total_cost=float(row.get("total_cost", 0.0)),
                total_reward=float(row.get("total_reward", 0.0)),
                goal_reached=bool(row.get("goal_reached", False)),
            ))
        return episodes

    def load_episode(self, index: int | EpisodeIndex) -> Episode:
        meta = self.episodes[index] if isinstance(index, int) else index
        raw = np.load(meta.file, allow_pickle=False)

        return Episode(
            index=meta,
            obs=raw["obs"].astype(np.float32),
            actions=raw["actions"].astype(np.float32),
            rewards=raw["rewards"].astype(np.float32),
            costs=raw["costs"].astype(np.float32),
            terminated=raw["terminated"].astype(bool),
            truncated=raw["truncated"].astype(bool),
            agent_positions=_optional_array(raw, "agent_positions"),
            agent_velocities=_optional_array(raw, "agent_velocities"),
        )

    def summary(self) -> DatasetSummary:
        total_episodes = len(self.episodes)
        total_steps = sum(e.steps for e in self.episodes)
        total_unsafe = sum(e.unsafe_steps for e in self.episodes)
        scenario_counts: dict[str, int] = {}
        scenario_steps: dict[str, int] = {}
        scenario_unsafe: dict[str, int] = {}

        for ep in self.episodes:
            st = ep.scenario_type
            scenario_counts[st] = scenario_counts.get(st, 0) + 1
            scenario_steps[st] = scenario_steps.get(st, 0) + ep.steps
            scenario_unsafe[st] = scenario_unsafe.get(st, 0) + ep.unsafe_steps

        scenario_unsafe_pct = {
            st: round(100.0 * scenario_unsafe.get(st, 0) / max(steps, 1), 1)
            for st, steps in scenario_steps.items()
        }
        return DatasetSummary(
            total_episodes=total_episodes,
            total_steps=total_steps,
            total_unsafe_steps=total_unsafe,
            overall_unsafe_pct=round(100.0 * total_unsafe / max(total_steps, 1), 1),
            scenario_counts=scenario_counts,
            scenario_unsafe_pct=scenario_unsafe_pct,
        )


def _optional_array(raw: Any, key: str) -> np.ndarray | None:
    if key not in raw.files:
        return None
    return raw[key].astype(np.float32)


def _scenario_from_filename(path: Path) -> str:
    parts = path.stem.split("_", 2)
    return parts[2] if len(parts) >= 3 else "unknown"


def _npz_steps(path: Path) -> int:
    raw = np.load(path, allow_pickle=False)
    return int(raw["actions"].shape[0])

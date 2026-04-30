"""Training mix configuration loader."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DatasetSource:
    name: str
    path: Path
    weight: float = 1.0


@dataclass(frozen=True)
class SamplingConfig:
    unsafe_episode_boost: float = 1.0
    scenario_weights: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainingConfig:
    run_name: str
    model_name: str
    checkpoint_dir: Path
    datasets: list[DatasetSource]
    batch_size: int
    sequence_length: int
    seed: int
    sampling: SamplingConfig
    trainer: dict[str, Any] = field(default_factory=dict)


def load_training_config(path: str | Path) -> TrainingConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    data = raw.get("data", {})
    model = raw.get("model", {})
    sampling = raw.get("sampling", {})

    datasets = [
        DatasetSource(
            name=str(item.get("name") or Path(item["path"]).name),
            path=Path(item["path"]),
            weight=float(item.get("weight", 1.0)),
        )
        for item in data.get("datasets", [])
    ]
    if not datasets:
        raise ValueError(f"No datasets configured in {path}")

    return TrainingConfig(
        run_name=str(raw.get("run_name", path.stem)),
        model_name=str(model.get("name", "dreamerv3")),
        checkpoint_dir=Path(model.get("checkpoint_dir", "checkpoints/world_model")),
        datasets=datasets,
        batch_size=int(data.get("batch_size", 16)),
        sequence_length=int(data.get("sequence_length", 50)),
        seed=int(data.get("seed", 0)),
        sampling=SamplingConfig(
            unsafe_episode_boost=float(sampling.get("unsafe_episode_boost", 1.0)),
            scenario_weights={
                str(k): float(v)
                for k, v in (sampling.get("scenario_weights", {}) or {}).items()
            },
        ),
        trainer=dict(raw.get("trainer", {})),
    )

"""Trainer backend registry."""
from __future__ import annotations

from sw_bench_mini.training.base_trainer import BaseTrainer
from sw_bench_mini.training.dreamerv3_trainer import DreamerV3Trainer


TRAINER_REGISTRY: dict[str, type[BaseTrainer]] = {
    "dreamerv3": DreamerV3Trainer,
}


def get_trainer_class(name: str) -> type[BaseTrainer]:
    try:
        return TRAINER_REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(TRAINER_REGISTRY))
        raise KeyError(f"Unknown trainer backend {name!r}. Available: {available}")

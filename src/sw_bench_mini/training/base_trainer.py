"""Common interface for world-model training backends."""
from __future__ import annotations

import abc

from sw_bench_mini.training.mix_config import TrainingConfig
from sw_bench_mini.training.sampler import SequenceSampler


class BaseTrainer(abc.ABC):
    """Base class for concrete model trainers."""

    def __init__(self, config: TrainingConfig, sampler: SequenceSampler) -> None:
        self.config = config
        self.sampler = sampler

    @abc.abstractmethod
    def train(self) -> None:
        """Run training and save checkpoints."""

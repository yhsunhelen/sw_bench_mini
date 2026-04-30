"""Sequence sampler for model-agnostic world-model training batches."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sw_bench_mini.training.dataset import Episode, EpisodeIndex, TrainingDataset


@dataclass
class SequenceBatch:
    """Batch of fixed-length transition sequences.

    `obs` has one extra time index because each transition sequence of length L
    needs L+1 observations.
    """

    obs: np.ndarray          # [B, L+1, obs_dim]
    actions: np.ndarray      # [B, L, action_dim]
    rewards: np.ndarray      # [B, L]
    costs: np.ndarray        # [B, L]
    discounts: np.ndarray    # [B, L]
    metadata: list[dict[str, Any]]


class SequenceSampler:
    """Sample fixed-length sequences across one or more datasets."""

    def __init__(
        self,
        datasets: list[TrainingDataset],
        dataset_weights: list[float] | None = None,
        sequence_length: int = 50,
        unsafe_episode_boost: float = 1.0,
        scenario_weights: dict[str, float] | None = None,
        seed: int = 0,
    ) -> None:
        if not datasets:
            raise ValueError("SequenceSampler requires at least one dataset")
        if sequence_length <= 0:
            raise ValueError("sequence_length must be > 0")

        self.datasets = datasets
        self.sequence_length = sequence_length
        self.unsafe_episode_boost = max(float(unsafe_episode_boost), 0.0)
        self.scenario_weights = scenario_weights or {}
        self.rng = np.random.default_rng(seed)

        raw_dataset_weights = dataset_weights or [1.0] * len(datasets)
        if len(raw_dataset_weights) != len(datasets):
            raise ValueError("dataset_weights must match datasets length")
        self.dataset_probs = _normalize(np.asarray(raw_dataset_weights, dtype=float))
        self.episode_probs = [self._episode_probs(ds) for ds in datasets]

    def _episode_probs(self, dataset: TrainingDataset) -> np.ndarray:
        weights = []
        for ep in dataset.episodes:
            weight = self.scenario_weights.get(ep.scenario_type, 1.0)
            if ep.has_unsafe:
                weight *= self.unsafe_episode_boost
            if ep.steps < self.sequence_length:
                weight = 0.0
            weights.append(weight)
        arr = np.asarray(weights, dtype=float)
        if arr.sum() <= 0:
            raise ValueError(
                f"No sampleable episodes in {dataset.path}; "
                f"need steps >= sequence_length={self.sequence_length}"
            )
        return _normalize(arr)

    def sample_batch(self, batch_size: int) -> SequenceBatch:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        obs_list: list[np.ndarray] = []
        action_list: list[np.ndarray] = []
        reward_list: list[np.ndarray] = []
        cost_list: list[np.ndarray] = []
        discount_list: list[np.ndarray] = []
        metadata: list[dict[str, Any]] = []

        for _ in range(batch_size):
            dataset_idx = int(self.rng.choice(len(self.datasets), p=self.dataset_probs))
            dataset = self.datasets[dataset_idx]
            episode_idx = int(self.rng.choice(len(dataset.episodes), p=self.episode_probs[dataset_idx]))
            episode = dataset.load_episode(episode_idx)
            start = self._sample_start(episode)
            end = start + self.sequence_length

            obs_list.append(episode.obs[start:end + 1])
            action_list.append(episode.actions[start:end])
            reward_list.append(episode.rewards[start:end])
            cost_list.append(episode.costs[start:end])
            discount_list.append(episode.discount()[start:end])
            metadata.append(_metadata_row(episode.index, start, end))

        return SequenceBatch(
            obs=np.stack(obs_list).astype(np.float32),
            actions=np.stack(action_list).astype(np.float32),
            rewards=np.stack(reward_list).astype(np.float32),
            costs=np.stack(cost_list).astype(np.float32),
            discounts=np.stack(discount_list).astype(np.float32),
            metadata=metadata,
        )

    def _sample_start(self, episode: Episode) -> int:
        max_start = episode.steps - self.sequence_length
        return int(self.rng.integers(0, max_start + 1))


def _metadata_row(index: EpisodeIndex, start: int, end: int) -> dict[str, Any]:
    return {
        "dataset": index.dataset_name,
        "episode_id": index.episode_id,
        "file": index.file.name,
        "path": str(index.file),
        "dataset_dir": str(index.dataset_dir),
        "scenario_type": index.scenario_type,
        "start": start,
        "end": end,
        "unsafe_step_pct": index.unsafe_step_pct,
    }


def _normalize(weights: np.ndarray) -> np.ndarray:
    if np.any(weights < 0):
        raise ValueError("weights must be non-negative")
    total = float(weights.sum())
    if total <= 0:
        raise ValueError("at least one weight must be positive")
    return weights / total

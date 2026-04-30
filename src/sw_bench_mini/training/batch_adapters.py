"""Adapters from SW-Bench-Mini batches to backend-specific batch dicts."""
from __future__ import annotations

from typing import Any

import numpy as np

from sw_bench_mini.training.sampler import SequenceBatch


def sequence_batch_to_dreamerv3(batch: SequenceBatch) -> dict[str, Any]:
    """Convert a `SequenceBatch` to the NM512 dreamerv3-torch data format.

    The external world model expects one observation per transition, not the
    final next observation, so `obs[:, :-1]` is used. We keep the true vector
    observation under `obs`. A tiny dummy `image` key is included because the
    external implementation's preprocess function unconditionally normalizes
    `image`; the backend config ignores it via `cnn_keys: '$^'`.
    """
    obs = batch.obs[:, :-1].astype(np.float32)
    batch_size, length, _ = obs.shape

    is_first = np.zeros((batch_size, length), dtype=bool)
    is_first[:, 0] = True
    is_terminal = batch.discounts <= 0.0
    is_last = np.zeros((batch_size, length), dtype=bool)
    is_last[:, -1] = True

    return {
        "obs": obs,
        "image": np.zeros((batch_size, length, 1, 1, 1), dtype=np.float32),
        "action": batch.actions.astype(np.float32),
        "reward": batch.rewards.astype(np.float32),
        "discount": batch.discounts.astype(np.float32),
        "is_first": is_first,
        "is_last": is_last,
        "is_terminal": is_terminal,
        # Cost is passed through for downstream extensions. The external
        # DreamerV3 heads ignore it unless a cost head is added later.
        "cost": batch.costs.astype(np.float32),
    }

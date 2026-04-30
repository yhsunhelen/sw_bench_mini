"""Placeholder adapter for DreamerV3. Not yet implemented."""
from __future__ import annotations

import numpy as np

from sw_bench_mini.world_models.base import BaseWorldModelAdapter


class DreamerV3Adapter(BaseWorldModelAdapter):
    """
    Wraps a trained DreamerV3 checkpoint.

    Not yet integrated – every method raises NotImplementedError.
    Implement this adapter once the DreamerV3 checkpoint and inference
    code are available.
    """

    def reset(self, seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
        raise NotImplementedError("DreamerV3Adapter is not yet integrated.")

    def step(
        self, latent_state: np.ndarray, action: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        raise NotImplementedError("DreamerV3Adapter is not yet integrated.")

"""Export rollout data and proposition traces to standardised output files."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import yaml

from sw_bench_mini.core.data_types import PropositionTrace, RolloutRecord, TemporalSpec


def export_rollouts_npz(records: list[RolloutRecord], out_path: Path) -> None:
    """
    Save rollout arrays to a numpy ``.npz`` archive.

    Stored arrays
    -------------
    latent_states : float32  [N, T+1, latent_dim]
    actions       : float32  [N, T,   action_dim]
    observations  : float32  [N, T+1, obs_dim]
    env_states    : object   [N, T+1]  pickled env-state dicts
    rollout_ids   : str      [N]

    The ``.npz`` must be loaded with ``np.load(..., allow_pickle=True)``
    because of the object-dtype ``env_states`` array.
    """
    n = len(records)
    t_plus_1 = records[0].latent_states.shape[0]

    env_states_arr = np.empty((n, t_plus_1), dtype=object)
    for i, record in enumerate(records):
        for t, es in enumerate(record.env_states):
            env_states_arr[i, t] = es

    np.savez(
        out_path,
        latent_states=np.stack([r.latent_states for r in records]),
        actions=np.stack([r.actions for r in records]),
        observations=np.stack([r.observations for r in records]),
        env_states=env_states_arr,
        rollout_ids=np.array([r.rollout_id for r in records]),
    )


def export_proposition_traces(
    traces: list[PropositionTrace], out_path: Path
) -> None:
    """Write proposition traces as JSON Lines (one ``PropositionTrace`` per line)."""
    with open(out_path, "w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(dataclasses.asdict(t), ensure_ascii=False) + "\n")


def export_specs_used(specs: list[TemporalSpec], out_path: Path) -> None:
    """Write the exact ``TemporalSpec`` definitions used in this run as YAML."""
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump(
            [dataclasses.asdict(s) for s in specs],
            f,
            allow_unicode=True,
            sort_keys=False,
        )


def export_manifest(manifest: dict, out_path: Path) -> None:
    """Write the benchmark run manifest YAML."""
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump(manifest, f, allow_unicode=True, sort_keys=False)


def export_environment_metadata(metadata: dict, out_path: Path) -> None:
    """Write environment metadata YAML."""
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump(metadata, f, allow_unicode=True, sort_keys=False)

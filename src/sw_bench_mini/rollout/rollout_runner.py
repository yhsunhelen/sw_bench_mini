"""Generate rollouts and proposition traces from a world model adapter."""
from __future__ import annotations

import numpy as np

from sw_bench_mini.core.data_types import PropositionTrace, RolloutRecord, TemporalSpec
from sw_bench_mini.world_models.base import BaseWorldModelAdapter


# ---------------------------------------------------------------------------
# Per-environment proposition evaluator registry.
# Add a new entry here when a new environment spec file is introduced.
# The evaluator signature is: (env_state: dict, thresholds: dict) -> dict[str, bool]
# ---------------------------------------------------------------------------

def _get_evaluator(environment: str):
    if environment == "SafetyPointGoal2-v0":
        from sw_bench_mini.propositions import pointgoal2_propositions  # lazy to avoid cycles
        return pointgoal2_propositions.evaluate
    raise ValueError(
        f"No proposition evaluator registered for environment: {environment!r}. "
        "Register one in rollout_runner._get_evaluator()."
    )


# ---------------------------------------------------------------------------
# Rollout generation
# ---------------------------------------------------------------------------

def run_rollouts(
    adapter: BaseWorldModelAdapter,
    action_bounds: dict,
    num_rollouts: int,
    horizon: int,
    seed: int,
) -> list[RolloutRecord]:
    """
    Run *num_rollouts* independent rollouts and return them as a list.

    Each rollout gets its own sub-seed derived deterministically from
    *seed*, so the full collection is reproducible from benchmark_main.yaml's
    ``rollout.seed`` value.

    Parameters
    ----------
    adapter       : BaseWorldModelAdapter
    action_bounds : {"low": float, "high": float, "shape": tuple}
    num_rollouts  : int
    horizon       : int  steps T per rollout
    seed          : int  top-level seed from benchmark config

    Returns
    -------
    list[RolloutRecord]  each with shapes:
        latent_states [T+1, latent_dim]
        actions       [T,   action_dim]
        observations  [T+1, obs_dim]
        env_states    list of T+1 dicts
    """
    rng = np.random.default_rng(seed)
    records: list[RolloutRecord] = []

    for i in range(num_rollouts):
        rollout_seed = int(rng.integers(0, 2**31))
        record = adapter.rollout(
            rollout_id=f"r{i:04d}",
            action_bounds=action_bounds,
            horizon=horizon,
            seed=rollout_seed,
        )
        records.append(record)

    return records


# ---------------------------------------------------------------------------
# Proposition trace extraction
# ---------------------------------------------------------------------------

def build_proposition_traces(
    records: list[RolloutRecord],
    enabled_specs: list[TemporalSpec],
    thresholds_by_env: dict[str, dict],
) -> list[PropositionTrace]:
    """
    Extract boolean AP traces for every (rollout × spec) pair.

    For each rollout, each enabled spec, and each time step t ∈ [0, T],
    evaluate the atomic propositions defined for that spec's environment.
    Each trace therefore has T+1 steps (matching the T+1 env_states).

    Parameters
    ----------
    records          : list[RolloutRecord]
    enabled_specs    : list[TemporalSpec]
    thresholds_by_env: mapping from environment name to its thresholds dict
                       (loaded from the corresponding spec YAML file)

    Returns
    -------
    list[PropositionTrace]  length = len(records) × len(enabled_specs)

    Raises
    ------
    ValueError  if a spec's environment has no registered evaluator
    KeyError    if a spec's environment is absent from *thresholds_by_env*
    """
    traces: list[PropositionTrace] = []

    for record in records:
        horizon = record.latent_states.shape[0] - 1  # [T+1, D] → T

        for spec in enabled_specs:
            evaluator = _get_evaluator(spec.environment)
            thresholds = thresholds_by_env[spec.environment]

            trace_steps: list[dict[str, bool]] = [
                evaluator(env_state, thresholds)
                for env_state in record.env_states
            ]

            traces.append(
                PropositionTrace(
                    rollout_id=record.rollout_id,
                    spec_id=spec.id,
                    environment=spec.environment,
                    level=spec.level,
                    horizon=horizon,
                    atomic_propositions=spec.propositions,
                    trace=trace_steps,
                )
            )

    return traces

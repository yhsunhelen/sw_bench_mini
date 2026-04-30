"""Shared dataclasses and type aliases for the benchmark."""
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Atomic proposition
# ---------------------------------------------------------------------------

@dataclass
class AtomicProposition:
    name: str
    type: str
    source: str
    definition: str


# ---------------------------------------------------------------------------
# Temporal specification
# ---------------------------------------------------------------------------

@dataclass
class TemporalSpec:
    id: str
    name: str
    environment: str
    level: str
    category: str
    natural_language: str
    propositions: list[str]
    ltl: str | None = None
    bounded_stl: str | None = None
    preferred_logic: str = "LTL"
    params: dict[str, Any] = field(default_factory=dict)


# Backward-compat alias used by routing, rollout, and CLI modules.
SpecDefinition = TemporalSpec


# ---------------------------------------------------------------------------
# Spec registry
# ---------------------------------------------------------------------------

@dataclass
class SpecRegistry:
    """All specs and propositions loaded from one or more spec YAML files."""

    specs: list[TemporalSpec]
    # Maps environment name → propositions declared in that environment's spec file.
    propositions_by_env: dict[str, list[AtomicProposition]]
    _index: dict[str, TemporalSpec] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        self._index = {s.id: s for s in self.specs}

    def get_spec(self, spec_id: str) -> TemporalSpec:
        try:
            return self._index[spec_id]
        except KeyError:
            raise KeyError(f"Spec '{spec_id}' not in registry")

    def get_propositions(self, env: str) -> list[AtomicProposition]:
        return self.propositions_by_env.get(env, [])

    def contains(self, spec_id: str) -> bool:
        return spec_id in self._index

    def all_ids(self) -> list[str]:
        return list(self._index.keys())


# ---------------------------------------------------------------------------
# Benchmark config
# ---------------------------------------------------------------------------

@dataclass
class RolloutConfig:
    horizon: int
    num_rollouts: int
    action_distribution: str
    seed: int


@dataclass
class BenchmarkConfig:
    benchmark_name: str
    version: str
    spec_files: list[str]
    enabled_spec_ids: list[str]
    enabled_environments: list[str]
    rollout: RolloutConfig
    world_model_default_adapter: str
    world_model_target_adapter: str


# ---------------------------------------------------------------------------
# Runtime records (rollout pipeline)
# ---------------------------------------------------------------------------

@dataclass
class RolloutRecord:
    rollout_id: str
    latent_states: Any  # numpy array
    actions: Any
    observations: Any
    env_states: Any


@dataclass
class PropositionTrace:
    rollout_id: str
    spec_id: str
    environment: str
    level: str
    horizon: int
    atomic_propositions: list[str]
    trace: list[dict[str, bool]]


# ---------------------------------------------------------------------------
# Verifier interface
# ---------------------------------------------------------------------------

@dataclass
class VerifierResult:
    spec_id: str
    rollout_id: str
    environment: str
    level: str
    verdict: str  # SAFE | VIOLATION | INCONCLUSIVE | WARRANT | STL_MARGIN
    runtime_seconds: float
    robustness_margin: float | None = None
    net_robustness: float | None = None
    witness_rollout_id: str | None = None
    inconclusive_reason: str | None = None
    extra_info: dict[str, Any] | None = None

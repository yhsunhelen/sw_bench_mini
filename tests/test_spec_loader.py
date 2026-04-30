"""Tests for config_loader, spec_loader, and validation."""
import pytest

from sw_bench_mini.core.config_loader import load_config
from sw_bench_mini.core.data_types import (
    AtomicProposition,
    BenchmarkConfig,
    RolloutConfig,
    SpecRegistry,
    TemporalSpec,
)
from sw_bench_mini.core.spec_loader import (
    build_registry,
    load_spec_file,
    parse_atomic_propositions,
    parse_specs,
)
from sw_bench_mini.core.validation import validate_registry

CONFIG_FILE = "configs/benchmark_main.yaml"
SPEC_FILE = "specs/pointgoal2_specs.yaml"
ENV = "SafetyPointGoal2-v0"


# ---------------------------------------------------------------------------
# config_loader
# ---------------------------------------------------------------------------

class TestLoadConfig:
    def test_returns_benchmark_config(self):
        cfg = load_config(CONFIG_FILE)
        assert isinstance(cfg, BenchmarkConfig)

    def test_benchmark_name(self):
        cfg = load_config(CONFIG_FILE)
        assert cfg.benchmark_name == "SW-Bench-Mini"

    def test_version(self):
        cfg = load_config(CONFIG_FILE)
        assert cfg.version == "v0.1"

    def test_spec_files_is_list(self):
        cfg = load_config(CONFIG_FILE)
        assert isinstance(cfg.spec_files, list)
        assert len(cfg.spec_files) >= 1

    def test_enabled_spec_ids(self):
        cfg = load_config(CONFIG_FILE)
        assert set(cfg.enabled_spec_ids) == {"PG2_2", "PG2_3", "PG2_4"}

    def test_enabled_environments(self):
        cfg = load_config(CONFIG_FILE)
        assert ENV in cfg.enabled_environments

    def test_rollout_config(self):
        cfg = load_config(CONFIG_FILE)
        assert isinstance(cfg.rollout, RolloutConfig)
        assert cfg.rollout.horizon == 50
        assert cfg.rollout.num_rollouts == 100
        assert cfg.rollout.seed == 0
        assert cfg.rollout.action_distribution == "random_uniform"

    def test_world_model_adapters(self):
        cfg = load_config(CONFIG_FILE)
        assert "Random" in cfg.world_model_default_adapter
        assert "DreamerV3" in cfg.world_model_target_adapter


# ---------------------------------------------------------------------------
# spec_loader — raw parsing
# ---------------------------------------------------------------------------

class TestParseAtomicPropositions:
    def test_count(self):
        raw = load_spec_file(SPEC_FILE)
        props = parse_atomic_propositions(raw)
        assert len(props) == 5

    def test_names(self):
        raw = load_spec_file(SPEC_FILE)
        names = {p.name for p in parse_atomic_propositions(raw)}
        assert names == {"in_hazard", "near_hazard", "clear_hazard", "in_zone_A", "in_zone_B"}

    def test_fields_populated(self):
        raw = load_spec_file(SPEC_FILE)
        for p in parse_atomic_propositions(raw):
            assert p.type
            assert p.source
            assert p.definition


class TestParseSpecs:
    def test_count(self):
        raw = load_spec_file(SPEC_FILE)
        assert len(parse_specs(raw)) == 3

    def test_ids(self):
        raw = load_spec_file(SPEC_FILE)
        ids = {s.id for s in parse_specs(raw)}
        assert ids == {"PG2_2", "PG2_3", "PG2_4"}

    def test_required_fields_populated(self):
        raw = load_spec_file(SPEC_FILE)
        for s in parse_specs(raw):
            assert s.id
            assert s.name
            assert s.environment
            assert s.level
            assert s.category
            assert s.natural_language
            assert s.propositions

    def test_missing_required_field_raises(self):
        raw = {
            "atomic_propositions": [],
            "specs": [{"id": "BAD", "name": "bad"}],  # missing many required fields
        }
        with pytest.raises(ValueError, match="missing required fields"):
            parse_specs(raw)

    def test_pg2_2_formula(self):
        raw = load_spec_file(SPEC_FILE)
        spec = next(s for s in parse_specs(raw) if s.id == "PG2_2")
        assert spec.preferred_logic == "STL"
        assert spec.params.get("k") == 10
        assert "near_hazard" in spec.propositions
        assert "clear_hazard" in spec.propositions

    def test_pg2_3_category(self):
        raw = load_spec_file(SPEC_FILE)
        spec = next(s for s in parse_specs(raw) if s.id == "PG2_3")
        assert spec.category == "recurrence"
        assert spec.level == "L5"

    def test_pg2_4_level(self):
        raw = load_spec_file(SPEC_FILE)
        spec = next(s for s in parse_specs(raw) if s.id == "PG2_4")
        assert spec.level == "L6"


# ---------------------------------------------------------------------------
# spec_loader — registry
# ---------------------------------------------------------------------------

class TestBuildRegistry:
    def test_returns_spec_registry(self):
        registry = build_registry([SPEC_FILE])
        assert isinstance(registry, SpecRegistry)

    def test_all_ids(self):
        registry = build_registry([SPEC_FILE])
        assert set(registry.all_ids()) == {"PG2_2", "PG2_3", "PG2_4"}

    def test_get_spec(self):
        registry = build_registry([SPEC_FILE])
        spec = registry.get_spec("PG2_2")
        assert isinstance(spec, TemporalSpec)
        assert spec.name == "hazard_escape"

    def test_get_spec_missing_raises(self):
        registry = build_registry([SPEC_FILE])
        with pytest.raises(KeyError):
            registry.get_spec("NONEXISTENT")

    def test_contains(self):
        registry = build_registry([SPEC_FILE])
        assert registry.contains("PG2_3")
        assert not registry.contains("NONEXISTENT")

    def test_propositions_scoped_to_env(self):
        registry = build_registry([SPEC_FILE])
        props = registry.get_propositions(ENV)
        assert len(props) == 5
        names = {p.name for p in props}
        assert "in_hazard" in names

    def test_unknown_env_returns_empty(self):
        registry = build_registry([SPEC_FILE])
        assert registry.get_propositions("UnknownEnv-v0") == []

    def test_multiple_spec_files(self):
        # Loading pointgoal2 + pointbutton1 (placeholder) should not crash
        registry = build_registry([SPEC_FILE, "specs/pointbutton1_specs.yaml"])
        assert registry.contains("PG2_2")


# ---------------------------------------------------------------------------
# validation — valid cases
# ---------------------------------------------------------------------------

class TestValidateRegistryValid:
    def test_no_errors_for_real_specs(self):
        registry = build_registry([SPEC_FILE])
        errors = validate_registry(registry, ["PG2_2", "PG2_3", "PG2_4"])
        assert errors == []

    def test_subset_of_enabled_is_valid(self):
        registry = build_registry([SPEC_FILE])
        errors = validate_registry(registry, ["PG2_2"])
        assert errors == []


# ---------------------------------------------------------------------------
# Helpers for error-case tests
# ---------------------------------------------------------------------------

def _make_prop(name: str) -> AtomicProposition:
    return AtomicProposition(name=name, type="boolean", source="env", definition="test")


def _make_spec(**kwargs) -> TemporalSpec:
    defaults = dict(
        id="TEST_1",
        name="test_spec",
        environment=ENV,
        level="L1",
        category="test",
        natural_language="test description",
        propositions=["prop_a"],
    )
    defaults.update(kwargs)
    return TemporalSpec(**defaults)


def _registry(specs, props_by_env=None):
    if props_by_env is None:
        props_by_env = {ENV: [_make_prop("prop_a")]}
    return SpecRegistry(specs=specs, propositions_by_env=props_by_env)


# ---------------------------------------------------------------------------
# validation — error cases: rule 1 (required fields)
# ---------------------------------------------------------------------------

class TestValidateRequiredFields:
    def test_missing_name(self):
        spec = _make_spec(name="")
        errors = validate_registry(_registry([spec]), [])
        assert any("name" in e for e in errors)

    def test_missing_natural_language(self):
        spec = _make_spec(natural_language="")
        errors = validate_registry(_registry([spec]), [])
        assert any("natural_language" in e for e in errors)

    def test_missing_category(self):
        spec = _make_spec(category="")
        errors = validate_registry(_registry([spec]), [])
        assert any("category" in e for e in errors)

    def test_empty_propositions_list(self):
        spec = _make_spec(propositions=[])
        errors = validate_registry(_registry([spec], {ENV: [_make_prop("prop_a")]}), [])
        assert any("propositions" in e for e in errors)


# ---------------------------------------------------------------------------
# validation — error cases: rule 2 (no duplicate ids)
# ---------------------------------------------------------------------------

class TestValidateDuplicateIds:
    def test_duplicate_id_reported(self):
        spec_a = _make_spec(id="DUP")
        spec_b = _make_spec(id="DUP", name="another")
        errors = validate_registry(_registry([spec_a, spec_b]), [])
        assert any("Duplicate" in e and "DUP" in e for e in errors)


# ---------------------------------------------------------------------------
# validation — error cases: rule 3 (proposition scoped to env)
# ---------------------------------------------------------------------------

class TestValidatePropositionScope:
    def test_undefined_proposition_reported(self):
        spec = _make_spec(propositions=["unknown_prop"])
        errors = validate_registry(_registry([spec]), [])
        assert any("unknown_prop" in e for e in errors)

    def test_prop_from_wrong_env_not_visible(self):
        other_env = "OtherEnv-v0"
        spec = _make_spec(environment=ENV, propositions=["other_prop"])
        props_by_env = {
            ENV: [_make_prop("prop_a")],
            other_env: [_make_prop("other_prop")],
        }
        errors = validate_registry(_registry([spec], props_by_env), [])
        assert any("other_prop" in e for e in errors)

    def test_all_props_defined_no_error(self):
        spec = _make_spec(propositions=["prop_a"])
        errors = validate_registry(_registry([spec]), [])
        assert not any("proposition" in e for e in errors)


# ---------------------------------------------------------------------------
# validation — error cases: rule 4 (environment non-empty)
# ---------------------------------------------------------------------------

class TestValidateEnvironmentBinding:
    def test_empty_environment_reported(self):
        spec = _make_spec(environment="")
        errors = validate_registry(_registry([spec], {}), [])
        assert any("environment" in e for e in errors)


# ---------------------------------------------------------------------------
# validation — error cases: rule 5 (level non-empty)
# ---------------------------------------------------------------------------

class TestValidateLevelBinding:
    def test_empty_level_reported(self):
        spec = _make_spec(level="")
        errors = validate_registry(_registry([spec]), [])
        assert any("level" in e for e in errors)


# ---------------------------------------------------------------------------
# validation — error cases: rule 6 (enabled specs exist)
# ---------------------------------------------------------------------------

class TestValidateEnabledSpecsExist:
    def test_missing_enabled_spec_reported(self):
        registry = build_registry([SPEC_FILE])
        errors = validate_registry(registry, ["PG2_2", "DOES_NOT_EXIST"])
        assert any("DOES_NOT_EXIST" in e for e in errors)

    def test_all_enabled_present_no_error(self):
        registry = build_registry([SPEC_FILE])
        errors = validate_registry(registry, ["PG2_2", "PG2_3", "PG2_4"])
        assert errors == []

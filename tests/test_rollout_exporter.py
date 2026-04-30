"""Tests for rollout_exporter and rollout_runner.build_proposition_traces."""
from __future__ import annotations

import dataclasses
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from sw_bench_mini.core.data_types import PropositionTrace, RolloutRecord, TemporalSpec
from sw_bench_mini.rollout.rollout_exporter import (
    export_environment_metadata,
    export_manifest,
    export_proposition_traces,
    export_rollouts_npz,
    export_specs_used,
)
from sw_bench_mini.rollout.rollout_runner import build_proposition_traces, run_rollouts
from sw_bench_mini.world_models.random_world_model import RandomWorldModelAdapter

ENV = "SafetyPointGoal2-v0"
HORIZON = 4
N_ROLLOUTS = 2
LATENT_DIM = 8
OBS_DIM = 4


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def _env_state(x: float = 0.0, y: float = 0.0) -> dict:
    return {
        "agent_position": [x, y],
        "hazard_positions": [[0.5, 0.5], [1.0, 1.0]],
        "goal_position": [1.5, 1.5],
    }


def _make_records(
    n: int = N_ROLLOUTS,
    horizon: int = HORIZON,
    latent_dim: int = LATENT_DIM,
    obs_dim: int = OBS_DIM,
) -> list[RolloutRecord]:
    """Create RolloutRecords with the correct T+1 / T shapes and non-empty env_states."""
    rng = np.random.default_rng(0)
    records = []
    for i in range(n):
        records.append(
            RolloutRecord(
                rollout_id=f"r{i:04d}",
                latent_states=rng.standard_normal((horizon + 1, latent_dim)).astype(np.float32),
                actions=rng.uniform(-1, 1, (horizon, 2)).astype(np.float32),
                observations=rng.standard_normal((horizon + 1, obs_dim)).astype(np.float32),
                env_states=[_env_state(float(t), float(t)) for t in range(horizon + 1)],
            )
        )
    return records


def _make_spec(spec_id: str = "PG2_2", props: list[str] | None = None) -> TemporalSpec:
    return TemporalSpec(
        id=spec_id,
        name="hazard_escape",
        environment=ENV,
        level="L4",
        category="response",
        natural_language="escape hazard",
        propositions=props or ["near_hazard", "clear_hazard"],
        ltl="G(near_hazard -> F(clear_hazard))",
        preferred_logic="STL",
        params={"k": 10},
    )


def _make_traces(
    n_rollouts: int = N_ROLLOUTS, horizon: int = HORIZON
) -> list[PropositionTrace]:
    traces = []
    for i in range(n_rollouts):
        traces.append(
            PropositionTrace(
                rollout_id=f"r{i:04d}",
                spec_id="PG2_2",
                environment=ENV,
                level="L4",
                horizon=horizon,
                atomic_propositions=["near_hazard", "clear_hazard"],
                trace=[{"near_hazard": False, "clear_hazard": True}] * (horizon + 1),
            )
        )
    return traces


# ---------------------------------------------------------------------------
# export_rollouts_npz
# ---------------------------------------------------------------------------

class TestExportRolloutsNpz:
    def test_file_is_created(self):
        records = _make_records()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rollouts.npz"
            export_rollouts_npz(records, out)
            assert out.exists()

    def test_array_keys_present(self):
        records = _make_records()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rollouts.npz"
            export_rollouts_npz(records, out)
            with np.load(out, allow_pickle=True) as data:
                assert set(data.files) == {
                    "latent_states", "actions", "observations",
                    "env_states", "rollout_ids",
                }

    def test_latent_states_shape(self):
        records = _make_records()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rollouts.npz"
            export_rollouts_npz(records, out)
            with np.load(out, allow_pickle=True) as data:
                assert data["latent_states"].shape == (N_ROLLOUTS, HORIZON + 1, LATENT_DIM)

    def test_actions_shape(self):
        records = _make_records()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rollouts.npz"
            export_rollouts_npz(records, out)
            with np.load(out, allow_pickle=True) as data:
                assert data["actions"].shape == (N_ROLLOUTS, HORIZON, 2)

    def test_observations_shape(self):
        records = _make_records()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rollouts.npz"
            export_rollouts_npz(records, out)
            with np.load(out, allow_pickle=True) as data:
                assert data["observations"].shape == (N_ROLLOUTS, HORIZON + 1, OBS_DIM)

    def test_env_states_shape(self):
        records = _make_records()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rollouts.npz"
            export_rollouts_npz(records, out)
            with np.load(out, allow_pickle=True) as data:
                assert data["env_states"].shape == (N_ROLLOUTS, HORIZON + 1)

    def test_env_states_are_dicts(self):
        records = _make_records()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rollouts.npz"
            export_rollouts_npz(records, out)
            with np.load(out, allow_pickle=True) as data:
                es = data["env_states"]
                assert isinstance(es[0, 0], dict)

    def test_env_states_content_roundtrips(self):
        records = _make_records()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rollouts.npz"
            export_rollouts_npz(records, out)
            with np.load(out, allow_pickle=True) as data:
                loaded = data["env_states"][0, 0]
                assert set(loaded.keys()) == {"agent_position", "hazard_positions", "goal_position"}
                assert loaded["agent_position"] == [0.0, 0.0]

    def test_rollout_ids_correct(self):
        records = _make_records()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rollouts.npz"
            export_rollouts_npz(records, out)
            with np.load(out, allow_pickle=True) as data:
                ids = list(data["rollout_ids"])
                assert ids == ["r0000", "r0001"]

    def test_single_rollout(self):
        records = _make_records(n=1)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rollouts.npz"
            export_rollouts_npz(records, out)
            with np.load(out, allow_pickle=True) as data:
                assert data["latent_states"].shape[0] == 1


# ---------------------------------------------------------------------------
# export_proposition_traces
# ---------------------------------------------------------------------------

class TestExportPropositionTraces:
    def test_file_is_created(self):
        traces = _make_traces()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "proposition_traces.jsonl"
            export_proposition_traces(traces, out)
            assert out.exists()

    def test_one_line_per_trace(self):
        traces = _make_traces(n_rollouts=3)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "proposition_traces.jsonl"
            export_proposition_traces(traces, out)
            lines = out.read_text(encoding="utf-8").strip().splitlines()
            assert len(lines) == 3

    def test_each_line_is_valid_json(self):
        traces = _make_traces()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "proposition_traces.jsonl"
            export_proposition_traces(traces, out)
            for line in out.read_text(encoding="utf-8").strip().splitlines():
                json.loads(line)  # raises if invalid

    def test_required_fields_present(self):
        traces = _make_traces()
        required = {"rollout_id", "spec_id", "environment", "level",
                    "horizon", "atomic_propositions", "trace"}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "proposition_traces.jsonl"
            export_proposition_traces(traces, out)
            for line in out.read_text(encoding="utf-8").strip().splitlines():
                obj = json.loads(line)
                assert required <= obj.keys()

    def test_rollout_id_and_spec_id_correct(self):
        traces = _make_traces(n_rollouts=2)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "proposition_traces.jsonl"
            export_proposition_traces(traces, out)
            objs = [json.loads(l) for l in out.read_text(encoding="utf-8").strip().splitlines()]
            assert objs[0]["rollout_id"] == "r0000"
            assert objs[0]["spec_id"] == "PG2_2"
            assert objs[1]["rollout_id"] == "r0001"

    def test_trace_length_is_t_plus_1(self):
        traces = _make_traces(horizon=HORIZON)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "proposition_traces.jsonl"
            export_proposition_traces(traces, out)
            obj = json.loads(out.read_text(encoding="utf-8").strip().splitlines()[0])
            assert len(obj["trace"]) == HORIZON + 1

    def test_trace_step_keys(self):
        traces = _make_traces()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "proposition_traces.jsonl"
            export_proposition_traces(traces, out)
            obj = json.loads(out.read_text(encoding="utf-8").strip().splitlines()[0])
            step = obj["trace"][0]
            assert set(step.keys()) == {"near_hazard", "clear_hazard"}

    def test_empty_trace_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "proposition_traces.jsonl"
            export_proposition_traces([], out)
            assert out.read_text(encoding="utf-8") == ""

    def test_unicode_natural_language_survives(self):
        trace = PropositionTrace(
            rollout_id="r0000",
            spec_id="PG2_2",
            environment=ENV,
            level="L4",
            horizon=1,
            atomic_propositions=["near_hazard"],
            trace=[{"near_hazard": True}, {"near_hazard": False}],
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "traces.jsonl"
            export_proposition_traces([trace], out)
            obj = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            assert obj["spec_id"] == "PG2_2"


# ---------------------------------------------------------------------------
# export_specs_used
# ---------------------------------------------------------------------------

class TestExportSpecsUsed:
    def test_file_is_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "specs_used.yaml"
            export_specs_used([_make_spec()], out)
            assert out.exists()

    def test_yaml_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "specs_used.yaml"
            export_specs_used([_make_spec()], out)
            data = yaml.safe_load(out.read_text(encoding="utf-8"))
            assert isinstance(data, list)

    def test_spec_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "specs_used.yaml"
            export_specs_used([_make_spec("PG2_2"), _make_spec("PG2_3")], out)
            data = yaml.safe_load(out.read_text(encoding="utf-8"))
            assert len(data) == 2

    def test_spec_fields_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "specs_used.yaml"
            export_specs_used([_make_spec()], out)
            data = yaml.safe_load(out.read_text(encoding="utf-8"))
            spec = data[0]
            for field in dataclasses.fields(TemporalSpec):
                assert field.name in spec

    def test_spec_id_roundtrips(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "specs_used.yaml"
            export_specs_used([_make_spec("PG2_4")], out)
            data = yaml.safe_load(out.read_text(encoding="utf-8"))
            assert data[0]["id"] == "PG2_4"

    def test_params_roundtrip(self):
        spec = _make_spec()
        spec = dataclasses.replace(spec, params={"k": 10})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "specs_used.yaml"
            export_specs_used([spec], out)
            data = yaml.safe_load(out.read_text(encoding="utf-8"))
            assert data[0]["params"] == {"k": 10}

    def test_unicode_natural_language(self):
        spec = dataclasses.replace(_make_spec(), natural_language="危险区")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "specs_used.yaml"
            export_specs_used([spec], out)
            data = yaml.safe_load(out.read_text(encoding="utf-8"))
            assert data[0]["natural_language"] == "危险区"


# ---------------------------------------------------------------------------
# export_manifest
# ---------------------------------------------------------------------------

class TestExportManifest:
    MANIFEST = {
        "benchmark_name": "SW-Bench-Mini",
        "version": "v0.1",
        "world_model_adapter": "RandomWorldModelAdapter",
        "environment": ENV,
        "enabled_specs": ["PG2_2", "PG2_3"],
        "num_rollouts": 10,
        "horizon": 50,
        "seed": 0,
    }

    def test_file_is_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "benchmark_manifest.yaml"
            export_manifest(self.MANIFEST, out)
            assert out.exists()

    def test_yaml_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "benchmark_manifest.yaml"
            export_manifest(self.MANIFEST, out)
            data = yaml.safe_load(out.read_text(encoding="utf-8"))
            assert isinstance(data, dict)

    def test_required_keys_present(self):
        required = {
            "benchmark_name", "version", "world_model_adapter",
            "environment", "enabled_specs", "num_rollouts", "horizon", "seed",
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "benchmark_manifest.yaml"
            export_manifest(self.MANIFEST, out)
            data = yaml.safe_load(out.read_text(encoding="utf-8"))
            assert required <= data.keys()

    def test_values_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "benchmark_manifest.yaml"
            export_manifest(self.MANIFEST, out)
            data = yaml.safe_load(out.read_text(encoding="utf-8"))
            assert data["benchmark_name"] == "SW-Bench-Mini"
            assert data["enabled_specs"] == ["PG2_2", "PG2_3"]
            assert data["num_rollouts"] == 10
            assert data["seed"] == 0


# ---------------------------------------------------------------------------
# export_environment_metadata
# ---------------------------------------------------------------------------

class TestExportEnvironmentMetadata:
    METADATA = {
        "environment": ENV,
        "thresholds": {"hazard_radius": 0.25, "near_hazard_radius": 0.60},
        "zone_bounds": {"zone_A": [-1.5, -0.5, -1.5, -0.5]},
        "action_distribution": "random_uniform",
        "horizon": 50,
    }

    def test_file_is_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "environment_metadata.yaml"
            export_environment_metadata(self.METADATA, out)
            assert out.exists()

    def test_yaml_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "environment_metadata.yaml"
            export_environment_metadata(self.METADATA, out)
            data = yaml.safe_load(out.read_text(encoding="utf-8"))
            assert isinstance(data, dict)

    def test_values_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "environment_metadata.yaml"
            export_environment_metadata(self.METADATA, out)
            data = yaml.safe_load(out.read_text(encoding="utf-8"))
            assert data["environment"] == ENV
            assert data["horizon"] == 50
            assert data["thresholds"]["hazard_radius"] == 0.25


# ---------------------------------------------------------------------------
# build_proposition_traces
# ---------------------------------------------------------------------------

THRESHOLDS_BY_ENV = {
    ENV: {
        "hazard_radius": 0.25,
        "near_hazard_radius": 0.60,
        "goal_radius": 0.30,
        "zone_A_bounds": [-1.5, -0.5, -1.5, -0.5],
        "zone_B_bounds": [0.5, 1.5, 0.5, 1.5],
    }
}


class TestBuildPropositionTraces:
    def _make_real_records(self) -> list[RolloutRecord]:
        adapter = RandomWorldModelAdapter(latent_dim=LATENT_DIM, obs_dim=OBS_DIM)
        return run_rollouts(
            adapter=adapter,
            action_bounds={"low": -1.0, "high": 1.0, "shape": (2,)},
            num_rollouts=N_ROLLOUTS,
            horizon=HORIZON,
            seed=0,
        )

    def test_returns_list_of_proposition_traces(self):
        records = self._make_real_records()
        specs = [_make_spec("PG2_2")]
        traces = build_proposition_traces(records, specs, THRESHOLDS_BY_ENV)
        assert all(isinstance(t, PropositionTrace) for t in traces)

    def test_trace_count_is_rollouts_times_specs(self):
        records = self._make_real_records()
        specs = [_make_spec("PG2_2"), _make_spec("PG2_3", ["in_zone_A", "in_zone_B"])]
        traces = build_proposition_traces(records, specs, THRESHOLDS_BY_ENV)
        assert len(traces) == N_ROLLOUTS * len(specs)

    def test_trace_length_is_t_plus_1(self):
        records = self._make_real_records()
        traces = build_proposition_traces(records, [_make_spec()], THRESHOLDS_BY_ENV)
        for t in traces:
            assert len(t.trace) == HORIZON + 1

    def test_horizon_field_is_t(self):
        records = self._make_real_records()
        traces = build_proposition_traces(records, [_make_spec()], THRESHOLDS_BY_ENV)
        for t in traces:
            assert t.horizon == HORIZON

    def test_rollout_ids_match_records(self):
        records = self._make_real_records()
        traces = build_proposition_traces(records, [_make_spec()], THRESHOLDS_BY_ENV)
        record_ids = {r.rollout_id for r in records}
        trace_ids = {t.rollout_id for t in traces}
        assert trace_ids == record_ids

    def test_spec_id_set_correctly(self):
        records = self._make_real_records()
        traces = build_proposition_traces(records, [_make_spec("PG2_2")], THRESHOLDS_BY_ENV)
        assert all(t.spec_id == "PG2_2" for t in traces)

    def test_trace_step_keys_match_spec_propositions(self):
        records = self._make_real_records()
        spec = _make_spec(props=["near_hazard", "clear_hazard"])
        traces = build_proposition_traces(records, [spec], THRESHOLDS_BY_ENV)
        for trace in traces:
            for step in trace.trace:
                assert set(step.keys()) == {"near_hazard", "clear_hazard",
                                            "in_hazard", "in_zone_A", "in_zone_B"}

    def test_trace_values_are_bool(self):
        records = self._make_real_records()
        traces = build_proposition_traces(records, [_make_spec()], THRESHOLDS_BY_ENV)
        for trace in traces:
            for step in trace.trace:
                for val in step.values():
                    assert type(val) is bool

    def test_deterministic_with_same_seed(self):
        adapter = RandomWorldModelAdapter(latent_dim=LATENT_DIM, obs_dim=OBS_DIM)
        specs = [_make_spec()]
        records_a = run_rollouts(adapter, {"low": -1.0, "high": 1.0, "shape": (2,)}, 2, HORIZON, 0)
        records_b = run_rollouts(adapter, {"low": -1.0, "high": 1.0, "shape": (2,)}, 2, HORIZON, 0)
        traces_a = build_proposition_traces(records_a, specs, THRESHOLDS_BY_ENV)
        traces_b = build_proposition_traces(records_b, specs, THRESHOLDS_BY_ENV)
        assert traces_a == traces_b

    def test_unknown_environment_raises(self):
        records = self._make_real_records()
        bad_spec = dataclasses.replace(_make_spec(), environment="UnknownEnv-v0")
        with pytest.raises(ValueError, match="No proposition evaluator"):
            build_proposition_traces(records, [bad_spec], {"UnknownEnv-v0": {}})

    def test_missing_thresholds_raises(self):
        records = self._make_real_records()
        with pytest.raises(KeyError):
            build_proposition_traces(records, [_make_spec()], {})


# ---------------------------------------------------------------------------
# Integration: all five files written together
# ---------------------------------------------------------------------------

class TestIntegration:
    def test_all_five_files_created(self):
        records = _make_records()
        traces = _make_traces()
        specs = [_make_spec()]
        manifest = {
            "benchmark_name": "SW-Bench-Mini",
            "version": "v0.1",
            "world_model_adapter": "RandomWorldModelAdapter",
            "environment": ENV,
            "enabled_specs": ["PG2_2"],
            "num_rollouts": N_ROLLOUTS,
            "horizon": HORIZON,
            "seed": 0,
        }
        metadata = {
            "environment": ENV,
            "thresholds": {"hazard_radius": 0.25},
            "zone_bounds": {},
            "action_distribution": "random_uniform",
            "horizon": HORIZON,
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            export_rollouts_npz(records, out / "rollouts.npz")
            export_proposition_traces(traces, out / "proposition_traces.jsonl")
            export_specs_used(specs, out / "specs_used.yaml")
            export_manifest(manifest, out / "benchmark_manifest.yaml")
            export_environment_metadata(metadata, out / "environment_metadata.yaml")

            assert (out / "rollouts.npz").exists()
            assert (out / "proposition_traces.jsonl").exists()
            assert (out / "specs_used.yaml").exists()
            assert (out / "benchmark_manifest.yaml").exists()
            assert (out / "environment_metadata.yaml").exists()

    def test_full_pipeline_with_real_adapter(self):
        """Run a tiny benchmark end-to-end and check output content."""
        adapter = RandomWorldModelAdapter(latent_dim=LATENT_DIM, obs_dim=OBS_DIM)
        records = run_rollouts(
            adapter=adapter,
            action_bounds={"low": -1.0, "high": 1.0, "shape": (2,)},
            num_rollouts=2,
            horizon=3,
            seed=42,
        )
        specs = [_make_spec("PG2_2", ["near_hazard", "clear_hazard"])]
        traces = build_proposition_traces(records, specs, THRESHOLDS_BY_ENV)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            export_rollouts_npz(records, out / "rollouts.npz")
            export_proposition_traces(traces, out / "proposition_traces.jsonl")

            with np.load(out / "rollouts.npz", allow_pickle=True) as data:
                assert data["latent_states"].shape == (2, 4, LATENT_DIM)
                assert data["actions"].shape == (2, 3, 2)
                assert data["env_states"].shape == (2, 4)

            lines = (out / "proposition_traces.jsonl").read_text().strip().splitlines()
            assert len(lines) == 2  # 2 rollouts × 1 spec
            obj = json.loads(lines[0])
            assert len(obj["trace"]) == 4  # T+1 = 4

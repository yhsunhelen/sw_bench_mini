"""Tests for verifier_interface: schema constants, validate_result_row,
validate_verifier_results, and load_verifier_results."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from sw_bench_mini.verifier_interface.schema import (
    ALLOWED_VERDICTS,
    BENCHMARK_INPUT_FILES,
    KNOWN_RESULT_FIELDS,
    OPTIONAL_RESULT_FIELDS,
    REQUIRED_RESULT_FIELDS,
    VERIFIER_OUTPUT_FILE,
    validate_result_row,
)
from sw_bench_mini.verifier_interface.result_loader import (
    load_verifier_results,
    validate_verifier_results,
)
from sw_bench_mini.core.data_types import VerifierResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _valid_row(**overrides) -> dict:
    base = {
        "spec_id": "spec_01",
        "rollout_id": "r0000",
        "environment": "SafetyPointGoal2-v0",
        "level": "easy",
        "verdict": "SAFE",
        "runtime_seconds": 0.5,
    }
    base.update(overrides)
    return base


def _write_jsonl(tmp_path: Path, rows: list) -> Path:
    p = tmp_path / "verifier_results.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            if isinstance(row, str):
                f.write(row + "\n")
            else:
                f.write(json.dumps(row) + "\n")
    return p


# ===========================================================================
# 1. Schema constants
# ===========================================================================

class TestSchemaConstants:
    def test_verifier_output_file(self):
        assert VERIFIER_OUTPUT_FILE == "verifier_results.jsonl"

    def test_benchmark_input_files_keys(self):
        expected = {
            "rollouts.npz",
            "proposition_traces.jsonl",
            "specs_used.yaml",
            "environment_metadata.yaml",
            "benchmark_manifest.yaml",
        }
        assert set(BENCHMARK_INPUT_FILES.keys()) == expected

    def test_benchmark_input_files_descriptions_nonempty(self):
        for k, v in BENCHMARK_INPUT_FILES.items():
            assert isinstance(v, str) and v.strip(), f"{k} description is empty"

    def test_allowed_verdicts(self):
        assert "SAFE" in ALLOWED_VERDICTS
        assert "VIOLATION" in ALLOWED_VERDICTS
        assert "INCONCLUSIVE" in ALLOWED_VERDICTS
        assert "WARRANT" in ALLOWED_VERDICTS
        assert "STL_MARGIN" in ALLOWED_VERDICTS
        assert "FAKE" not in ALLOWED_VERDICTS

    def test_required_result_fields(self):
        assert REQUIRED_RESULT_FIELDS == frozenset(
            {"spec_id", "rollout_id", "environment", "level", "verdict", "runtime_seconds"}
        )

    def test_optional_result_fields(self):
        assert OPTIONAL_RESULT_FIELDS == frozenset(
            {"robustness_margin", "net_robustness", "witness_rollout_id",
             "inconclusive_reason", "extra_info"}
        )

    def test_known_result_fields_is_union(self):
        assert KNOWN_RESULT_FIELDS == REQUIRED_RESULT_FIELDS | OPTIONAL_RESULT_FIELDS

    def test_constants_are_frozensets(self):
        assert isinstance(ALLOWED_VERDICTS, frozenset)
        assert isinstance(REQUIRED_RESULT_FIELDS, frozenset)
        assert isinstance(OPTIONAL_RESULT_FIELDS, frozenset)
        assert isinstance(KNOWN_RESULT_FIELDS, frozenset)


# ===========================================================================
# 2. validate_result_row — valid rows
# ===========================================================================

class TestValidateResultRowValid:
    def test_minimal_valid_row(self):
        assert validate_result_row(_valid_row()) == []

    @pytest.mark.parametrize("verdict", ["SAFE", "VIOLATION", "INCONCLUSIVE", "WARRANT", "STL_MARGIN"])
    def test_all_verdicts(self, verdict):
        assert validate_result_row(_valid_row(verdict=verdict)) == []

    def test_with_all_optional_fields(self):
        row = _valid_row(
            robustness_margin=1.5,
            net_robustness=-0.3,
            witness_rollout_id="r0001",
            inconclusive_reason="timeout",
            extra_info={"solver": "z3"},
        )
        assert validate_result_row(row) == []

    def test_optional_fields_null(self):
        row = _valid_row(
            robustness_margin=None,
            net_robustness=None,
            witness_rollout_id=None,
            inconclusive_reason=None,
            extra_info=None,
        )
        assert validate_result_row(row) == []

    def test_runtime_zero(self):
        assert validate_result_row(_valid_row(runtime_seconds=0)) == []

    def test_runtime_integer(self):
        assert validate_result_row(_valid_row(runtime_seconds=5)) == []

    def test_extra_info_empty_dict(self):
        assert validate_result_row(_valid_row(extra_info={})) == []

    def test_line_no_in_error_message(self):
        row = _valid_row(verdict="BAD")
        errs = validate_result_row(row, line_no=7)
        assert errs[0].startswith("Line 7:")

    def test_no_line_no_prefix(self):
        row = _valid_row(verdict="BAD")
        errs = validate_result_row(row, line_no=0)
        assert not errs[0].startswith("Line")


# ===========================================================================
# 3. validate_result_row — invalid rows
# ===========================================================================

class TestValidateResultRowInvalid:
    def test_missing_required_field(self):
        row = _valid_row()
        del row["verdict"]
        errs = validate_result_row(row)
        assert len(errs) == 1
        assert "missing required fields" in errs[0]
        assert "verdict" in errs[0]

    def test_missing_multiple_required_fields(self):
        row = _valid_row()
        del row["spec_id"]
        del row["rollout_id"]
        errs = validate_result_row(row)
        assert len(errs) == 1  # returns early after missing check
        assert "missing required fields" in errs[0]

    def test_empty_spec_id(self):
        errs = validate_result_row(_valid_row(spec_id=""))
        assert any("spec_id" in e and "empty" in e for e in errs)

    def test_whitespace_spec_id(self):
        errs = validate_result_row(_valid_row(spec_id="   "))
        assert any("spec_id" in e for e in errs)

    def test_non_string_spec_id(self):
        errs = validate_result_row(_valid_row(spec_id=123))
        assert any("spec_id" in e for e in errs)

    def test_empty_rollout_id(self):
        errs = validate_result_row(_valid_row(rollout_id=""))
        assert any("rollout_id" in e for e in errs)

    def test_empty_environment(self):
        errs = validate_result_row(_valid_row(environment=""))
        assert any("environment" in e for e in errs)

    def test_empty_level(self):
        errs = validate_result_row(_valid_row(level=""))
        assert any("level" in e for e in errs)

    def test_bad_verdict(self):
        errs = validate_result_row(_valid_row(verdict="UNKNOWN"))
        assert any("verdict" in e for e in errs)

    def test_non_string_verdict(self):
        errs = validate_result_row(_valid_row(verdict=1))
        assert any("verdict" in e for e in errs)

    def test_negative_runtime(self):
        errs = validate_result_row(_valid_row(runtime_seconds=-0.1))
        assert any("runtime_seconds" in e for e in errs)

    def test_bool_runtime(self):
        errs = validate_result_row(_valid_row(runtime_seconds=True))
        assert any("runtime_seconds" in e for e in errs)

    def test_string_runtime(self):
        errs = validate_result_row(_valid_row(runtime_seconds="fast"))
        assert any("runtime_seconds" in e for e in errs)

    def test_optional_robustness_margin_bad_type(self):
        errs = validate_result_row(_valid_row(robustness_margin="big"))
        assert any("robustness_margin" in e for e in errs)

    def test_optional_net_robustness_bad_type(self):
        errs = validate_result_row(_valid_row(net_robustness=[1, 2]))
        assert any("net_robustness" in e for e in errs)

    def test_optional_witness_bad_type(self):
        errs = validate_result_row(_valid_row(witness_rollout_id=42))
        assert any("witness_rollout_id" in e for e in errs)

    def test_optional_inconclusive_reason_bad_type(self):
        errs = validate_result_row(_valid_row(inconclusive_reason=3.14))
        assert any("inconclusive_reason" in e for e in errs)

    def test_extra_info_non_dict(self):
        errs = validate_result_row(_valid_row(extra_info=[1, 2, 3]))
        assert any("extra_info" in e for e in errs)

    def test_unknown_field(self):
        row = _valid_row(my_custom_field="hello")
        errs = validate_result_row(row)
        assert any("unknown fields" in e for e in errs)
        assert any("my_custom_field" in e for e in errs)

    def test_multiple_errors_collected(self):
        row = _valid_row(spec_id="", verdict="BAD")
        errs = validate_result_row(row)
        assert len(errs) >= 2


# ===========================================================================
# 4. validate_verifier_results — file-level
# ===========================================================================

class TestValidateVerifierResults:
    def test_valid_file(self, tmp_path):
        p = _write_jsonl(tmp_path, [_valid_row(), _valid_row(spec_id="spec_02")])
        assert validate_verifier_results(p) == []

    def test_blank_lines_ignored(self, tmp_path):
        p = tmp_path / "v.jsonl"
        p.write_text(
            json.dumps(_valid_row()) + "\n\n" + json.dumps(_valid_row(spec_id="s2")) + "\n",
            encoding="utf-8",
        )
        assert validate_verifier_results(p) == []

    def test_invalid_row_collected(self, tmp_path):
        p = _write_jsonl(tmp_path, [_valid_row(), _valid_row(verdict="BAD")])
        errs = validate_verifier_results(p)
        assert len(errs) == 1
        assert "verdict" in errs[0]

    def test_json_decode_error_collected(self, tmp_path):
        p = _write_jsonl(tmp_path, [_valid_row(), "not-valid-json{{{"])
        errs = validate_verifier_results(p)
        assert len(errs) == 1
        assert "JSON decode error" in errs[0]

    def test_multiple_errors_all_collected(self, tmp_path):
        p = _write_jsonl(tmp_path, [
            _valid_row(verdict="NOPE"),
            _valid_row(runtime_seconds=-1),
            _valid_row(spec_id=""),
        ])
        errs = validate_verifier_results(p)
        assert len(errs) >= 3

    def test_empty_file(self, tmp_path):
        p = tmp_path / "empty.jsonl"
        p.write_text("", encoding="utf-8")
        assert validate_verifier_results(p) == []

    def test_line_numbers_reported(self, tmp_path):
        p = _write_jsonl(tmp_path, [_valid_row(), _valid_row(verdict="NOPE")])
        errs = validate_verifier_results(p)
        assert "Line 2" in errs[0]

    def test_json_error_line_number(self, tmp_path):
        p = _write_jsonl(tmp_path, ["bad-json"])
        errs = validate_verifier_results(p)
        assert "Line 1" in errs[0]


# ===========================================================================
# 5. load_verifier_results
# ===========================================================================

class TestLoadVerifierResults:
    def test_valid_file_returns_list(self, tmp_path):
        rows = [_valid_row(), _valid_row(spec_id="spec_02", verdict="VIOLATION")]
        p = _write_jsonl(tmp_path, rows)
        results = load_verifier_results(p)
        assert len(results) == 2
        assert all(isinstance(r, VerifierResult) for r in results)

    def test_fields_mapped_correctly(self, tmp_path):
        row = _valid_row(
            robustness_margin=2.0,
            net_robustness=-1.0,
            witness_rollout_id="r0099",
            inconclusive_reason=None,
            extra_info={"tag": "test"},
        )
        p = _write_jsonl(tmp_path, [row])
        results = load_verifier_results(p)
        r = results[0]
        assert r.spec_id == "spec_01"
        assert r.rollout_id == "r0000"
        assert r.environment == "SafetyPointGoal2-v0"
        assert r.level == "easy"
        assert r.verdict == "SAFE"
        assert r.runtime_seconds == 0.5
        assert r.robustness_margin == 2.0
        assert r.net_robustness == -1.0
        assert r.witness_rollout_id == "r0099"
        assert r.inconclusive_reason is None
        assert r.extra_info == {"tag": "test"}

    def test_optional_fields_default_none(self, tmp_path):
        p = _write_jsonl(tmp_path, [_valid_row()])
        results = load_verifier_results(p)
        r = results[0]
        assert r.robustness_margin is None
        assert r.net_robustness is None
        assert r.witness_rollout_id is None
        assert r.inconclusive_reason is None
        assert r.extra_info is None

    def test_blank_lines_skipped(self, tmp_path):
        p = tmp_path / "v.jsonl"
        p.write_text(
            "\n" + json.dumps(_valid_row()) + "\n\n" + json.dumps(_valid_row(spec_id="s2")) + "\n",
            encoding="utf-8",
        )
        results = load_verifier_results(p)
        assert len(results) == 2

    def test_raises_on_invalid_row(self, tmp_path):
        p = _write_jsonl(tmp_path, [_valid_row(), _valid_row(verdict="BAD")])
        with pytest.raises(ValueError, match="verdict"):
            load_verifier_results(p)

    def test_raises_on_missing_field(self, tmp_path):
        row = _valid_row()
        del row["spec_id"]
        p = _write_jsonl(tmp_path, [row])
        with pytest.raises(ValueError, match="missing required fields"):
            load_verifier_results(p)

    def test_raises_on_json_error(self, tmp_path):
        p = _write_jsonl(tmp_path, ["invalid json {{{"])
        with pytest.raises(ValueError, match="JSON decode error"):
            load_verifier_results(p)

    def test_empty_file_returns_empty_list(self, tmp_path):
        p = tmp_path / "empty.jsonl"
        p.write_text("", encoding="utf-8")
        assert load_verifier_results(p) == []

    def test_all_verdicts_loaded(self, tmp_path):
        rows = [_valid_row(verdict=v) for v in sorted(ALLOWED_VERDICTS)]
        p = _write_jsonl(tmp_path, rows)
        results = load_verifier_results(p)
        loaded_verdicts = {r.verdict for r in results}
        assert loaded_verdicts == ALLOWED_VERDICTS

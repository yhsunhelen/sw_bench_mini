"""
Schema definition for the SW-Bench-Mini verifier interface.

This module defines:
  - the benchmark output files that external verifiers must read
  - the verifier result file that external verifiers must write
  - validation rules for every verifier result row

Benchmark → Verifier (inputs the verifier reads)
------------------------------------------------
  rollouts.npz              – rollout arrays
  proposition_traces.jsonl  – boolean AP traces
  specs_used.yaml           – TemporalSpec definitions
  environment_metadata.yaml – thresholds, zone bounds, horizon
  benchmark_manifest.yaml   – run metadata

Verifier → Benchmark (output the verifier writes)
-------------------------------------------------
  verifier_results.jsonl    – one JSON object per (spec_id, rollout_id)

Result row schema
-----------------
Required fields:
  spec_id          str   non-empty
  rollout_id       str   non-empty
  environment      str   non-empty
  level            str   non-empty
  verdict          str   one of ALLOWED_VERDICTS
  runtime_seconds  float >= 0

Optional fields:
  robustness_margin  float | null
  net_robustness     float | null
  witness_rollout_id str   | null
  inconclusive_reason str  | null
  extra_info         dict  | null   (use for any extra verifier-specific data)
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# File manifest
# ---------------------------------------------------------------------------

BENCHMARK_INPUT_FILES: dict[str, str] = {
    "rollouts.npz": (
        "Rollout arrays (numpy .npz, allow_pickle=True): "
        "latent_states [N,T+1,D], actions [N,T,A], "
        "observations [N,T+1,O], env_states [N,T+1] object, rollout_ids [N]"
    ),
    "proposition_traces.jsonl": (
        "JSON Lines – one PropositionTrace object per (rollout_id × spec_id): "
        "rollout_id, spec_id, environment, level, horizon, "
        "atomic_propositions, trace (list of T+1 bool-dicts)"
    ),
    "specs_used.yaml": (
        "YAML list of TemporalSpec objects used in this run: "
        "id, name, environment, level, category, natural_language, "
        "propositions, ltl, bounded_stl, preferred_logic, params"
    ),
    "environment_metadata.yaml": (
        "YAML dict: environment, thresholds, zone_bounds, "
        "action_distribution, horizon"
    ),
    "benchmark_manifest.yaml": (
        "YAML dict: benchmark_name, version, world_model_adapter, "
        "environment, enabled_specs, num_rollouts, horizon, seed"
    ),
}

VERIFIER_OUTPUT_FILE: str = "verifier_results.jsonl"

# ---------------------------------------------------------------------------
# Result field sets
# ---------------------------------------------------------------------------

ALLOWED_VERDICTS: frozenset[str] = frozenset(
    {"SAFE", "VIOLATION", "INCONCLUSIVE", "WARRANT", "STL_MARGIN"}
)

REQUIRED_RESULT_FIELDS: frozenset[str] = frozenset(
    {"spec_id", "rollout_id", "environment", "level", "verdict", "runtime_seconds"}
)

OPTIONAL_RESULT_FIELDS: frozenset[str] = frozenset(
    {
        "robustness_margin",
        "net_robustness",
        "witness_rollout_id",
        "inconclusive_reason",
        "extra_info",
    }
)

KNOWN_RESULT_FIELDS: frozenset[str] = REQUIRED_RESULT_FIELDS | OPTIONAL_RESULT_FIELDS

# ---------------------------------------------------------------------------
# Row-level validation
# ---------------------------------------------------------------------------

def validate_result_row(raw: dict, line_no: int = 0) -> list[str]:
    """
    Validate a single parsed result-row dict.

    Parameters
    ----------
    raw     : dict  parsed from one JSON line of verifier_results.jsonl
    line_no : int   1-based source line number for error messages (0 = unknown)

    Returns
    -------
    list[str]  validation error messages; empty list means the row is valid.

    The function is intentionally non-raising so callers can accumulate
    errors across every row before deciding what to do.
    """
    errors: list[str] = []
    prefix = f"Line {line_no}: " if line_no else ""

    # ------------------------------------------------------------------
    # 1. Required fields present
    # ------------------------------------------------------------------
    missing = REQUIRED_RESULT_FIELDS - raw.keys()
    if missing:
        errors.append(
            f"{prefix}missing required fields: {sorted(missing)}"
        )
        # Can't validate individual field values without the fields being present.
        return errors

    # ------------------------------------------------------------------
    # 2. Non-empty string fields
    # ------------------------------------------------------------------
    for field in ("spec_id", "rollout_id", "environment", "level"):
        val = raw[field]
        if not isinstance(val, str):
            errors.append(
                f"{prefix}'{field}' must be a string, got {type(val).__name__}"
            )
        elif not val.strip():
            errors.append(f"{prefix}'{field}' must not be empty")

    # ------------------------------------------------------------------
    # 3. Verdict
    # ------------------------------------------------------------------
    verdict = raw["verdict"]
    if not isinstance(verdict, str):
        errors.append(
            f"{prefix}'verdict' must be a string, got {type(verdict).__name__}"
        )
    elif verdict not in ALLOWED_VERDICTS:
        errors.append(
            f"{prefix}'verdict' must be one of {sorted(ALLOWED_VERDICTS)}, "
            f"got {verdict!r}"
        )

    # ------------------------------------------------------------------
    # 4. runtime_seconds
    # ------------------------------------------------------------------
    rt = raw["runtime_seconds"]
    if not isinstance(rt, (int, float)) or isinstance(rt, bool):
        errors.append(
            f"{prefix}'runtime_seconds' must be a number, got {type(rt).__name__}"
        )
    elif rt < 0:
        errors.append(
            f"{prefix}'runtime_seconds' must be >= 0, got {rt}"
        )

    # ------------------------------------------------------------------
    # 5. Optional numeric fields
    # ------------------------------------------------------------------
    for field in ("robustness_margin", "net_robustness"):
        if field in raw and raw[field] is not None:
            val = raw[field]
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                errors.append(
                    f"{prefix}optional field '{field}' must be a number or null, "
                    f"got {type(val).__name__}"
                )

    # ------------------------------------------------------------------
    # 6. Optional string fields
    # ------------------------------------------------------------------
    for field in ("witness_rollout_id", "inconclusive_reason"):
        if field in raw and raw[field] is not None:
            val = raw[field]
            if not isinstance(val, str):
                errors.append(
                    f"{prefix}optional field '{field}' must be a string or null, "
                    f"got {type(val).__name__}"
                )

    # ------------------------------------------------------------------
    # 7. extra_info
    # ------------------------------------------------------------------
    if "extra_info" in raw and raw["extra_info"] is not None:
        if not isinstance(raw["extra_info"], dict):
            errors.append(
                f"{prefix}'extra_info' must be a JSON object (dict) or null, "
                f"got {type(raw['extra_info']).__name__}"
            )

    # ------------------------------------------------------------------
    # 8. Unknown fields
    # ------------------------------------------------------------------
    unknown = set(raw.keys()) - KNOWN_RESULT_FIELDS
    if unknown:
        errors.append(
            f"{prefix}unknown fields {sorted(unknown)} — "
            f"use 'extra_info' for verifier-specific data"
        )

    return errors

"""Load and validate verifier_results.jsonl produced by external verifiers."""
from __future__ import annotations

import json
from pathlib import Path

from sw_bench_mini.core.data_types import VerifierResult
from sw_bench_mini.verifier_interface.schema import validate_result_row


def validate_verifier_results(path: str | Path) -> list[str]:
    """
    Validate every row in *path* (verifier_results.jsonl).

    Handles blank lines and JSON decode errors without raising.
    Accumulates all errors across every row before returning.

    Returns
    -------
    list[str]  validation error messages; empty list means the file is valid.
    """
    errors: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {line_no}: JSON decode error: {exc}")
                continue
            errors.extend(validate_result_row(raw, line_no=line_no))
    return errors


def load_verifier_results(path: str | Path) -> list[VerifierResult]:
    """
    Load verifier results from *path*, raising ``ValueError`` on the first
    invalid row.

    Parameters
    ----------
    path : str | Path  path to verifier_results.jsonl

    Returns
    -------
    list[VerifierResult]

    Raises
    ------
    ValueError  if any row fails validation (first error reported)
    """
    results: list[VerifierResult] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_no}: JSON decode error: {exc}") from exc
            row_errors = validate_result_row(raw, line_no=line_no)
            if row_errors:
                raise ValueError(row_errors[0])
            results.append(
                VerifierResult(
                    spec_id=raw["spec_id"],
                    rollout_id=raw["rollout_id"],
                    environment=raw["environment"],
                    level=raw["level"],
                    verdict=raw["verdict"],
                    runtime_seconds=raw["runtime_seconds"],
                    robustness_margin=raw.get("robustness_margin"),
                    net_robustness=raw.get("net_robustness"),
                    witness_rollout_id=raw.get("witness_rollout_id"),
                    inconclusive_reason=raw.get("inconclusive_reason"),
                    extra_info=raw.get("extra_info"),
                )
            )
    return results

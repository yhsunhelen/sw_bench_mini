"""
CLI: run the naive verifier on a benchmark output directory.

Usage
-----
    python -m sw_bench_mini.cli.run_verifier --run-dir outputs/run_002

Reads:
  <run-dir>/proposition_traces.jsonl
  <run-dir>/specs_used.yaml  (to extract per-spec params)

Writes:
  <run-dir>/verifier_results.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from sw_bench_mini.verifier.naive_verifier import verify_all


def _load_spec_params(specs_used_path: Path) -> dict[str, dict]:
    with open(specs_used_path, "r", encoding="utf-8") as f:
        specs = yaml.safe_load(f)
    return {s["id"]: s.get("params", {}) for s in (specs or [])}


def _load_traces(traces_path: Path) -> list[dict]:
    traces = []
    with open(traces_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                traces.append(json.loads(line))
    return traces


def main() -> None:
    parser = argparse.ArgumentParser(description="Run naive LTL/STL verifier on benchmark output.")
    parser.add_argument("--run-dir", required=True, help="Path to benchmark output directory")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    traces_path = run_dir / "proposition_traces.jsonl"
    specs_path = run_dir / "specs_used.yaml"
    output_path = run_dir / "verifier_results.jsonl"

    if not traces_path.exists():
        raise FileNotFoundError(f"Not found: {traces_path}")

    print(f"Loading traces from {traces_path} ...")
    traces = _load_traces(traces_path)
    print(f"  {len(traces)} (rollout, spec) pairs loaded.")

    spec_params = _load_spec_params(specs_path) if specs_path.exists() else {}

    print("Running verifier ...")
    results = verify_all(traces, spec_params=spec_params)

    with open(output_path, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")

    print(f"Wrote {len(results)} results to {output_path}")

    # Quick summary
    from collections import Counter
    for spec_id in sorted({r["spec_id"] for r in results}):
        counts = Counter(r["verdict"] for r in results if r["spec_id"] == spec_id)
        total = sum(counts.values())
        viol = counts.get("VIOLATION", 0)
        print(f"  {spec_id}: {viol}/{total} VIOLATION ({100*viol/total:.1f}%)")


if __name__ == "__main__":
    main()

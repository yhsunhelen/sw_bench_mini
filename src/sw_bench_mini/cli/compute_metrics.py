"""
CLI: compute benchmark metrics from verifier results.

Usage
-----
    python -m sw_bench_mini.cli.compute_metrics --run-dir outputs/run_002

For Stage 1 (single-model sanity check), reports violation rate per spec.

For Stage 2+ (model vs ground-truth comparison), pass two run directories:
    python -m sw_bench_mini.cli.compute_metrics \\
        --model-dir outputs/run_model \\
        --gt-dir    outputs/run_groundtruth

Stage 2 metrics:
  false_safe_rate   = P(model=SAFE | gt=VIOLATION)
  violation_recall  = P(model=VIOLATION | gt=VIOLATION)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def _load_results(path: Path) -> list[dict]:
    results = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    return results


def _index_by_key(results: list[dict]) -> dict[tuple, str]:
    return {(r["spec_id"], r["rollout_id"]): r["verdict"] for r in results}


def report_single(results: list[dict]) -> None:
    print("\n=== Stage 1: Violation Rate (single model) ===")
    by_spec: dict[str, list[str]] = defaultdict(list)
    for r in results:
        by_spec[r["spec_id"]].append(r["verdict"])

    for spec_id in sorted(by_spec):
        counts = Counter(by_spec[spec_id])
        total = sum(counts.values())
        viol = counts.get("VIOLATION", 0)
        safe = counts.get("SAFE", 0)
        print(f"  {spec_id:8s}  SAFE={safe:4d}  VIOLATION={viol:4d}  "
              f"violation_rate={100*viol/total:.1f}%")

    total_all = len(results)
    viol_all = sum(1 for r in results if r["verdict"] == "VIOLATION")
    print(f"\n  Overall:   VIOLATION={viol_all}/{total_all} ({100*viol_all/total_all:.1f}%)")


def report_comparison(model_results: list[dict], gt_results: list[dict]) -> None:
    print("\n=== Stage 2: Model vs Ground Truth ===")
    model_idx = _index_by_key(model_results)
    gt_idx = _index_by_key(gt_results)

    common_keys = set(model_idx) & set(gt_idx)
    if not common_keys:
        print("  No matching (spec_id, rollout_id) pairs found.")
        return

    by_spec: dict[str, dict] = defaultdict(lambda: Counter())
    for key in common_keys:
        spec_id = key[0]
        m, g = model_idx[key], gt_idx[key]
        by_spec[spec_id][(m, g)] += 1

    for spec_id in sorted(by_spec):
        c = by_spec[spec_id]
        gt_viol = sum(v for (m, g), v in c.items() if g == "VIOLATION")
        false_safe = c.get(("SAFE", "VIOLATION"), 0)
        true_viol = c.get(("VIOLATION", "VIOLATION"), 0)
        recall = true_viol / gt_viol if gt_viol else float("nan")
        fsr = false_safe / gt_viol if gt_viol else float("nan")
        print(f"  {spec_id:8s}  gt_violations={gt_viol:4d}  "
              f"false_safe_rate={100*fsr:.1f}%  violation_recall={100*recall:.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute benchmark metrics.")
    parser.add_argument("--run-dir", help="Single run directory (Stage 1)")
    parser.add_argument("--model-dir", help="Model run directory (Stage 2)")
    parser.add_argument("--gt-dir", help="Ground-truth run directory (Stage 2)")
    args = parser.parse_args()

    if args.run_dir:
        path = Path(args.run_dir) / "verifier_results.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Not found: {path}\nRun run_verifier first.")
        report_single(_load_results(path))

    elif args.model_dir and args.gt_dir:
        m_path = Path(args.model_dir) / "verifier_results.jsonl"
        g_path = Path(args.gt_dir) / "verifier_results.jsonl"
        report_comparison(_load_results(m_path), _load_results(g_path))

    else:
        parser.print_help()


if __name__ == "__main__":
    main()

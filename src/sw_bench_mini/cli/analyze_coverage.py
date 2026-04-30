"""
CLI: compute rollout coverage statistics for a benchmark run.

Usage
-----
    python -m sw_bench_mini.cli.analyze_coverage --run-dir outputs/run_002

Prerequisites
-------------
    1. python -m sw_bench_mini.cli.run_benchmark  --config ... --output <run-dir>
    2. python -m sw_bench_mini.cli.run_verifier   --run-dir <run-dir>
    3. python -m sw_bench_mini.cli.analyze_coverage --run-dir <run-dir>

Output
------
    <run-dir>/coverage_summary.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from sw_bench_mini.verifier.coverage_analyzer import analyze


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute rollout coverage statistics for a benchmark run."
    )
    parser.add_argument("--run-dir", required=True, help="Benchmark output directory")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    summary = analyze(run_dir)

    out_path = run_dir / "coverage_summary.yaml"
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump(summary, f, sort_keys=False, allow_unicode=True, default_flow_style=False)

    print(f"Coverage summary written to {out_path}\n")
    _print_summary(summary)


def _print_summary(s: dict) -> None:
    N = s["num_rollouts"]
    cov = s["rollout_coverage"]

    print(f"=== Rollout Coverage  (N={N}) ===")

    bool_labels = {
        "ever_in_zone_A":    "Ever in zone A      ",
        "ever_in_zone_B":    "Ever in zone B      ",
        "ever_in_zone_C":    "Ever in zone C      ",
        "ever_goal_reached": "Ever goal reached   ",
        "ever_in_hazard":    "Ever in hazard      ",
        "ever_near_hazard":  "Ever near hazard    ",
    }
    for key, label in bool_labels.items():
        if key in cov:
            c = cov[key]
            print(f"  {label}: {c['count']:4d} / {N}  ({c['pct']:.1f}%)")

    print()
    int_labels = {
        "hazard_count":              "Hazard steps (mean/max)    ",
        "near_hazard_count":         "Near-hazard steps (mean/max)",
        "fast_count":                "Fast steps (mean/max)      ",
        "near_obs_count":            "Near-obs steps (mean/max)  ",
        "max_near_hazard_run":       "Max near-hazard run (mean/max)",
        "near_hazard_episode_count": "Near-hazard episodes (mean/max)",
        "patrol_A_max_gap":          "Patrol A max gap (mean/max)",
        "patrol_B_max_gap":          "Patrol B max gap (mean/max)",
        "patrol_C_max_gap":          "Patrol C max gap (mean/max)",
    }
    for key, label in int_labels.items():
        if key in cov:
            c = cov[key]
            print(f"  {label}: mean={c['mean']:.1f}  max={c['max']}")

    sa = s.get("spec_analysis", {})
    if not sa:
        return

    print()
    print("=== Spec Analysis ===")
    for sid, data in sorted(sa.items()):
        print(f"\n  {sid}")
        print(
            f"    SAFE={data['safe']}  VIOLATION={data['violations']}  "
            f"INCONCLUSIVE={data.get('inconclusive', 0)}  "
            f"({data['violation_rate_pct']:.1f}% violation)"
        )
        if "violation_breakdown" in data:
            print("    Violation breakdown:")
            for cause, count in sorted(data["violation_breakdown"].items()):
                print(f"      {cause}: {count}")
        if "failed_component_counts" in data:
            print("    Failed components (among violations):")
            for comp, count in sorted(data["failed_component_counts"].items()):
                print(f"      {comp}: {count}")
        if "failed_stage_counts" in data:
            print("    Failed stage (among violations):")
            for stage, count in sorted(data["failed_stage_counts"].items()):
                print(f"      stage {stage}: {count}")


if __name__ == "__main__":
    main()

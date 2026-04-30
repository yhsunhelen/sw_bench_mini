"""CLI: run the benchmark and export output files."""
import argparse
from pathlib import Path

from sw_bench_mini.core.config_loader import load_config
from sw_bench_mini.core.spec_loader import build_registry, load_spec_file
from sw_bench_mini.core.validation import validate_registry
from sw_bench_mini.envs.safety_pointgoal2_adapter import SafetyPointGoal2Adapter
from sw_bench_mini.rollout.rollout_exporter import (
    export_environment_metadata,
    export_manifest,
    export_proposition_traces,
    export_rollouts_npz,
    export_specs_used,
)
from sw_bench_mini.rollout.rollout_runner import build_proposition_traces, run_rollouts
from sw_bench_mini.routing.spec_router import SpecRouter
from sw_bench_mini.world_models.random_world_model import RandomWorldModelAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SW-Bench-Mini benchmark.")
    parser.add_argument("--config", default="configs/benchmark_main.yaml")
    parser.add_argument("--output", default="outputs/run_001",
                        help="Output directory for benchmark results.")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load config and validate specs
    # ------------------------------------------------------------------
    cfg = load_config(args.config)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[benchmark] config     : {args.config}")
    print(f"[benchmark] output     : {out}/")
    print(f"[benchmark] version    : {cfg.version}")

    registry = build_registry(cfg.spec_files)
    errors = validate_registry(registry, cfg.enabled_spec_ids)
    if errors:
        for e in errors:
            print(f"[ERROR] {e}")
        raise SystemExit(1)

    router = SpecRouter(registry.specs)
    enabled_specs = router.get_enabled(cfg.enabled_spec_ids)
    print(f"[benchmark] specs      : {cfg.enabled_spec_ids}")

    # Thresholds are environment-specific; load them from every spec file.
    thresholds_by_env: dict[str, dict] = {}
    for spec_file in cfg.spec_files:
        raw = load_spec_file(spec_file)
        env = raw.get("environment", "")
        if env and "thresholds" in raw:
            thresholds_by_env[env] = raw["thresholds"]

    # ------------------------------------------------------------------
    # Generate rollouts
    # ------------------------------------------------------------------
    env_adapter = SafetyPointGoal2Adapter()
    world_model = RandomWorldModelAdapter()
    rc = cfg.rollout
    print(
        f"[benchmark] rollouts   : {rc.num_rollouts}  "
        f"horizon: {rc.horizon}  seed: {rc.seed}"
    )

    records = run_rollouts(
        adapter=world_model,
        action_bounds=env_adapter.get_action_space_bounds(),
        num_rollouts=rc.num_rollouts,
        horizon=rc.horizon,
        seed=rc.seed,
    )
    print(f"[benchmark] generated {len(records)} rollouts")

    # ------------------------------------------------------------------
    # Extract proposition traces
    # ------------------------------------------------------------------
    traces = build_proposition_traces(records, enabled_specs, thresholds_by_env)
    print(f"[benchmark] extracted {len(traces)} proposition traces")

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    export_rollouts_npz(records, out / "rollouts.npz")
    export_proposition_traces(traces, out / "proposition_traces.jsonl")
    export_specs_used(enabled_specs, out / "specs_used.yaml")

    env_metadata = {**env_adapter.get_metadata(), "horizon": rc.horizon}
    export_environment_metadata(env_metadata, out / "environment_metadata.yaml")

    export_manifest(
        {
            "benchmark_name": cfg.benchmark_name,
            "version": cfg.version,
            "world_model_adapter": cfg.world_model_default_adapter,
            "environment": cfg.enabled_environments[0],
            "enabled_specs": cfg.enabled_spec_ids,
            "num_rollouts": rc.num_rollouts,
            "horizon": rc.horizon,
            "seed": rc.seed,
        },
        out / "benchmark_manifest.yaml",
    )

    print(f"[benchmark] complete. Outputs written to {out}/")


if __name__ == "__main__":
    main()

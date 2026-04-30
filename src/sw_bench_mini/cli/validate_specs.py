"""CLI: validate all spec files against benchmark_main.yaml rules."""
import argparse

from sw_bench_mini.core.config_loader import load_config
from sw_bench_mini.core.spec_loader import build_registry
from sw_bench_mini.core.validation import validate_registry


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate SW-Bench-Mini spec files.")
    parser.add_argument("--config", default="configs/benchmark_main.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    registry = build_registry(cfg.spec_files)
    errors = validate_registry(registry, cfg.enabled_spec_ids)

    if errors:
        for e in errors:
            print(f"[FAIL] {e}")
        raise SystemExit(1)

    print(f"All {len(cfg.enabled_spec_ids)} enabled specs valid.")


if __name__ == "__main__":
    main()

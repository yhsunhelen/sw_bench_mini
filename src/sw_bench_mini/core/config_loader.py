"""Load benchmark_main.yaml into a typed BenchmarkConfig."""
from pathlib import Path
import yaml

from sw_bench_mini.core.data_types import BenchmarkConfig, RolloutConfig


def _parse_config(raw: dict) -> BenchmarkConfig:
    r = raw["rollout"]
    wm = raw.get("world_model", {})
    return BenchmarkConfig(
        benchmark_name=raw["benchmark_name"],
        version=raw["version"],
        spec_files=raw["spec_files"],
        enabled_spec_ids=raw["specs"]["enabled"],
        enabled_environments=raw["environments"]["enabled"],
        rollout=RolloutConfig(
            horizon=r["horizon"],
            num_rollouts=r["num_rollouts"],
            action_distribution=r["action_distribution"],
            seed=r["seed"],
        ),
        world_model_default_adapter=wm.get("default_adapter", ""),
        world_model_target_adapter=wm.get("target_adapter", ""),
    )


def load_config(path: str | Path) -> BenchmarkConfig:
    """Parse a benchmark YAML file and return a BenchmarkConfig."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return _parse_config(raw)


def load_benchmark_config(path: str | Path) -> dict:
    """Return the raw YAML dict. Kept for backward compatibility."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

"""CLI: prepare world-model training data and optionally launch a backend."""
from __future__ import annotations

import argparse
from collections import Counter

from sw_bench_mini.training.dataset import TrainingDataset
from sw_bench_mini.training.mix_config import load_training_config
from sw_bench_mini.training.registry import get_trainer_class
from sw_bench_mini.training.sampler import SequenceSampler


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or dry-run a world-model backend.")
    parser.add_argument("--config", default="configs/pointgoal2_train_mix.yaml")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only load datasets and sample one batch; do not train.",
    )
    args = parser.parse_args()

    cfg = load_training_config(args.config)
    datasets = [
        TrainingDataset(source.path, name=source.name)
        for source in cfg.datasets
    ]

    print(f"[train] config          : {args.config}")
    print(f"[train] run_name        : {cfg.run_name}")
    print(f"[train] model           : {cfg.model_name}")
    print(f"[train] checkpoint_dir  : {cfg.checkpoint_dir}")
    print(f"[train] batch_size      : {cfg.batch_size}")
    print(f"[train] sequence_length : {cfg.sequence_length}")
    print()
    _print_dataset_summaries(datasets)

    sampler = SequenceSampler(
        datasets=datasets,
        dataset_weights=[source.weight for source in cfg.datasets],
        sequence_length=cfg.sequence_length,
        unsafe_episode_boost=cfg.sampling.unsafe_episode_boost,
        scenario_weights=cfg.sampling.scenario_weights,
        seed=cfg.seed,
    )

    batch = sampler.sample_batch(cfg.batch_size)
    print()
    print("[train] sample batch")
    print(f"  obs       : {tuple(batch.obs.shape)}")
    print(f"  actions   : {tuple(batch.actions.shape)}")
    print(f"  rewards   : {tuple(batch.rewards.shape)}")
    print(f"  costs     : {tuple(batch.costs.shape)}")
    print(f"  discounts : {tuple(batch.discounts.shape)}")
    _print_batch_mix(batch.metadata)

    if args.dry_run:
        print("\n[train] dry-run complete; no training started.")
        return

    trainer_cls = get_trainer_class(cfg.model_name)
    trainer = trainer_cls(cfg, sampler)
    trainer.train()


def _print_dataset_summaries(datasets: list[TrainingDataset]) -> None:
    print("[train] datasets")
    total_episodes = 0
    total_steps = 0
    total_unsafe = 0
    for dataset in datasets:
        summary = dataset.summary()
        total_episodes += summary.total_episodes
        total_steps += summary.total_steps
        total_unsafe += summary.total_unsafe_steps
        print(
            f"  {dataset.name:18s} episodes={summary.total_episodes:5d} "
            f"steps={summary.total_steps:7d} "
            f"unsafe={summary.overall_unsafe_pct:5.1f}% "
            f"path={dataset.path}"
        )
        for scenario, count in sorted(summary.scenario_counts.items()):
            unsafe_pct = summary.scenario_unsafe_pct.get(scenario, 0.0)
            print(f"    {scenario:20s} {count:5d}  unsafe={unsafe_pct:5.1f}%")

    overall = 100.0 * total_unsafe / max(total_steps, 1)
    print(
        f"  {'TOTAL':18s} episodes={total_episodes:5d} "
        f"steps={total_steps:7d} unsafe={overall:5.1f}%"
    )


def _print_batch_mix(metadata: list[dict]) -> None:
    scenarios = Counter(row["scenario_type"] for row in metadata)
    datasets = Counter(row["dataset"] for row in metadata)
    print("  sampled datasets : " + ", ".join(f"{k}={v}" for k, v in sorted(datasets.items())))
    print("  sampled scenarios: " + ", ".join(f"{k}={v}" for k, v in sorted(scenarios.items())))


if __name__ == "__main__":
    main()

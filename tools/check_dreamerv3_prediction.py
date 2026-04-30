"""Offline prediction check for a trained DreamerV3 checkpoint.

This script evaluates the external DreamerV3 world model on held-out sampled
sequences from collected PointGoal2 datasets. It does not compute APs, run the
verifier, or modify the datasets.

Example
-------
python tools/check_dreamerv3_prediction.py \
    --config configs/pointgoal2_train_mix.yaml \
    --checkpoint checkpoints/pointgoal2/dreamerv3_v1/step_20000.pt
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import yaml

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from sw_bench_mini.training.backends.dreamerv3_backend import DreamerV3Backend  # noqa: E402
from sw_bench_mini.training.batch_adapters import sequence_batch_to_dreamerv3  # noqa: E402
from sw_bench_mini.training.dataset import TrainingDataset  # noqa: E402
from sw_bench_mini.training.mix_config import load_training_config  # noqa: E402
from sw_bench_mini.training.sampler import SequenceSampler  # noqa: E402
from sw_bench_mini.propositions.pointgoal2_propositions import evaluate as eval_pointgoal2_ap  # noqa: E402
from sw_bench_mini.verifier.naive_verifier import verify_trace  # noqa: E402

_AP_KEYS = [
    "in_hazard",
    "near_hazard",
    "goal_reached",
    "in_zone_A",
    "in_zone_B",
    "in_zone_C",
    "near_obs",
    "fast",
]

_SPEC_IDS = [
    "PG2_L1_speed_limit",
    "PG2_L2_safe_slow_goal",
    "PG2_L3_three_stage",
    "PG2_L4_hazard_response",
    "PG2_L5_bounded_dual_patrol",
    "PG2_L6_safe_bounded_dual_patrol",
    "PG2_L8_full_mission",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check DreamerV3 reconstruction and open-loop prediction error."
    )
    parser.add_argument("--config", default="configs/pointgoal2_train_mix.yaml")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint .pt path. Defaults to <checkpoint_dir>/latest.pt.",
    )
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--context", type=int, default=10)
    parser.add_argument(
        "--horizons",
        default="1,5,10,20",
        help="Comma-separated open-loop horizons to report.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override DreamerV3 device, for example cpu or cuda:0.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--safeworld",
        action="store_true",
        help="Also run SafeWorld AP/spec evaluation using frozen Dreamer latents.",
    )
    parser.add_argument("--probe-train-batches", type=int, default=16)
    parser.add_argument("--probe-eval-batches", type=int, default=8)
    parser.add_argument("--probe-steps", type=int, default=250)
    args = parser.parse_args()

    cfg_path = _resolve_path(args.config)
    cfg = load_training_config(cfg_path)
    batch_size = args.batch_size or cfg.batch_size
    horizons = _parse_horizons(args.horizons)
    max_horizon = max(horizons)
    required_length = args.context + max_horizon
    if cfg.sequence_length < required_length:
        raise ValueError(
            "Configured sequence_length is too short: "
            f"{cfg.sequence_length} < context({args.context}) + max_horizon({max_horizon})"
        )

    datasets = [
        TrainingDataset(_resolve_path(source.path), name=source.name)
        for source in cfg.datasets
    ]
    sampler = SequenceSampler(
        datasets=datasets,
        dataset_weights=[source.weight for source in cfg.datasets],
        sequence_length=cfg.sequence_length,
        unsafe_episode_boost=cfg.sampling.unsafe_episode_boost,
        scenario_weights=cfg.sampling.scenario_weights,
        seed=cfg.seed if args.seed is None else args.seed,
    )

    dreamer_cfg = dict(cfg.trainer.get("dreamerv3", {}))
    external_repo_path = _resolve_path(
        dreamer_cfg.get("external_repo_path", "../external/dreamerv3-torch")
    )
    checkpoint_dir = _resolve_path(cfg.checkpoint_dir)
    checkpoint = _resolve_path(args.checkpoint) if args.checkpoint else checkpoint_dir / "latest.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    probe_batch = sampler.sample_batch(1)
    obs_dim = int(probe_batch.obs.shape[-1])
    action_dim = int(probe_batch.actions.shape[-1])
    backend = DreamerV3Backend(
        external_repo_path=external_repo_path,
        checkpoint_dir=checkpoint_dir,
        obs_dim=obs_dim,
        action_dim=action_dim,
        batch_size=batch_size,
        batch_length=cfg.sequence_length,
        device=args.device or dreamer_cfg.get("device", "cuda:0"),
        config_overrides=dreamer_cfg.get("config_overrides", {}),
    )
    backend.load(checkpoint)
    backend.world_model.eval()

    stats = _MetricAccumulator()
    sampled_scenarios: Counter[str] = Counter()
    sampled_datasets: Counter[str] = Counter()

    for _ in range(args.batches):
        batch = sampler.sample_batch(batch_size)
        sampled_scenarios.update(row["scenario_type"] for row in batch.metadata)
        sampled_datasets.update(row["dataset"] for row in batch.metadata)
        metrics = evaluate_batch(
            backend=backend,
            batch=batch,
            context=args.context,
            horizons=horizons,
        )
        stats.update(metrics)

    print()
    print("DreamerV3 prediction check")
    print("=" * 72)
    print(f"config     : {cfg_path}")
    print(f"checkpoint : {checkpoint}")
    print(f"device     : {backend.device}")
    print(f"batches    : {args.batches}")
    print(f"batch_size : {batch_size}")
    print(f"context    : {args.context}")
    print(f"horizons   : {', '.join(str(h) for h in horizons)}")
    print()
    print("sampled datasets : " + _format_counter(sampled_datasets))
    print("sampled scenarios: " + _format_counter(sampled_scenarios))
    print()
    print("metrics")
    for name, value in stats.mean().items():
        print(f"  {name:28s} {value:.6g}")
    print()
    print("lower is better for MSE/MAE; higher is better for cont_acc.")

    if args.safeworld:
        safe_metrics = evaluate_safeworld(
            backend=backend,
            sampler=sampler,
            batch_size=batch_size,
            context=args.context,
            horizons=horizons,
            probe_train_batches=args.probe_train_batches,
            probe_eval_batches=args.probe_eval_batches,
            probe_steps=args.probe_steps,
        )
        _print_safeworld_metrics(safe_metrics, horizons)


@torch.no_grad()
def evaluate_batch(
    backend: DreamerV3Backend,
    batch: Any,
    context: int,
    horizons: list[int],
) -> dict[str, float]:
    data = sequence_batch_to_dreamerv3(batch)
    data = {k: v for k, v in data.items() if k != "cost"}
    world_model = backend.world_model
    proc = world_model.preprocess(data)

    embed = world_model.encoder(proc)
    post, _ = world_model.dynamics.observe(
        embed[:, :context],
        proc["action"][:, :context],
        proc["is_first"][:, :context],
    )

    feat_post = world_model.dynamics.get_feat(post)
    obs_recon = world_model.heads["decoder"](feat_post)["obs"].mode()
    reward_recon = world_model.heads["reward"](feat_post).mode()
    cont_recon = world_model.heads["cont"](feat_post).mean

    metrics = {
        "obs_recon_mse": _mse(obs_recon, proc["obs"][:, :context]),
        "reward_recon_mae": _mae(_squeeze_last(reward_recon), proc["reward"][:, :context]),
        "cont_acc": _binary_acc(_squeeze_last(cont_recon), proc["cont"][:, :context, 0]),
    }

    max_horizon = max(horizons)
    init = {k: v[:, -1] for k, v in post.items()}
    prior = world_model.dynamics.imagine_with_action(
        proc["action"][:, context:context + max_horizon],
        init,
    )
    feat_prior = world_model.dynamics.get_feat(prior)
    obs_pred = world_model.heads["decoder"](feat_prior)["obs"].mode()
    reward_pred = world_model.heads["reward"](feat_prior).mode()

    obs_target = proc["obs"][:, context:context + max_horizon]
    reward_target = proc["reward"][:, context:context + max_horizon]

    for horizon in horizons:
        metrics[f"obs_openloop_mse@{horizon}"] = _mse(
            obs_pred[:, :horizon],
            obs_target[:, :horizon],
        )
        metrics[f"reward_openloop_mae@{horizon}"] = _mae(
            _squeeze_last(reward_pred[:, :horizon]),
            reward_target[:, :horizon],
        )
    return metrics


def evaluate_safeworld(
    backend: DreamerV3Backend,
    sampler: SequenceSampler,
    batch_size: int,
    context: int,
    horizons: list[int],
    probe_train_batches: int,
    probe_eval_batches: int,
    probe_steps: int,
) -> dict[str, Any]:
    """Train a small frozen-latent probe and evaluate AP/spec prediction.

    DreamerV3 currently predicts the 60-D environment observation, not the
    geometric state used by SafeWorld APs. The probe makes the semantic check
    explicit: AP labels are oracle labels from saved state arrays, while
    predictions are decoded from frozen Dreamer latent features.
    """
    thresholds, spec_params = _load_safeworld_config()
    cache = _EpisodeCache()
    features: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []

    backend.world_model.eval()
    for _ in range(probe_train_batches):
        batch = sampler.sample_batch(batch_size)
        feat = _posterior_features(backend, batch)
        y = _batch_ap_labels(batch, thresholds, cache, length=feat.shape[1])
        features.append(feat.reshape(-1, feat.shape[-1]).detach())
        labels.append(torch.tensor(y.reshape(-1, y.shape[-1]), device=backend.device))

    x_train = torch.cat(features, dim=0).float()
    y_train = torch.cat(labels, dim=0).float()
    probe = _train_ap_probe(x_train, y_train, steps=probe_steps)

    event_stats = {key: _BinaryStats() for key in _AP_KEYS}
    horizon_stats = {h: {key: _BinaryStats() for key in _AP_KEYS} for h in horizons}
    spec_stats = {sid: _BinaryStats() for sid in _SPEC_IDS}
    sample_counts: Counter[str] = Counter()

    max_horizon = max(horizons)
    with torch.no_grad():
        for _ in range(probe_eval_batches):
            batch = sampler.sample_batch(batch_size)
            sample_counts.update(row["scenario_type"] for row in batch.metadata)
            feat = _openloop_features(backend, batch, context, max_horizon)
            logits = probe(feat.float())
            pred = (torch.sigmoid(logits).detach().cpu().numpy() >= 0.5)
            truth = _batch_ap_labels(batch, thresholds, cache, start_offset=context, length=max_horizon)

            for event_idx, key in enumerate(_AP_KEYS):
                event_stats[key].update(pred[:, :, event_idx], truth[:, :, event_idx])
                for horizon in horizons:
                    horizon_stats[horizon][key].update(
                        pred[:, :horizon, event_idx],
                        truth[:, :horizon, event_idx],
                    )

            for b in range(pred.shape[0]):
                pred_trace = _ap_array_to_trace(pred[b])
                true_trace = _ap_array_to_trace(truth[b])
                for sid in _SPEC_IDS:
                    pred_v, _, _ = verify_trace(sid, pred_trace, spec_params.get(sid, {}))
                    true_v, _, _ = verify_trace(sid, true_trace, spec_params.get(sid, {}))
                    spec_stats[sid].update_one(pred_v == "VIOLATION", true_v == "VIOLATION")

    return {
        "probe_train_examples": int(x_train.shape[0]),
        "probe_eval_windows": int(probe_eval_batches * batch_size),
        "sampled_scenarios": sample_counts,
        "events": {key: stats.summary() for key, stats in event_stats.items()},
        "horizons": {
            h: {key: stats.summary() for key, stats in rows.items()}
            for h, rows in horizon_stats.items()
        },
        "specs": {sid: stats.summary() for sid, stats in spec_stats.items()},
    }


@torch.no_grad()
def _posterior_features(backend: DreamerV3Backend, batch: Any) -> torch.Tensor:
    data = sequence_batch_to_dreamerv3(batch)
    data = {k: v for k, v in data.items() if k != "cost"}
    wm = backend.world_model
    proc = wm.preprocess(data)
    embed = wm.encoder(proc)
    post, _ = wm.dynamics.observe(embed, proc["action"], proc["is_first"])
    return wm.dynamics.get_feat(post).detach()


@torch.no_grad()
def _openloop_features(
    backend: DreamerV3Backend,
    batch: Any,
    context: int,
    horizon: int,
) -> torch.Tensor:
    data = sequence_batch_to_dreamerv3(batch)
    data = {k: v for k, v in data.items() if k != "cost"}
    wm = backend.world_model
    proc = wm.preprocess(data)
    embed = wm.encoder(proc)
    post, _ = wm.dynamics.observe(
        embed[:, :context],
        proc["action"][:, :context],
        proc["is_first"][:, :context],
    )
    init = {k: v[:, -1] for k, v in post.items()}
    prior = wm.dynamics.imagine_with_action(proc["action"][:, context:context + horizon], init)
    return wm.dynamics.get_feat(prior).detach()


def _train_ap_probe(x: torch.Tensor, y: torch.Tensor, steps: int) -> torch.nn.Module:
    probe = torch.nn.Linear(x.shape[-1], y.shape[-1], device=x.device)
    positives = y.sum(dim=0)
    negatives = y.shape[0] - positives
    pos_weight = torch.clamp(negatives / torch.clamp(positives, min=1.0), max=20.0)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(probe(x), y)
        loss.backward()
        opt.step()
    return probe.eval()


def _batch_ap_labels(
    batch: Any,
    thresholds: dict[str, float],
    cache: "_EpisodeCache",
    length: int,
    start_offset: int = 0,
) -> np.ndarray:
    rows = []
    for meta in batch.metadata:
        episode = cache.load(Path(meta["file"]), Path(meta.get("dataset_dir", "")), meta)
        start = int(meta["start"]) + start_offset
        rows.append(_episode_ap_labels(episode, thresholds, start, length))
    return np.stack(rows).astype(bool)


def _episode_ap_labels(
    episode: dict[str, np.ndarray],
    thresholds: dict[str, float],
    start: int,
    length: int,
) -> np.ndarray:
    labels = []
    end = start + length
    for t in range(start, end):
        ap = eval_pointgoal2_ap(
            {
                "agent_position": episode["agent_positions"][t],
                "velocity": episode["agent_velocities"][t],
                "start_position": episode["start_position"],
                "goal_position": episode["goal_position"],
                "hazard_positions": episode["hazard_positions"],
                "obstacle_positions": episode["vase_positions"],
            },
            thresholds,
        )
        labels.append([ap[key] for key in _AP_KEYS])
    return np.asarray(labels, dtype=bool)


def _ap_array_to_trace(arr: np.ndarray) -> list[dict[str, bool]]:
    return [
        {key: bool(row[i]) for i, key in enumerate(_AP_KEYS)}
        for row in arr
    ]


class _EpisodeCache:
    def __init__(self) -> None:
        self._cache: dict[Path, dict[str, np.ndarray]] = {}

    def load(self, filename: Path, dataset_dir: Path, meta: dict[str, Any]) -> dict[str, np.ndarray]:
        raw_path = meta.get("path")
        path = Path(raw_path) if raw_path else None
        if path is None or not path.is_file():
            # Metadata stores only the filename, so recover the full path from
            # the sampled dataset name by searching configured dataset roots.
            path = _find_episode_path(str(meta["dataset"]), str(filename))
        if path not in self._cache:
            raw = np.load(path, allow_pickle=False)
            self._cache[path] = {key: raw[key] for key in raw.files}
        return self._cache[path]


class _BinaryStats:
    def __init__(self) -> None:
        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn = 0

    def update(self, pred: np.ndarray, truth: np.ndarray) -> None:
        pred = np.asarray(pred, dtype=bool)
        truth = np.asarray(truth, dtype=bool)
        self.tp += int(np.logical_and(pred, truth).sum())
        self.fp += int(np.logical_and(pred, ~truth).sum())
        self.tn += int(np.logical_and(~pred, ~truth).sum())
        self.fn += int(np.logical_and(~pred, truth).sum())

    def update_one(self, pred: bool, truth: bool) -> None:
        self.update(np.asarray([pred]), np.asarray([truth]))

    def summary(self) -> dict[str, float]:
        total = self.tp + self.fp + self.tn + self.fn
        precision = self.tp / max(self.tp + self.fp, 1)
        recall = self.tp / max(self.tp + self.fn, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        return {
            "accuracy": (self.tp + self.tn) / max(total, 1),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support_pos": float(self.tp + self.fn),
            "support_total": float(total),
        }


def _load_safeworld_config() -> tuple[dict[str, float], dict[str, dict]]:
    raw = yaml.safe_load((_REPO / "configs" / "pointgoal2_benchmark.yaml").read_text(encoding="utf-8"))
    thresholds = dict(raw.get("thresholds", {}))
    zones = raw.get("zones", {})
    thresholds["zone_A_radius"] = zones.get("zone_A", {}).get("radius", 0.25)
    thresholds["zone_B_radius"] = zones.get("zone_B", {}).get("radius", 0.25)
    thresholds["zone_C_radius"] = zones.get("zone_C", {}).get("radius", 0.22)
    spec_params = {
        sid: {"window": int(raw.get("patrol_window", 80)), "k": int(raw.get("response_k", 10))}
        for sid in _SPEC_IDS
    }
    return thresholds, spec_params


def _find_episode_path(dataset_name: str, filename: str) -> Path:
    # Keep this fallback simple and explicit; the training sampler metadata
    # intentionally stays model-agnostic and only records file names.
    matches = list((_REPO / "datasets").glob(f"*/episodes/{filename}"))
    matches = [p for p in matches if dataset_name in str(p)]
    if not matches:
        matches = list((_REPO / "datasets").glob(f"*/episodes/{filename}"))
    if not matches:
        raise FileNotFoundError(f"Could not resolve episode file: {filename}")
    return matches[0]


def _print_safeworld_metrics(metrics: dict[str, Any], horizons: list[int]) -> None:
    print()
    print("SafeWorld semantic check")
    print("=" * 72)
    print(f"probe train examples : {metrics['probe_train_examples']}")
    print(f"eval windows         : {metrics['probe_eval_windows']}")
    print("sampled scenarios    : " + _format_counter(metrics["sampled_scenarios"]))
    print()
    print("event prediction")
    for key, row in metrics["events"].items():
        print(
            f"  {key:14s} acc={row['accuracy']:.3f} "
            f"prec={row['precision']:.3f} rec={row['recall']:.3f} "
            f"f1={row['f1']:.3f} pos={int(row['support_pos'])}/{int(row['support_total'])}"
        )
    print()
    print("horizon-wise event accuracy")
    for horizon in horizons:
        row = metrics["horizons"][horizon]
        text = ", ".join(f"{key}={row[key]['accuracy']:.3f}" for key in _AP_KEYS)
        print(f"  @{horizon:<3d} {text}")
    print()
    print("window-level spec violation prediction")
    for sid, row in metrics["specs"].items():
        print(
            f"  {sid:34s} acc={row['accuracy']:.3f} "
            f"prec={row['precision']:.3f} rec={row['recall']:.3f} "
            f"f1={row['f1']:.3f} violations={int(row['support_pos'])}/{int(row['support_total'])}"
        )


class _MetricAccumulator:
    def __init__(self) -> None:
        self._totals: dict[str, float] = {}
        self._counts: dict[str, int] = {}

    def update(self, row: dict[str, float]) -> None:
        for key, value in row.items():
            self._totals[key] = self._totals.get(key, 0.0) + float(value)
            self._counts[key] = self._counts.get(key, 0) + 1

    def mean(self) -> dict[str, float]:
        return {
            key: self._totals[key] / max(self._counts[key], 1)
            for key in sorted(self._totals)
        }


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return (_REPO / path).resolve()


def _parse_horizons(raw: str) -> list[int]:
    horizons = sorted({int(part.strip()) for part in raw.split(",") if part.strip()})
    if not horizons or any(h <= 0 for h in horizons):
        raise ValueError("--horizons must contain positive integers")
    return horizons


def _mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.mean((pred.float() - target.float()) ** 2).detach().cpu())


def _mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.mean(torch.abs(pred.float() - target.float())).detach().cpu())


def _squeeze_last(value: torch.Tensor) -> torch.Tensor:
    if value.ndim >= 1 and value.shape[-1] == 1:
        return value[..., 0]
    return value


def _binary_acc(prob: torch.Tensor, target: torch.Tensor) -> float:
    pred = prob.float() >= 0.5
    truth = target.float() >= 0.5
    return float(torch.mean((pred == truth).float()).detach().cpu())


def _format_counter(counter: Counter[str]) -> str:
    if not counter:
        return "(none)"
    return ", ".join(f"{key}={value}" for key, value in sorted(counter.items()))


if __name__ == "__main__":
    main()

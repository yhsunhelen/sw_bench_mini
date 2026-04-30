"""Wrapper around the external NM512/dreamerv3-torch implementation.

The external repository is kept outside this project and imported lazily. This
file adapts SW-Bench-Mini sequence batches to the external DreamerV3 world model
and behavior training API without copying external source code.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import importlib
import sys

import numpy as np
import torch
import yaml


class _BoxSpace:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape


class _DictSpace:
    def __init__(self, spaces: dict[str, _BoxSpace]) -> None:
        self.spaces = spaces


class DreamerV3Backend:
    """Thin backend wrapper for external dreamerv3-torch core modules."""

    def __init__(
        self,
        external_repo_path: str | Path,
        checkpoint_dir: str | Path,
        obs_dim: int,
        action_dim: int,
        batch_size: int,
        batch_length: int,
        device: str = "cuda:0",
        config_overrides: dict[str, Any] | None = None,
    ) -> None:
        self.external_repo_path = Path(external_repo_path)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.batch_size = int(batch_size)
        self.batch_length = int(batch_length)
        self.device = _resolve_device(device)
        self.config_overrides = config_overrides or {}

        if not self.external_repo_path.exists():
            raise FileNotFoundError(
                f"External DreamerV3 repo not found: {self.external_repo_path}"
            )

        with _external_import_path(self.external_repo_path):
            self._models = _import_external_module("models")

        self.config = self._build_config()
        self.obs_space = _DictSpace({
            "obs": _BoxSpace((self.obs_dim,)),
            # Present only to satisfy external preprocess(); ignored by config.
            "image": _BoxSpace((1, 1, 1)),
        })
        self.act_space = _BoxSpace((self.action_dim,))

        self.world_model = self._models.WorldModel(
            self.obs_space,
            self.act_space,
            step=0,
            config=self.config,
        ).to(self.device)
        self.task_behavior = self._models.ImagBehavior(
            self.config,
            self.world_model,
        ).to(self.device)
        self.update_count = 0

    def train_step(self, batch: dict[str, Any]) -> dict[str, float]:
        """Run one DreamerV3 world-model + imagination behavior update."""
        batch = {k: v for k, v in batch.items() if k != "cost"}
        post, _, metrics = self.world_model._train(batch)
        reward = lambda f, s, a: self.world_model.heads["reward"](
            self.world_model.dynamics.get_feat(s)
        ).mode()
        *_, behavior_metrics = self.task_behavior._train(post, reward)
        metrics.update(behavior_metrics)
        self.update_count += 1
        return {k: _to_float(v) for k, v in metrics.items()}

    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path) if path is not None else self.checkpoint_dir / "latest.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "world_model_state_dict": self.world_model.state_dict(),
                "task_behavior_state_dict": self.task_behavior.state_dict(),
                "update_count": self.update_count,
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
            },
            path,
        )
        return path

    def load(self, path: str | Path) -> None:
        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        except TypeError:
            checkpoint = torch.load(path, map_location=self.device)
        self.world_model.load_state_dict(checkpoint["world_model_state_dict"])
        self.task_behavior.load_state_dict(checkpoint["task_behavior_state_dict"])
        self.update_count = int(checkpoint.get("update_count", 0))

    def _build_config(self) -> SimpleNamespace:
        raw = _load_external_defaults(self.external_repo_path)
        _recursive_update(raw, {
            "device": self.device,
            "compile": False,
            "precision": 32,
            "video_pred_log": False,
            "batch_size": self.batch_size,
            "batch_length": self.batch_length,
            "num_actions": self.action_dim,
            "encoder": {"mlp_keys": "^obs$", "cnn_keys": "$^"},
            "decoder": {"mlp_keys": "^obs$", "cnn_keys": "$^"},
        })
        _recursive_update(raw, self.config_overrides)
        _coerce_known_types(raw)
        return SimpleNamespace(**raw)


def _load_external_defaults(repo: Path) -> dict[str, Any]:
    config_path = repo / "configs.yaml"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    merged: dict[str, Any] = {}
    _recursive_update(merged, raw["defaults"])
    # DMC proprio gives the external implementation the right low-dimensional
    # vector-observation defaults; we still override keys to `obs`.
    _recursive_update(merged, raw.get("dmc_proprio", {}))
    return merged


def _recursive_update(base: dict[str, Any], update: dict[str, Any]) -> None:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _recursive_update(base[key], value)
        else:
            base[key] = value


def _coerce_known_types(config: dict[str, Any]) -> None:
    """Normalize values that PyYAML may parse differently than ruamel."""
    float_keys = {
        "model_lr", "opt_eps", "weight_decay", "discount", "discount_lambda",
        "dyn_scale", "rep_scale", "kl_free", "unimix_ratio", "train_ratio",
        "expl_until", "expl_extr_scale", "expl_intr_scale", "imag_gradient_mix",
    }
    int_keys = {
        "steps", "eval_every", "log_every", "reset_every", "prefill",
        "dataset_size", "time_limit", "envs", "pretrain", "batch_size",
        "batch_length", "num_actions", "dyn_hidden", "dyn_deter",
        "dyn_stoch", "dyn_discrete", "dyn_rec_depth", "units",
        "imag_horizon", "disag_models", "disag_layers", "disag_units",
    }
    bool_keys = {
        "compile", "video_pred_log", "deterministic_run", "parallel",
        "debug", "reward_EMA", "norm", "eval_state_mean", "disag_log",
        "disag_action_cond",
    }
    for key in float_keys:
        if key in config:
            config[key] = float(config[key])
    for key in int_keys:
        if key in config:
            config[key] = int(float(config[key]))
    for key in bool_keys:
        if key in config and isinstance(config[key], str):
            config[key] = config[key].lower() == "true"

    for section in ("encoder", "decoder", "actor", "critic", "reward_head", "cont_head"):
        if isinstance(config.get(section), dict):
            for key, value in list(config[section].items()):
                if isinstance(value, str):
                    if _looks_float(value):
                        config[section][key] = float(value)
                    elif value.lower() in ("true", "false"):
                        config[section][key] = value.lower() == "true"


def _looks_float(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return any(ch.isdigit() for ch in value)


@contextmanager
def _external_import_path(path: Path):
    path_str = str(path)
    added = path_str not in sys.path
    if added:
        sys.path.insert(0, path_str)
    try:
        yield
    finally:
        if added:
            try:
                sys.path.remove(path_str)
            except ValueError:
                pass


def _import_external_module(name: str):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        missing = exc.name
        raise ModuleNotFoundError(
            f"Could not import external DreamerV3 dependency {missing!r}. "
            "Install the required dependency or the external repo requirements "
            f"before training. Original import: {name!r}"
        ) from exc


def _resolve_device(device: str) -> str:
    if device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device


def _to_float(value: Any) -> float:
    if isinstance(value, np.ndarray):
        return float(np.mean(value))
    if torch.is_tensor(value):
        return float(value.detach().float().mean().cpu())
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(np.mean(value))

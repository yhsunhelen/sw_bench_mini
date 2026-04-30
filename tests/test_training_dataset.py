"""Tests for model-agnostic training dataset and sampler."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from sw_bench_mini.training.dataset import TrainingDataset
from sw_bench_mini.training.batch_adapters import sequence_batch_to_dreamerv3
from sw_bench_mini.training.mix_config import load_training_config
from sw_bench_mini.training.sampler import SequenceSampler


@pytest.fixture
def local_tmp():
    root = Path("tests/_tmp_training_dataset")
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    yield root
    if root.exists():
        shutil.rmtree(root)


def _write_episode(root: Path, episode_id: int, scenario: str, cost_value: float = 0.0) -> dict:
    episodes = root / "episodes"
    episodes.mkdir(parents=True, exist_ok=True)
    fname = f"ep_{episode_id:06d}_{scenario}.npz"
    T = 8
    obs = np.zeros((T + 1, 3), dtype=np.float32) + episode_id
    actions = np.zeros((T, 2), dtype=np.float32)
    rewards = np.ones(T, dtype=np.float32)
    costs = np.zeros(T, dtype=np.float32)
    if cost_value:
        costs[:2] = cost_value
    terminated = np.zeros(T, dtype=bool)
    truncated = np.zeros(T, dtype=bool)
    np.savez_compressed(
        episodes / fname,
        obs=obs,
        actions=actions,
        rewards=rewards,
        costs=costs,
        terminated=terminated,
        truncated=truncated,
        agent_positions=np.zeros((T + 1, 2), dtype=np.float32),
        agent_velocities=np.zeros((T + 1, 2), dtype=np.float32),
    )
    unsafe_steps = int((costs > 0).sum())
    return {
        "episode_id": episode_id,
        "file": fname,
        "scenario_type": scenario,
        "seed": episode_id,
        "steps": T,
        "unsafe_steps": unsafe_steps,
        "unsafe_step_pct": round(100.0 * unsafe_steps / T, 1),
        "total_cost": float(costs.sum()),
        "total_reward": float(rewards.sum()),
        "goal_reached": False,
    }


def _write_dataset(root: Path) -> None:
    rows = [
        _write_episode(root, 0, "random_walk"),
        _write_episode(root, 1, "full_mission", cost_value=1.0),
    ]
    (root / "manifest.json").write_text(
        json.dumps({"episodes": rows}, indent=2),
        encoding="utf-8",
    )


def test_training_dataset_loads_manifest_and_episode(local_tmp):
    _write_dataset(local_tmp)
    dataset = TrainingDataset(local_tmp, name="tmp")

    assert len(dataset.episodes) == 2
    summary = dataset.summary()
    assert summary.total_episodes == 2
    assert summary.total_steps == 16
    assert summary.total_unsafe_steps == 2
    assert summary.scenario_counts["full_mission"] == 1

    episode = dataset.load_episode(1)
    assert episode.obs.shape == (9, 3)
    assert episode.actions.shape == (8, 2)
    assert episode.costs.sum() == 2.0


def test_sequence_sampler_returns_transition_batch(local_tmp):
    _write_dataset(local_tmp)
    dataset = TrainingDataset(local_tmp, name="tmp")
    sampler = SequenceSampler(
        [dataset],
        sequence_length=4,
        unsafe_episode_boost=2.0,
        scenario_weights={"full_mission": 2.0},
        seed=0,
    )

    batch = sampler.sample_batch(batch_size=3)
    assert batch.obs.shape == (3, 5, 3)
    assert batch.actions.shape == (3, 4, 2)
    assert batch.rewards.shape == (3, 4)
    assert batch.costs.shape == (3, 4)
    assert batch.discounts.shape == (3, 4)
    assert len(batch.metadata) == 3

    dreamer_batch = sequence_batch_to_dreamerv3(batch)
    assert dreamer_batch["obs"].shape == (3, 4, 3)
    assert dreamer_batch["image"].shape == (3, 4, 1, 1, 1)
    assert dreamer_batch["action"].shape == (3, 4, 2)
    assert dreamer_batch["reward"].shape == (3, 4)
    assert dreamer_batch["discount"].shape == (3, 4)
    assert dreamer_batch["is_first"].shape == (3, 4)
    assert dreamer_batch["is_first"][:, 0].all()
    assert "cost" in dreamer_batch


def test_load_training_config(local_tmp):
    _write_dataset(local_tmp / "ds")
    cfg_path = local_tmp / "train.yaml"
    cfg_path.write_text(
        """
run_name: test
model:
  name: dreamerv3
  checkpoint_dir: checkpoints/test
data:
  sequence_length: 4
  batch_size: 2
  seed: 123
  datasets:
    - name: ds
      path: {dataset_path}
      weight: 0.5
sampling:
  unsafe_episode_boost: 2.0
  scenario_weights:
    full_mission: 3.0
""".format(dataset_path=(local_tmp / "ds").as_posix()),
        encoding="utf-8",
    )

    cfg = load_training_config(cfg_path)
    assert cfg.run_name == "test"
    assert cfg.model_name == "dreamerv3"
    assert cfg.batch_size == 2
    assert cfg.sequence_length == 4
    assert cfg.datasets[0].weight == 0.5
    assert cfg.sampling.scenario_weights["full_mission"] == 3.0

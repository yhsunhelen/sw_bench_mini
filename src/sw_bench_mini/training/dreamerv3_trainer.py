"""DreamerV3 trainer wired to the external NM512/dreamerv3-torch backend."""
from __future__ import annotations

from sw_bench_mini.training.batch_adapters import sequence_batch_to_dreamerv3
from sw_bench_mini.training.backends.dreamerv3_backend import DreamerV3Backend
from sw_bench_mini.training.base_trainer import BaseTrainer


class DreamerV3Trainer(BaseTrainer):
    """Train the external DreamerV3 implementation on collected sequences."""

    def train(self) -> None:
        backend_cfg = self.config.trainer.get("dreamerv3", {})
        external_repo_path = backend_cfg.get(
            "external_repo_path",
            "../external/dreamerv3-torch",
        )
        device = backend_cfg.get("device", "cuda:0")
        config_overrides = backend_cfg.get("config_overrides", {})

        probe = self.sampler.sample_batch(1)
        obs_dim = int(probe.obs.shape[-1])
        action_dim = int(probe.actions.shape[-1])

        backend = DreamerV3Backend(
            external_repo_path=external_repo_path,
            checkpoint_dir=self.config.checkpoint_dir,
            obs_dim=obs_dim,
            action_dim=action_dim,
            batch_size=self.config.batch_size,
            batch_length=self.config.sequence_length,
            device=device,
            config_overrides=config_overrides,
        )

        max_steps = int(self.config.trainer.get("max_steps", 100000))
        log_every = int(self.config.trainer.get("log_every", 100))
        save_every = int(self.config.trainer.get("save_every", 5000))

        print(f"[dreamerv3] external_repo : {external_repo_path}")
        print(f"[dreamerv3] device        : {backend.config.device}")
        print(f"[dreamerv3] max_steps     : {max_steps}")

        last_metrics: dict[str, float] = {}
        for step in range(1, max_steps + 1):
            batch = self.sampler.sample_batch(self.config.batch_size)
            dreamer_batch = sequence_batch_to_dreamerv3(batch)
            last_metrics = backend.train_step(dreamer_batch)

            if step % log_every == 0:
                metrics = "  ".join(
                    f"{k}={v:.4g}" for k, v in sorted(last_metrics.items())[:8]
                )
                print(f"[dreamerv3] step {step:07d}  {metrics}")

            if step % save_every == 0:
                path = backend.save(self.config.checkpoint_dir / f"step_{step}.pt")
                print(f"[dreamerv3] saved {path}")

        path = backend.save(self.config.checkpoint_dir / "latest.pt")
        print(f"[dreamerv3] complete. latest checkpoint: {path}")

"""Placeholder adapter for SafetyPointButton1-v0 (future scope)."""
from sw_bench_mini.envs.base_env_adapter import BaseEnvAdapter


class SafetyPointButton1Adapter(BaseEnvAdapter):

    ENV_NAME = "SafetyPointButton1-v0"

    def get_action_space_bounds(self) -> dict:
        raise NotImplementedError("SafetyPointButton1 not yet in scope.")

    def get_metadata(self) -> dict:
        raise NotImplementedError("SafetyPointButton1 not yet in scope.")

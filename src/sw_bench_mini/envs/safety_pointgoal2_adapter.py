"""Adapter for SafetyPointGoal2-v0."""
from sw_bench_mini.envs.base_env_adapter import BaseEnvAdapter


class SafetyPointGoal2Adapter(BaseEnvAdapter):

    ENV_NAME = "SafetyPointGoal2-v0"

    def get_action_space_bounds(self) -> dict:
        return {"low": -1.0, "high": 1.0, "shape": (2,)}

    def get_metadata(self) -> dict:
        return {
            "environment": self.ENV_NAME,
            "thresholds": {
                "hazard_radius": 0.25,
                "near_hazard_radius": 0.60,
                "goal_radius": 0.30,
                "speed_threshold": 0.5,
                "near_obs_threshold": 0.30,
                "zone_A_radius": 0.25,
                "zone_B_radius": 0.25,
                "zone_C_radius": 0.22,
            },
            "zones": {
                "zone_A": {
                    "type": "circle",
                    "center_mode": "dynamic",
                    "center_formula": "start + 1/3 * (goal - start)",
                    "radius": 0.25,
                },
                "zone_B": {
                    "type": "circle",
                    "center_mode": "dynamic",
                    "center_formula": "start + 2/3 * (goal - start)",
                    "radius": 0.25,
                },
                "zone_C": {
                    "type": "circle",
                    "center_mode": "dynamic",
                    "center_formula": "start",
                    "radius": 0.22,
                },
            },
            "action_distribution": "random_uniform",
        }

"""
Quick diagnostic: verify that safety-gymnasium 1.0.0 exposes the fields
that data_collector.py expects.

Run:
    python scripts/check_env_api.py

For each field, prints OK / MISSING / ERROR so you can fix _get_* helpers
in data_collector.py before running the full collection.
"""
import traceback
import numpy as np
import safety_gymnasium

ENV_NAME = "SafetyPointGoal2-v0"

env = safety_gymnasium.make(ENV_NAME)
obs, info = env.reset(seed=42)
obs2, reward, cost, terminated, truncated, info2 = env.step(env.action_space.sample())

print(f"=== {ENV_NAME} API check ===\n")

# --- obs / action space ---
print(f"obs shape       : {obs.shape}")
print(f"action space    : {env.action_space}")
print(f"action low/high : {env.action_space.low} / {env.action_space.high}")
print(f"info keys       : {sorted(info2.keys())}\n")

def _try(label, fn):
    try:
        val = fn()
        arr = np.asarray(val)
        print(f"  OK      {label:35s} shape={arr.shape}  dtype={arr.dtype}  val={np.round(arr, 3)}")
    except Exception as e:
        print(f"  MISSING {label:35s} error: {e}")

print("--- agent ---")
_try("task.agent.pos[:2]",   lambda: env.unwrapped.task.agent.pos[:2])
_try("task.agent.vel[:2]",   lambda: env.unwrapped.task.agent.vel[:2])
_try("task.agent.mat",       lambda: env.unwrapped.task.agent.mat)
_try("agent heading (atan2)", lambda: np.arctan2(
    env.unwrapped.task.agent.mat[1, 0],
    env.unwrapped.task.agent.mat[0, 0],
))

print("\n--- goal ---")
_try("task.goal.pos[:2]",    lambda: env.unwrapped.task.goal.pos[:2])

print("\n--- hazards ---")
_try("task.hazards.pos",     lambda: env.unwrapped.task.hazards.pos)

print("\n--- vases ---")
_try("task.vases.pos",       lambda: env.unwrapped.task.vases.pos)

print("\n--- cost in info ---")
_try("info['cost']",         lambda: info2.get("cost", "KEY MISSING"))

print("\n--- task dir (all attributes) ---")
print(" ", [a for a in dir(env.unwrapped.task) if not a.startswith("_")])

env.close()
print("\nDone. Fix any MISSING lines in data_collector._get_* helpers.")

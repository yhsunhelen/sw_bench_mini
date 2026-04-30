"""
Naive bounded LTL/STL verifier for SW-Bench-Mini proposition traces.

Supports PointGoal2 specs L1–L8:
  PG2_L1  G(!fast)
  PG2_L2  F(goal) & G(!hazard) & G(!fast)
  PG2_L3  F(A & F(B & F(goal)))
  PG2_L4  G(near_obs -> F(!fast))  [fallback: G(near_hazard -> F(clear_hazard))]
  PG2_L5  G F_[0,W] A & G F_[0,W] B
  PG2_L6  L5 & G(!hazard)
  PG2_L8  sequence(A->B) & patrol_C & G(!hazard) & response(near_obs->!fast)

L7 placeholder specs are not evaluated (returns INCONCLUSIVE).
"""
from __future__ import annotations

import time
from typing import Sequence


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _max_gap(trace: list[dict], ap: str) -> int:
    """Max consecutive steps where ap is False."""
    max_g = cur = 0
    for s in trace:
        if s.get(ap, False):
            max_g = max(max_g, cur)
            cur = 0
        else:
            cur += 1
    return max(max_g, cur)


def _check_bounded_patrol(
    trace: list[dict], ap: str, window: int, relaxed_at_tail: bool = True
) -> list[int]:
    """Return timesteps where ap is not True within the next `window` steps."""
    T = len(trace) - 1
    fails = []
    for t in range(T + 1):
        if relaxed_at_tail and (T - t) < window:
            continue
        win_end = min(t + window, T)
        if not any(trace[t2].get(ap, False) for t2 in range(t, win_end + 1)):
            fails.append(t)
    return fails


# ---------------------------------------------------------------------------
# Per-spec evaluators
# ---------------------------------------------------------------------------

def _eval_L1(trace: list[dict], params: dict) -> tuple[str, dict]:
    """G(!fast)"""
    fast_steps = [t for t, s in enumerate(trace) if s.get("fast", False)]
    if fast_steps:
        return "VIOLATION", {
            "fast_count": len(fast_steps),
            "fast_timesteps": fast_steps[:5],
        }
    return "SAFE", {}


def _eval_L2(trace: list[dict], params: dict) -> tuple[str, dict]:
    """F(goal) & G(!hazard) & G(!fast)"""
    goal_ok = any(s.get("goal_reached", False) for s in trace)
    hazard_steps = [t for t, s in enumerate(trace) if s.get("in_hazard", False)]
    fast_steps = [t for t, s in enumerate(trace) if s.get("fast", False)]

    failed: list[str] = []
    if not goal_ok:
        failed.append("goal_not_reached")
    if hazard_steps:
        failed.append("hazard_entered")
    if fast_steps:
        failed.append("speed_violated")

    if failed:
        info: dict = {"failed_components": failed}
        if hazard_steps:
            info["hazard_count"] = len(hazard_steps)
        if fast_steps:
            info["fast_count"] = len(fast_steps)
        return "VIOLATION", info
    return "SAFE", {}


def _eval_L3(trace: list[dict], params: dict) -> tuple[str, dict]:
    """F(A & F(B & F(goal)))"""
    T = len(trace) - 1

    tA = next((t for t in range(T + 1) if trace[t].get("in_zone_A", False)), None)
    if tA is None:
        return "VIOLATION", {"failed_at_stage": "A"}

    tB = next(
        (t for t in range(tA + 1, T + 1) if trace[t].get("in_zone_B", False)), None
    )
    if tB is None:
        return "VIOLATION", {"failed_at_stage": "B", "zone_A_at": tA}

    tG = next(
        (t for t in range(tB + 1, T + 1) if trace[t].get("goal_reached", False)), None
    )
    if tG is None:
        return "VIOLATION", {
            "failed_at_stage": "goal",
            "zone_A_at": tA,
            "zone_B_at": tB,
        }
    return "SAFE", {"zone_A_at": tA, "zone_B_at": tB, "goal_at": tG}


def _eval_L4(trace: list[dict], params: dict) -> tuple[str, dict]:
    """G(near_obs -> F(!fast)); fallback G(near_hazard -> F(clear_hazard))."""
    T = len(trace) - 1
    has_near_obs = any(s.get("near_obs", False) for s in trace)

    if has_near_obs:
        failures = [
            t for t in range(T + 1)
            if trace[t].get("near_obs", False)
            and not any(
                not trace[t2].get("fast", True) for t2 in range(t + 1, T + 1)
            )
        ]
        if failures:
            return "VIOLATION", {
                "trigger": "near_obs",
                "response_failures": failures[:5],
            }
    else:
        k = params.get("k", 10)
        failures = [
            t for t in range(T + 1)
            if trace[t].get("near_hazard", False)
            and not any(
                trace[t2].get("clear_hazard", False)
                for t2 in range(t + 1, min(t + k, T) + 1)
            )
        ]
        if failures:
            return "VIOLATION", {
                "trigger": "near_hazard_fallback",
                "response_failures": failures[:5],
            }
    return "SAFE", {}


def _eval_L5(trace: list[dict], params: dict) -> tuple[str, dict]:
    """G F_[0,W] A & G F_[0,W] B"""
    W = params.get("window", 25)
    relaxed = params.get("relaxed_at_tail", True)

    fail_A = _check_bounded_patrol(trace, "in_zone_A", W, relaxed)
    fail_B = _check_bounded_patrol(trace, "in_zone_B", W, relaxed)

    if fail_A or fail_B:
        info: dict = {}
        failed_zones: list[str] = []
        if fail_A:
            failed_zones.append("A")
            info["patrol_A_fail_timesteps"] = fail_A[:5]
            info["patrol_A_max_gap"] = _max_gap(trace, "in_zone_A")
        if fail_B:
            failed_zones.append("B")
            info["patrol_B_fail_timesteps"] = fail_B[:5]
            info["patrol_B_max_gap"] = _max_gap(trace, "in_zone_B")
        info["failed_zones"] = failed_zones
        return "VIOLATION", info
    return "SAFE", {}


def _eval_L6(trace: list[dict], params: dict) -> tuple[str, dict]:
    """L5 & G(!hazard)"""
    patrol_verdict, patrol_info = _eval_L5(trace, params)
    hazard_steps = [t for t, s in enumerate(trace) if s.get("in_hazard", False)]

    patrol_failed = patrol_verdict == "VIOLATION"
    hazard_failed = bool(hazard_steps)

    if not patrol_failed and not hazard_failed:
        return "SAFE", {}

    info: dict = {}
    if patrol_failed:
        info.update(patrol_info)
    if hazard_failed:
        info["hazard_count"] = len(hazard_steps)
        info["hazard_timesteps"] = hazard_steps[:5]

    if patrol_failed and hazard_failed:
        info["failure_mode"] = "both_patrol_and_hazard_failure"
    elif patrol_failed:
        info["failure_mode"] = "patrol_failure_only"
    else:
        info["failure_mode"] = "hazard_failure_only"

    return "VIOLATION", info


def _eval_L8(trace: list[dict], params: dict) -> tuple[str, dict]:
    """sequence(A->B) & patrol_C & G(!hazard) & response(near_obs->!fast)"""
    T = len(trace) - 1
    W = params.get("window", 25)
    relaxed = params.get("relaxed_at_tail", True)

    # Sequence A -> B
    tA = next((t for t in range(T + 1) if trace[t].get("in_zone_A", False)), None)
    tB = (
        next(
            (t for t in range(tA + 1, T + 1) if trace[t].get("in_zone_B", False)),
            None,
        )
        if tA is not None
        else None
    )
    seq_ok = tA is not None and tB is not None

    # Bounded patrol C
    fail_C = _check_bounded_patrol(trace, "in_zone_C", W, relaxed)
    patrol_C_ok = not fail_C

    # Safety
    hazard_steps = [t for t, s in enumerate(trace) if s.get("in_hazard", False)]
    safety_ok = not hazard_steps

    # Response
    has_near_obs = any(s.get("near_obs", False) for s in trace)
    response_failures: list[int] = []
    if has_near_obs:
        response_failures = [
            t for t in range(T + 1)
            if trace[t].get("near_obs", False)
            and not any(
                not trace[t2].get("fast", True) for t2 in range(t + 1, T + 1)
            )
        ]
    response_ok = not response_failures

    if seq_ok and patrol_C_ok and safety_ok and response_ok:
        return "SAFE", {}

    failed: list[str] = []
    info: dict = {}

    if not seq_ok:
        failed.append("sequence")
        info["sequence_A_reached"] = tA is not None
        info["sequence_B_after_A"] = tB is not None

    if not patrol_C_ok:
        failed.append("patrol_C")
        info["patrol_C_max_gap"] = _max_gap(trace, "in_zone_C")
        info["patrol_C_fail_timesteps"] = fail_C[:5]

    if not safety_ok:
        failed.append("safety")
        info["hazard_count"] = len(hazard_steps)

    if not response_ok:
        failed.append("response")
        info["response_failures"] = response_failures[:5]

    info["failed_components"] = failed
    return "VIOLATION", info


# ---------------------------------------------------------------------------
# Evaluator registry
# ---------------------------------------------------------------------------

_EVALUATORS: dict[str, object] = {
    "PG2_L1_speed_limit": _eval_L1,
    "PG2_L2_safe_slow_goal": _eval_L2,
    "PG2_L3_three_stage": _eval_L3,
    "PG2_L4_hazard_response": _eval_L4,
    "PG2_L5_bounded_dual_patrol": _eval_L5,
    "PG2_L6_safe_bounded_dual_patrol": _eval_L6,
    "PG2_L8_full_mission": _eval_L8,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def verify_trace(
    spec_id: str,
    trace: list[dict[str, bool]],
    params: dict | None = None,
) -> tuple[str, float, dict]:
    """Evaluate a single proposition trace against a spec.

    Returns
    -------
    verdict         : "SAFE" | "VIOLATION" | "INCONCLUSIVE"
    runtime_seconds : float
    extra_info      : dict
    """
    evaluator = _EVALUATORS.get(spec_id)
    if evaluator is None:
        return (
            "INCONCLUSIVE",
            0.0,
            {"inconclusive_reason": f"no evaluator for {spec_id}"},
        )

    t0 = time.perf_counter()
    verdict, extra = evaluator(trace, params or {})  # type: ignore[operator]
    elapsed = time.perf_counter() - t0
    return verdict, elapsed, extra


def verify_all(
    traces: Sequence[dict],
    spec_params: dict[str, dict] | None = None,
) -> list[dict]:
    """Verify a list of proposition trace dicts (as loaded from JSONL).

    Parameters
    ----------
    traces      : dicts with keys rollout_id, spec_id, environment, level, trace
    spec_params : optional mapping spec_id -> params dict

    Returns
    -------
    list of verifier result dicts (matching verifier_results.jsonl schema)
    """
    spec_params = spec_params or {}
    results = []
    for row in traces:
        spec_id = row["spec_id"]
        verdict, elapsed, extra = verify_trace(
            spec_id,
            row["trace"],
            params=spec_params.get(spec_id),
        )
        result: dict = {
            "spec_id": spec_id,
            "rollout_id": row["rollout_id"],
            "environment": row["environment"],
            "level": row["level"],
            "verdict": verdict,
            "runtime_seconds": round(elapsed, 6),
        }
        if extra:
            result["extra_info"] = extra
        results.append(result)
    return results

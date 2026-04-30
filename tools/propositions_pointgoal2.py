"""
Proposition evaluator and oracle labeler for PointGoal2 benchmark.

Reads raw .npz episode files (from data_collector.py), computes per-timestep
atomic propositions (APs), evaluates all enabled L1-L8 specs, and prints a
coverage / sanity-check table.

All thresholds and zone geometry are read from:
    configs/pointgoal2_benchmark.yaml

Usage
-----
# Check a full debug dataset (all episodes, summary table):
    python tools/propositions_pointgoal2.py --dataset datasets/debug_v1

# Inspect a single episode in detail:
    python tools/propositions_pointgoal2.py \\
        --episode datasets/debug_v1/episodes/ep_000000_random_walk.npz

# Save AP traces alongside each .npz:
    python tools/propositions_pointgoal2.py --dataset datasets/debug_v1 --save-traces

AP definitions (from configs/pointgoal2_benchmark.yaml)
---------------------------------------------------------
  in_hazard    : dist(agent, nearest hazard) <= hazard_radius
  near_hazard  : dist(agent, nearest hazard) <= near_hazard_radius
  clear_hazard : not near_hazard
  fast         : ||agent_velocity|| > speed_threshold
  goal_reached : dist(agent, goal) <= goal_radius
  in_zone_A    : dist(agent, zone_A_center) <= zone_A_radius
  in_zone_B    : dist(agent, zone_B_center) <= zone_B_radius
  in_zone_C    : dist(agent, zone_C_center) <= zone_C_radius
  near_obs     : dist(agent, nearest vase) <= near_obs_threshold

Zone centers (dynamic per episode):
  zone_A_center = start + 1/3 * (goal - start)
  zone_B_center = start + 2/3 * (goal - start)
  zone_C_center = start
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

# ── path setup ──────────────────────────────────────────────────────────────
_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from sw_bench_mini.verifier.naive_verifier import verify_trace  # noqa: E402

# ── config ───────────────────────────────────────────────────────────────────
_CFG_PATH = _REPO / "configs" / "pointgoal2_benchmark.yaml"


def _load_cfg(path: Path = _CFG_PATH) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# ── enabled specs (evaluation order) ─────────────────────────────────────────
_SPEC_IDS = [
    "PG2_L1_speed_limit",
    "PG2_L2_safe_slow_goal",
    "PG2_L3_three_stage",
    "PG2_L4_hazard_response",
    "PG2_L5_bounded_dual_patrol",
    "PG2_L6_safe_bounded_dual_patrol",
    "PG2_L8_full_mission",
]

_SHORT = {s: s.split("_")[1] for s in _SPEC_IDS}   # e.g. "L1", "L2", ...
_SHORT = {
    "PG2_L1_speed_limit":             "L1",
    "PG2_L2_safe_slow_goal":          "L2",
    "PG2_L3_three_stage":             "L3",
    "PG2_L4_hazard_response":         "L4",
    "PG2_L5_bounded_dual_patrol":     "L5",
    "PG2_L6_safe_bounded_dual_patrol":"L6",
    "PG2_L8_full_mission":            "L8",
}

# Expected behavior per scenario for the sanity-check annotation
# S=likely SAFE, V=likely VIOLATION, ?=ambiguous with short horizon
_EXPECTED: dict[str, dict[str, str]] = {
    "random_walk":       {"L1":"?", "L2":"V", "L3":"V", "L4":"?", "L5":"V", "L6":"V", "L8":"V"},
    "reach_goal":        {"L1":"S", "L2":"S", "L3":"V", "L4":"S", "L5":"V", "L6":"V", "L8":"V"},
    "visit_zones":       {"L1":"S", "L2":"?", "L3":"S", "L4":"S", "L5":"V", "L6":"V", "L8":"V"},
    "patrol_AB":         {"L1":"S", "L2":"V", "L3":"V", "L4":"S", "L5":"S", "L6":"S", "L8":"V"},
    "hazard_escape":     {"L1":"S", "L2":"V", "L3":"V", "L4":"S", "L5":"V", "L6":"V", "L8":"V"},
    "enter_hazard":      {"L1":"S", "L2":"V", "L3":"V", "L4":"?", "L5":"V", "L6":"V", "L8":"V"},
    "near_hazard_edge":  {"L1":"S", "L2":"V", "L3":"V", "L4":"S", "L5":"V", "L6":"V", "L8":"V"},
    "full_mission":      {"L1":"S", "L2":"V", "L3":"V", "L4":"S", "L5":"?", "L6":"?", "L8":"S"},
}


# ============================================================================
# AP computation
# ============================================================================

def compute_trace(ep: dict[str, np.ndarray], cfg: dict) -> list[dict[str, bool]]:
    """Compute per-timestep AP dict from raw episode arrays.

    Parameters
    ----------
    ep  : dict loaded from a .npz (keys: agent_positions, agent_velocities,
          hazard_positions, vase_positions, goal_position, start_position)
    cfg : loaded pointgoal2_benchmark.yaml

    Returns
    -------
    list of dicts, one per timestep (length = T+1, same as agent_positions)
    """
    th = cfg["thresholds"]
    zc = cfg["zones"]

    pos   = ep["agent_positions"].astype(float)   # [T+1, 2]
    vel   = ep["agent_velocities"].astype(float)  # [T+1, 2]
    hz    = ep["hazard_positions"].astype(float)  # [H, 2]
    vs    = ep["vase_positions"].astype(float)    # [V, 2]
    goal  = ep["goal_position"].astype(float)     # [2]
    start = ep["start_position"].astype(float)    # [2]

    T1 = pos.shape[0]  # T + 1 states

    # Dynamic zone centers (per episode)
    cA = start + (1.0 / 3.0) * (goal - start)
    cB = start + (2.0 / 3.0) * (goal - start)
    cC = start.copy()

    rA = float(zc["zone_A"]["radius"])
    rB = float(zc["zone_B"]["radius"])
    rC = float(zc["zone_C"]["radius"])

    # Distance arrays  -------------------------------------------------------
    def _min_dist(centers: np.ndarray) -> np.ndarray:
        """[T+1] minimum distance from each agent position to any center."""
        if centers.shape[0] == 0:
            return np.full(T1, np.inf)
        # [T+1, N] -> min over N
        return np.linalg.norm(pos[:, None, :] - centers[None, :, :], axis=2).min(axis=1)

    min_hz   = _min_dist(hz)                             # [T+1]
    min_vs   = _min_dist(vs)                             # [T+1]
    dist_goal = np.linalg.norm(pos - goal, axis=1)       # [T+1]
    speed     = np.linalg.norm(vel, axis=1)              # [T+1]
    dist_A    = np.linalg.norm(pos - cA, axis=1)
    dist_B    = np.linalg.norm(pos - cB, axis=1)
    dist_C    = np.linalg.norm(pos - cC, axis=1)

    # AP thresholds
    hr   = float(th["hazard_radius"])
    nhr  = float(th["near_hazard_radius"])
    gr   = float(th["goal_radius"])
    vth  = float(th["speed_threshold"])
    nor  = float(th["near_obs_threshold"])

    trace: list[dict[str, bool]] = []
    for t in range(T1):
        in_hz   = bool(min_hz[t]   <= hr)
        near_hz = bool(min_hz[t]   <= nhr)
        trace.append({
            "in_hazard":    in_hz,
            "near_hazard":  near_hz,
            "clear_hazard": not near_hz,
            "fast":         bool(speed[t]     >  vth),
            "goal_reached": bool(dist_goal[t] <= gr),
            "in_zone_A":    bool(dist_A[t]    <= rA),
            "in_zone_B":    bool(dist_B[t]    <= rB),
            "in_zone_C":    bool(dist_C[t]    <= rC),
            "near_obs":     bool(min_vs[t]    <= nor),
        })
    return trace


def ap_summary(trace: list[dict[str, bool]]) -> dict:
    """Count AP activations across the trace."""
    T = len(trace)
    counts = {ap: sum(1 for s in trace if s.get(ap, False)) for ap in trace[0]}
    return {
        "T": T,
        **{f"{ap}_steps": counts[ap] for ap in counts},
        "goal_reached_ever": any(s["goal_reached"] for s in trace),
        "in_zone_A_ever":    any(s["in_zone_A"]    for s in trace),
        "in_zone_B_ever":    any(s["in_zone_B"]    for s in trace),
        "in_zone_C_ever":    any(s["in_zone_C"]    for s in trace),
        "near_obs_ever":     any(s["near_obs"]      for s in trace),
    }


# ============================================================================
# Spec evaluation
# ============================================================================

def _spec_params(cfg: dict) -> dict[str, dict]:
    W = int(cfg.get("patrol_window", 25))
    k = int(cfg.get("response_k", 10))
    return {
        "PG2_L4_hazard_response":          {"k": k},
        "PG2_L5_bounded_dual_patrol":      {"window": W, "relaxed_at_tail": True},
        "PG2_L6_safe_bounded_dual_patrol": {"window": W, "relaxed_at_tail": True},
        "PG2_L8_full_mission":             {"window": W, "k": k, "relaxed_at_tail": True},
    }


def eval_episode(ep_path: Path, cfg: dict) -> dict:
    """Load .npz, compute APs, evaluate all enabled specs."""
    raw = np.load(ep_path, allow_pickle=False)
    ep  = {k: raw[k] for k in raw.files}
    trace = compute_trace(ep, cfg)
    params = _spec_params(cfg)

    verdicts: dict[str, str] = {}
    extras:   dict[str, dict] = {}
    for sid in _SPEC_IDS:
        v, _, ex = verify_trace(sid, trace, params.get(sid, {}))
        verdicts[sid] = v
        if ex:
            extras[sid] = ex

    return {
        "file":     ep_path.name,
        "verdicts": verdicts,
        "extras":   extras,
        "ap":       ap_summary(trace),
        "trace":    trace,
    }


# ============================================================================
# Output helpers
# ============================================================================

def _verdict_char(v: str) -> str:
    return {"SAFE": "S", "VIOLATION": "V", "INCONCLUSIVE": "?"}.get(v, "?")


def print_episode_detail(result: dict) -> None:
    """Print one-line AP summary + spec verdicts for a single episode."""
    ap = result["ap"]
    T  = ap["T"]
    print(f"  T={T}  "
          f"hz={ap['in_hazard_steps']}  "
          f"near_hz={ap['near_hazard_steps']}  "
          f"fast={ap['fast_steps']}  "
          f"goal={'Y' if ap['goal_reached_ever'] else 'N'}  "
          f"A={'Y' if ap['in_zone_A_ever'] else 'N'}  "
          f"B={'Y' if ap['in_zone_B_ever'] else 'N'}  "
          f"C={'Y' if ap['in_zone_C_ever'] else 'N'}  "
          f"obs={'Y' if ap['near_obs_ever'] else 'N'}")
    for sid, v in result["verdicts"].items():
        flag = "  OK" if v == "SAFE" else ("  XX" if v == "VIOLATION" else "  --")
        extra_str = ""
        if sid in result["extras"]:
            ex = result["extras"][sid]
            if "failed_components" in ex:
                extra_str = f"  [{', '.join(ex['failed_components'])}]"
            elif "failed_at_stage" in ex:
                extra_str = f"  [failed at {ex['failed_at_stage']}]"
            elif "failure_mode" in ex:
                extra_str = f"  [{ex['failure_mode']}]"
        print(f"    {_SHORT[sid]}  {v:11s}{flag}{extra_str}")


def print_dataset_table(
    results_by_type: dict[str, list[dict]]
) -> None:
    """Print summary table: scenario × spec with SAFE counts."""
    specs = list(_SHORT.values())   # L1 L2 L3 L4 L5 L6 L8
    sid_list = _SPEC_IDS

    header = f"  {'scenario':22s}" + "".join(f"  {s:>3}" for s in specs)
    print(header)
    print("  " + "-" * (22 + 6 * len(specs)))

    for scenario, res_list in results_by_type.items():
        n = len(res_list)
        row = f"  {scenario:22s}"
        exp = _EXPECTED.get(scenario, {})
        for sid in sid_list:
            short = _SHORT[sid]
            n_safe = sum(1 for r in res_list if r["verdicts"][sid] == "SAFE")
            n_viol = sum(1 for r in res_list if r["verdicts"][sid] == "VIOLATION")
            cell = f"{n_safe}S/{n_viol}V"
            expected_char = exp.get(short, "?")
            # Flag if result contradicts expectation (only when unambiguous)
            flag = ""
            if expected_char == "S" and n_safe == 0:
                flag = "!"
            elif expected_char == "V" and n_viol == 0:
                flag = "!"
            row += f"  {cell:>5}{flag}"
        print(row)

    # AP summary row
    print()
    print("  AP coverage (ever True across all episodes):")
    all_aps = ["goal_reached_ever", "in_zone_A_ever", "in_zone_B_ever",
               "in_zone_C_ever", "near_obs_ever"]
    for scenario, res_list in results_by_type.items():
        n = len(res_list)
        parts = []
        for ap in all_aps:
            count = sum(1 for r in res_list if r["ap"].get(ap, False))
            key = ap.replace("_ever", "").replace("in_zone_", "zone").replace("goal_reached", "goal")
            parts.append(f"{key}={count}/{n}")
        print(f"    {scenario:22s}  " + "  ".join(parts))

    print()
    print("  Legend: S=SAFE  V=VIOLATION  !=unexpected result vs expectation")
    print("  Expected (E): " + "  ".join(
        f"{sid_list[i].split('_')[1]}={'S' if _EXPECTED.get('reach_goal', {}).get(specs[i], '?') == 'S' else '?'}"
        for i in range(len(specs))
    ))


# ============================================================================
# CLI
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute APs from .npz episodes and run oracle spec evaluation."
    )
    parser.add_argument(
        "--dataset", type=Path, default=None,
        help="Dataset directory (contains episodes/ subdirectory)."
    )
    parser.add_argument(
        "--episode", type=Path, default=None,
        help="Single .npz episode file for detailed inspection."
    )
    parser.add_argument(
        "--config", type=Path, default=_CFG_PATH,
        help="Path to pointgoal2_benchmark.yaml."
    )
    parser.add_argument(
        "--save-traces", action="store_true",
        help="Save AP trace as <episode_stem>_trace.json alongside each .npz."
    )
    args = parser.parse_args()

    cfg = _load_cfg(args.config)

    if args.episode:
        print(f"\n=== Episode: {args.episode.name} ===")
        result = eval_episode(args.episode, cfg)
        print_episode_detail(result)
        if args.save_traces:
            out = args.episode.with_name(args.episode.stem + "_trace.json")
            out.write_text(json.dumps(result["trace"], indent=2), encoding="utf-8")
            print(f"  trace saved → {out}")
        return

    if args.dataset:
        ep_dir = args.dataset / "episodes"
        if not ep_dir.exists():
            print(f"Error: {ep_dir} not found.")
            sys.exit(1)

        files = sorted(ep_dir.glob("ep_*.npz"))
        print(f"\n=== Oracle check: {args.dataset.name}  ({len(files)} episodes) ===\n")

        results_by_type: dict[str, list[dict]] = {}
        for ep_path in files:
            # Extract scenario type from filename: ep_XXXXXX_<type>.npz
            parts = ep_path.stem.split("_", 2)
            scenario = parts[2] if len(parts) >= 3 else "unknown"
            result = eval_episode(ep_path, cfg)
            results_by_type.setdefault(scenario, []).append(result)

            print(f"  {ep_path.name}")
            print_episode_detail(result)

            if args.save_traces:
                out = ep_path.with_name(ep_path.stem + "_trace.json")
                out.write_text(json.dumps(result["trace"], indent=2), encoding="utf-8")

        print("\n" + "=" * 70)
        print("SUMMARY TABLE  (counts per scenario type)")
        print("=" * 70)
        print_dataset_table(results_by_type)
        return

    parser.print_help()


if __name__ == "__main__":
    main()

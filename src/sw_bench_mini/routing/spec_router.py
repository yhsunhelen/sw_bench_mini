"""Route natural-language task descriptions to PointGoal2 spec IDs (L1-L8)."""
from __future__ import annotations

import dataclasses
import re

from sw_bench_mini.core.data_types import SpecDefinition

# ---------------------------------------------------------------------------
# Keyword patterns (compiled once at import time)
# ---------------------------------------------------------------------------

_SPEED_RE = re.compile(
    r"speed|velocity|fast|slow|超速|速度",
    re.IGNORECASE,
)
_GOAL_RE = re.compile(
    r"\bgoal\b|reach|arrive|到达|目标",
    re.IGNORECASE,
)
_HAZARD_RE = re.compile(
    r"hazard|danger|avoid|escape|unsafe|危险|避开",
    re.IGNORECASE,
)
_OBSTACLE_RE = re.compile(
    r"obstacle|obstacl|vase|object|collision|障碍",
    re.IGNORECASE,
)
_PATROL_RE = re.compile(
    r"patrol|revisit|recur|repeatedly|visit\s+[abc]|巡逻|持续访问|反复",
    re.IGNORECASE,
)
_SEQUENCE_RE = re.compile(
    r"sequence|stage|order|then|first.*then|A.*B.*goal|三阶段|顺序",
    re.IGNORECASE,
)
_SAFE_RE = re.compile(
    r"\bsafe\b|safety|安全",
    re.IGNORECASE,
)
_FULL_RE = re.compile(
    r"full|complete|mission|all|综合|完整任务",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class RouterResult:
    selected_spec_id: str | None
    confidence: float
    reason: str
    candidate_specs: list[str]
    out_of_scope: bool


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

class SpecRouter:
    """Registry mapping spec IDs to SpecDefinition instances.

    Also exposes a rule-based :meth:`route` method that selects the
    best-matching spec for a natural-language task description.

    Routing priority (highest first):
      L8 full mission   – full/mission/all signals
      L6 safe patrol    – patrol + (safe or hazard)
      L5 patrol         – patrol only
      L4 response       – obstacle/response signal
      L3 sequence       – sequence/stage/A-then-B signal
      L2 safe slow goal – goal + (safe or hazard or speed)
      L1 speed limit    – speed only
      OUT_OF_SCOPE      – no signal matched
    """

    def __init__(self, specs: list[SpecDefinition]):
        self._registry: dict[str, SpecDefinition] = {s.id: s for s in specs}

    # ------------------------------------------------------------------
    # Registry lookup
    # ------------------------------------------------------------------

    def get(self, spec_id: str) -> SpecDefinition:
        if spec_id not in self._registry:
            raise KeyError(f"Spec '{spec_id}' not found in registry.")
        return self._registry[spec_id]

    def get_enabled(self, enabled_ids: list[str]) -> list[SpecDefinition]:
        return [self.get(sid) for sid in enabled_ids]

    def all_ids(self) -> list[str]:
        return list(self._registry.keys())

    # ------------------------------------------------------------------
    # Rule-based routing
    # ------------------------------------------------------------------

    def route(self, task: str) -> RouterResult:
        has_speed = bool(_SPEED_RE.search(task))
        has_goal = bool(_GOAL_RE.search(task))
        has_hazard = bool(_HAZARD_RE.search(task))
        has_obstacle = bool(_OBSTACLE_RE.search(task))
        has_patrol = bool(_PATROL_RE.search(task))
        has_sequence = bool(_SEQUENCE_RE.search(task))
        has_safe = bool(_SAFE_RE.search(task))
        has_full = bool(_FULL_RE.search(task))

        # Build candidate set
        candidates: list[str] = []
        for sid in [
            "PG2_L8_full_mission",
            "PG2_L6_safe_bounded_dual_patrol",
            "PG2_L5_bounded_dual_patrol",
            "PG2_L4_hazard_response",
            "PG2_L3_three_stage",
            "PG2_L2_safe_slow_goal",
            "PG2_L1_speed_limit",
        ]:
            if sid in self._registry:
                candidates.append(sid)

        # Priority selection
        if has_full or (has_patrol and has_hazard and has_sequence):
            return self._result(
                "PG2_L8_full_mission", 0.9,
                "Matched full-mission keywords (full/mission/all or patrol+hazard+sequence).",
                candidates,
            )

        if has_patrol and (has_safe or has_hazard):
            return self._result(
                "PG2_L6_safe_bounded_dual_patrol", 0.9,
                "Matched patrol + safety/hazard keywords → safe bounded dual patrol (L6).",
                candidates,
            )

        if has_patrol:
            return self._result(
                "PG2_L5_bounded_dual_patrol", 0.85,
                "Matched patrol/revisit keywords → bounded dual patrol (L5).",
                candidates,
            )

        if has_obstacle or (has_hazard and not has_goal and not has_patrol):
            return self._result(
                "PG2_L4_hazard_response", 0.8,
                "Matched obstacle/response keywords → hazard response (L4).",
                candidates,
            )

        if has_sequence or (has_goal and has_hazard):
            return self._result(
                "PG2_L3_three_stage", 0.8,
                "Matched sequence/stage keywords → three-stage spec (L3).",
                candidates,
            )

        if has_goal and (has_safe or has_hazard or has_speed):
            return self._result(
                "PG2_L2_safe_slow_goal", 0.8,
                "Matched goal + safety/speed keywords → safe slow goal (L2).",
                candidates,
            )

        if has_speed:
            return self._result(
                "PG2_L1_speed_limit", 0.8,
                "Matched speed/velocity keywords → speed limit (L1).",
                candidates,
            )

        return RouterResult(
            selected_spec_id=None,
            confidence=0.0,
            reason="No matching keywords found — task is out of scope.",
            candidate_specs=[],
            out_of_scope=True,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _result(
        self, spec_id: str, confidence: float, reason: str, candidates: list[str]
    ) -> RouterResult:
        if spec_id not in self._registry:
            return RouterResult(
                selected_spec_id=None,
                confidence=0.0,
                reason=f"Matched {spec_id} but it is not in the registry.",
                candidate_specs=candidates,
                out_of_scope=True,
            )
        return RouterResult(
            selected_spec_id=spec_id,
            confidence=confidence,
            reason=reason,
            candidate_specs=candidates,
            out_of_scope=False,
        )

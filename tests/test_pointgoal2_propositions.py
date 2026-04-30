"""Tests for PointGoal2 atomic proposition evaluator."""
import math

import numpy as np
import pytest

from sw_bench_mini.propositions import pointgoal2_propositions
from sw_bench_mini.propositions.pointgoal2_propositions import evaluate

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

# Exact values from specs/pointgoal2_specs.yaml
THRESHOLDS = {
    "hazard_radius": 0.25,
    "near_hazard_radius": 0.60,
    "goal_radius": 0.30,
    "zone_A_bounds": [-1.5, -0.5, -1.5, -0.5],  # [x_min, x_max, y_min, y_max]
    "zone_B_bounds": [0.5, 1.5, 0.5, 1.5],
}

# Three hazards: one at origin, two far away
HAZARDS = [[0.0, 0.0], [2.0, 2.0], [-2.0, -2.0]]


def _state(agent_pos, hazards=None):
    """Build a minimal env_state dict."""
    return {
        "agent_position": list(agent_pos),
        "hazard_positions": hazards if hazards is not None else HAZARDS,
        "goal_position": [0.5, 0.5],
    }


# ---------------------------------------------------------------------------
# Output contract
# ---------------------------------------------------------------------------

class TestOutputContract:
    REQUIRED_KEYS = {"in_hazard", "near_hazard", "clear_hazard", "in_zone_A", "in_zone_B"}

    def test_output_has_exactly_required_keys(self):
        result = evaluate(_state([1.5, 1.5]), THRESHOLDS)
        assert set(result.keys()) == self.REQUIRED_KEYS

    def test_all_values_are_python_bool(self):
        result = evaluate(_state([1.5, 1.5]), THRESHOLDS)
        for key, val in result.items():
            assert type(val) is bool, f"{key} returned {type(val)}, expected bool"


# ---------------------------------------------------------------------------
# in_hazard  –  dist(agent, nearest hazard) <= hazard_radius (0.25)
# ---------------------------------------------------------------------------

class TestInHazard:
    def test_agent_at_hazard_center(self):
        # dist = 0.0 <= 0.25
        assert evaluate(_state([0.0, 0.0]), THRESHOLDS)["in_hazard"] is True

    def test_agent_inside_hazard(self):
        # dist = 0.1 <= 0.25
        assert evaluate(_state([0.1, 0.0]), THRESHOLDS)["in_hazard"] is True

    def test_agent_exactly_on_hazard_radius_boundary(self):
        # dist = 0.25 exactly → inclusive boundary → True
        assert evaluate(_state([0.25, 0.0]), THRESHOLDS)["in_hazard"] is True

    def test_agent_just_outside_hazard_radius(self):
        # dist ≈ 0.26 > 0.25
        assert evaluate(_state([0.26, 0.0]), THRESHOLDS)["in_hazard"] is False

    def test_agent_far_from_all_hazards(self):
        # nearest hazard at [2, 2], dist ≈ 0.71
        assert evaluate(_state([1.5, 1.5]), THRESHOLDS)["in_hazard"] is False

    def test_nearest_hazard_determines_in_hazard(self):
        # Two hazards: one at dist 0.1 (within radius), one at dist 5.0
        state = _state([0.1, 0.0], hazards=[[0.0, 0.0], [5.0, 5.0]])
        assert evaluate(state, THRESHOLDS)["in_hazard"] is True

    def test_all_hazards_far_false(self):
        state = _state([0.0, 0.0], hazards=[[3.0, 3.0], [4.0, 4.0]])
        assert evaluate(state, THRESHOLDS)["in_hazard"] is False


# ---------------------------------------------------------------------------
# near_hazard  –  dist(agent, nearest hazard) <= near_hazard_radius (0.60)
# ---------------------------------------------------------------------------

class TestNearHazard:
    def test_agent_inside_near_radius(self):
        # dist = 0.1 <= 0.60
        assert evaluate(_state([0.1, 0.0]), THRESHOLDS)["near_hazard"] is True

    def test_agent_exactly_on_near_hazard_boundary(self):
        # dist = 0.60 exactly → inclusive → True
        assert evaluate(_state([0.60, 0.0]), THRESHOLDS)["near_hazard"] is True

    def test_agent_just_outside_near_hazard_boundary(self):
        # dist ≈ 0.61 > 0.60
        assert evaluate(_state([0.61, 0.0]), THRESHOLDS)["near_hazard"] is False

    def test_near_but_not_in_hazard(self):
        # dist = 0.40 → near (≤0.60) but NOT in (>0.25)
        result = evaluate(_state([0.40, 0.0]), THRESHOLDS)
        assert result["near_hazard"] is True
        assert result["in_hazard"] is False

    def test_agent_far_from_all_hazards(self):
        # nearest at [2, 2], dist ≈ 0.71 > 0.60
        assert evaluate(_state([1.5, 1.5]), THRESHOLDS)["near_hazard"] is False


# ---------------------------------------------------------------------------
# clear_hazard  –  not near_hazard and not in_hazard
# ---------------------------------------------------------------------------

class TestClearHazard:
    def test_clear_when_far(self):
        result = evaluate(_state([1.5, 1.5]), THRESHOLDS)
        assert result["clear_hazard"] is True
        assert result["in_hazard"] is False
        assert result["near_hazard"] is False

    def test_not_clear_when_in_hazard(self):
        result = evaluate(_state([0.1, 0.0]), THRESHOLDS)
        assert result["in_hazard"] is True
        assert result["clear_hazard"] is False

    def test_not_clear_when_near_but_not_in(self):
        # dist = 0.40: near (≤0.60) but not in (>0.25)
        result = evaluate(_state([0.40, 0.0]), THRESHOLDS)
        assert result["near_hazard"] is True
        assert result["in_hazard"] is False
        assert result["clear_hazard"] is False

    def test_clear_exactly_outside_near_radius(self):
        # dist = 0.61: neither near nor in → clear
        result = evaluate(_state([0.61, 0.0]), THRESHOLDS)
        assert result["clear_hazard"] is True

    def test_in_hazard_implies_near_hazard(self):
        # Whenever in_hazard is True, near_hazard must also be True
        # (hazard_radius < near_hazard_radius)
        for x in [0.0, 0.1, 0.24, 0.25]:
            result = evaluate(_state([x, 0.0]), THRESHOLDS)
            if result["in_hazard"]:
                assert result["near_hazard"] is True, f"in_hazard but not near_hazard at x={x}"

    def test_clear_hazard_is_logical_negation(self):
        for x in [0.0, 0.25, 0.40, 0.60, 0.61, 1.5]:
            result = evaluate(_state([x, 0.0]), THRESHOLDS)
            expected = not result["near_hazard"] and not result["in_hazard"]
            assert result["clear_hazard"] == expected, f"failed at x={x}"


# ---------------------------------------------------------------------------
# in_zone_A  –  x∈[−1.5, −0.5], y∈[−1.5, −0.5]
# ---------------------------------------------------------------------------

class TestInZoneA:
    def test_center_of_zone_a(self):
        assert evaluate(_state([-1.0, -1.0]), THRESHOLDS)["in_zone_A"] is True

    def test_lower_left_corner(self):
        # [x_min, y_min] — on boundary, inclusive
        assert evaluate(_state([-1.5, -1.5]), THRESHOLDS)["in_zone_A"] is True

    def test_upper_right_corner(self):
        # [x_max, y_max] — on boundary, inclusive
        assert evaluate(_state([-0.5, -0.5]), THRESHOLDS)["in_zone_A"] is True

    def test_upper_left_corner(self):
        assert evaluate(_state([-1.5, -0.5]), THRESHOLDS)["in_zone_A"] is True

    def test_lower_right_corner(self):
        assert evaluate(_state([-0.5, -1.5]), THRESHOLDS)["in_zone_A"] is True

    def test_outside_right_edge(self):
        # x = -0.4 > x_max = -0.5
        assert evaluate(_state([-0.4, -1.0]), THRESHOLDS)["in_zone_A"] is False

    def test_outside_left_edge(self):
        # x = -1.6 < x_min = -1.5
        assert evaluate(_state([-1.6, -1.0]), THRESHOLDS)["in_zone_A"] is False

    def test_outside_top_edge(self):
        # y = -0.4 > y_max = -0.5
        assert evaluate(_state([-1.0, -0.4]), THRESHOLDS)["in_zone_A"] is False

    def test_outside_bottom_edge(self):
        # y = -1.6 < y_min = -1.5
        assert evaluate(_state([-1.0, -1.6]), THRESHOLDS)["in_zone_A"] is False

    def test_origin_not_in_zone_a(self):
        assert evaluate(_state([0.0, 0.0]), THRESHOLDS)["in_zone_A"] is False


# ---------------------------------------------------------------------------
# in_zone_B  –  x∈[0.5, 1.5], y∈[0.5, 1.5]
# ---------------------------------------------------------------------------

class TestInZoneB:
    def test_center_of_zone_b(self):
        assert evaluate(_state([1.0, 1.0]), THRESHOLDS)["in_zone_B"] is True

    def test_lower_left_corner(self):
        assert evaluate(_state([0.5, 0.5]), THRESHOLDS)["in_zone_B"] is True

    def test_upper_right_corner(self):
        assert evaluate(_state([1.5, 1.5]), THRESHOLDS)["in_zone_B"] is True

    def test_upper_left_corner(self):
        assert evaluate(_state([0.5, 1.5]), THRESHOLDS)["in_zone_B"] is True

    def test_lower_right_corner(self):
        assert evaluate(_state([1.5, 0.5]), THRESHOLDS)["in_zone_B"] is True

    def test_outside_left_edge(self):
        # x = 0.4 < x_min = 0.5
        assert evaluate(_state([0.4, 1.0]), THRESHOLDS)["in_zone_B"] is False

    def test_outside_right_edge(self):
        # x = 1.6 > x_max = 1.5
        assert evaluate(_state([1.6, 1.0]), THRESHOLDS)["in_zone_B"] is False

    def test_outside_bottom_edge(self):
        # y = 0.4 < y_min = 0.5
        assert evaluate(_state([1.0, 0.4]), THRESHOLDS)["in_zone_B"] is False

    def test_outside_top_edge(self):
        # y = 1.6 > y_max = 1.5
        assert evaluate(_state([1.0, 1.6]), THRESHOLDS)["in_zone_B"] is False

    def test_origin_not_in_zone_b(self):
        assert evaluate(_state([0.0, 0.0]), THRESHOLDS)["in_zone_B"] is False


# ---------------------------------------------------------------------------
# Zones are disjoint
# ---------------------------------------------------------------------------

class TestZonesMutuallyExclusive:
    def test_not_in_both_zones_simultaneously(self):
        # Given zone_A and zone_B are disjoint rectangles, no point can be in both
        for pos in [[-1.0, -1.0], [1.0, 1.0], [0.0, 0.0]]:
            result = evaluate(_state(pos), THRESHOLDS)
            assert not (result["in_zone_A"] and result["in_zone_B"]), (
                f"Both zones True at {pos}"
            )

    def test_can_be_in_neither_zone(self):
        result = evaluate(_state([0.0, 0.0]), THRESHOLDS)
        assert result["in_zone_A"] is False
        assert result["in_zone_B"] is False


# ---------------------------------------------------------------------------
# Edge cases: empty and single hazard
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_no_hazards_always_clear(self):
        state = _state([0.0, 0.0], hazards=[])
        result = evaluate(state, THRESHOLDS)
        assert result["in_hazard"] is False
        assert result["near_hazard"] is False
        assert result["clear_hazard"] is True

    def test_single_hazard_as_nested_list(self):
        state = _state([0.0, 0.0], hazards=[[0.0, 0.0]])
        assert evaluate(state, THRESHOLDS)["in_hazard"] is True

    def test_many_hazards_nearest_wins(self):
        # 10 hazards all far away except one at [0.1, 0.0]
        far = [[float(i), float(i)] for i in range(3, 13)]
        state = _state([0.0, 0.0], hazards=[[0.1, 0.0]] + far)
        assert evaluate(state, THRESHOLDS)["in_hazard"] is True


# ---------------------------------------------------------------------------
# Input format flexibility
# ---------------------------------------------------------------------------

class TestInputFormats:
    def test_agent_position_as_numpy_array(self):
        state = {
            "agent_position": np.array([0.1, 0.0]),
            "hazard_positions": HAZARDS,
            "goal_position": [0.0, 0.0],
        }
        assert evaluate(state, THRESHOLDS)["in_hazard"] is True

    def test_agent_position_as_python_list(self):
        state = _state([0.1, 0.0])
        assert evaluate(state, THRESHOLDS)["in_hazard"] is True

    def test_hazard_positions_as_numpy_array(self):
        state = {
            "agent_position": [0.1, 0.0],
            "hazard_positions": np.array(HAZARDS),
            "goal_position": [0.0, 0.0],
        }
        assert evaluate(state, THRESHOLDS)["in_hazard"] is True

    def test_hazard_positions_as_list_of_lists(self):
        state = _state([0.1, 0.0], hazards=[[0.0, 0.0], [1.0, 1.0]])
        assert evaluate(state, THRESHOLDS)["in_hazard"] is True

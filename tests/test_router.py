"""Tests for SpecRouter — registry lookup and rule-based routing."""
import pytest
from sw_bench_mini.core.spec_loader import load_spec_file, parse_specs
from sw_bench_mini.routing.spec_router import RouterResult, SpecRouter


SPEC_FILE = "specs/pointgoal2_specs.yaml"


@pytest.fixture
def router():
    raw = load_spec_file(SPEC_FILE)
    specs = parse_specs(raw)
    return SpecRouter(specs)


# ===========================================================================
# Registry lookup (existing tests)
# ===========================================================================

def test_get_existing_spec(router):
    spec = router.get("PG2_2")
    assert spec.id == "PG2_2"
    assert spec.name == "hazard_escape"


def test_get_missing_spec_raises(router):
    with pytest.raises(KeyError):
        router.get("NONEXISTENT")


def test_get_enabled(router):
    enabled = router.get_enabled(["PG2_3", "PG2_4"])
    assert len(enabled) == 2
    assert enabled[0].id == "PG2_3"


def test_all_ids(router):
    ids = router.all_ids()
    assert set(ids) == {"PG2_2", "PG2_3", "PG2_4"}


# ===========================================================================
# route() — return type
# ===========================================================================

class TestRouteReturnType:
    def test_returns_router_result(self, router):
        assert isinstance(router.route("move away from hazard"), RouterResult)

    def test_result_fields_present(self, router):
        r = router.route("patrol A and B")
        assert hasattr(r, "selected_spec_id")
        assert hasattr(r, "confidence")
        assert hasattr(r, "reason")
        assert hasattr(r, "candidate_specs")
        assert hasattr(r, "out_of_scope")


# ===========================================================================
# route() — PG2_2 (hazard / danger / avoid / escape)
# ===========================================================================

class TestRoutePG2_2:
    @pytest.mark.parametrize("task", [
        "move away from hazard",
        "avoid the danger zone",
        "escape from hazard",
        "there is danger ahead",
        "远离危险",
        "靠近危险",
    ])
    def test_hazard_keywords_select_pg2_2(self, router, task):
        r = router.route(task)
        assert r.selected_spec_id == "PG2_2"
        assert r.out_of_scope is False

    def test_pg2_2_confidence(self, router):
        r = router.route("move away from hazard")
        assert 0.0 < r.confidence <= 1.0

    def test_pg2_2_candidate_specs_contains_pg2_2(self, router):
        r = router.route("escape the hazard")
        assert "PG2_2" in r.candidate_specs

    def test_pg2_2_reason_nonempty(self, router):
        r = router.route("danger zone")
        assert isinstance(r.reason, str) and r.reason.strip()


# ===========================================================================
# route() — PG2_3 (patrol / revisit / visit A and B)
# ===========================================================================

class TestRoutePG2_3:
    @pytest.mark.parametrize("task", [
        "patrol A and B",
        "revisit the target",
        "visit A then B",
        "巡逻",
        "持续访问",
    ])
    def test_patrol_keywords_select_pg2_3(self, router, task):
        r = router.route(task)
        assert r.selected_spec_id == "PG2_3"
        assert r.out_of_scope is False

    def test_pg2_3_confidence(self, router):
        r = router.route("patrol A and B")
        assert 0.0 < r.confidence <= 1.0

    def test_pg2_3_candidate_specs_contains_pg2_3(self, router):
        r = router.route("revisit zones")
        assert "PG2_3" in r.candidate_specs

    def test_pg2_3_reason_nonempty(self, router):
        r = router.route("patrol zones A and B")
        assert isinstance(r.reason, str) and r.reason.strip()


# ===========================================================================
# route() — PG2_4 (safe patrol / avoid hazard while patrolling)
# ===========================================================================

class TestRoutePG2_4:
    @pytest.mark.parametrize("task", [
        "stay safe while patrolling",
        "safe patrol of zones A and B",
        "avoid hazard while patrolling",
        "patrol and avoid danger",
        "安全巡逻",
    ])
    def test_safe_patrol_keywords_select_pg2_4(self, router, task):
        r = router.route(task)
        assert r.selected_spec_id == "PG2_4"
        assert r.out_of_scope is False

    def test_pg2_4_confidence_higher_than_single_signal(self, router):
        r4 = router.route("safe patrol")
        r3 = router.route("patrol")
        assert r4.confidence >= r3.confidence

    def test_pg2_4_candidate_specs_contains_pg2_4(self, router):
        r = router.route("safe patrol")
        assert "PG2_4" in r.candidate_specs

    def test_pg2_4_beats_pg2_3_when_safe_present(self, router):
        r = router.route("stay safe while patrolling")
        assert r.selected_spec_id == "PG2_4"
        assert r.selected_spec_id != "PG2_3"

    def test_pg2_4_beats_pg2_2_when_patrol_present(self, router):
        r = router.route("avoid hazard while patrolling")
        assert r.selected_spec_id == "PG2_4"
        assert r.selected_spec_id != "PG2_2"


# ===========================================================================
# route() — OUT_OF_SCOPE
# ===========================================================================

class TestRouteOutOfScope:
    @pytest.mark.parametrize("task", [
        "go to the store",
        "play music",
        "calculate 2 + 2",
        "what is the weather today",
        "",
    ])
    def test_unrelated_task_is_out_of_scope(self, router, task):
        r = router.route(task)
        assert r.out_of_scope is True
        assert r.selected_spec_id is None

    def test_out_of_scope_confidence_zero(self, router):
        r = router.route("completely unrelated task")
        assert r.confidence == 0.0

    def test_out_of_scope_candidate_specs_empty(self, router):
        r = router.route("nothing to do with specs")
        assert r.candidate_specs == []

    def test_out_of_scope_reason_nonempty(self, router):
        r = router.route("unrelated task xyz")
        assert isinstance(r.reason, str) and r.reason.strip()

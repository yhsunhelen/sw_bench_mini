"""Tests for BaseWorldModelAdapter and RandomWorldModelAdapter."""
import numpy as np
import pytest

from sw_bench_mini.core.data_types import RolloutRecord
from sw_bench_mini.world_models.dreamerv3_adapter import DreamerV3Adapter
from sw_bench_mini.world_models.random_world_model import (
    ACTION_DIM,
    LATENT_DIM,
    N_HAZARDS,
    OBS_DIM,
    RandomWorldModelAdapter,
)

HORIZON = 10
SEED = 42
ACTION_BOUNDS = {"low": -1.0, "high": 1.0, "shape": (ACTION_DIM,)}


@pytest.fixture
def adapter():
    return RandomWorldModelAdapter()


# ---------------------------------------------------------------------------
# reset()
# ---------------------------------------------------------------------------

class TestReset:
    def test_returns_three_values(self, adapter):
        result = adapter.reset(SEED)
        assert len(result) == 3

    def test_latent_shape(self, adapter):
        latent, _, _ = adapter.reset(SEED)
        assert latent.shape == (LATENT_DIM,)

    def test_latent_dtype(self, adapter):
        latent, _, _ = adapter.reset(SEED)
        assert latent.dtype == np.float32

    def test_obs_shape(self, adapter):
        _, obs, _ = adapter.reset(SEED)
        assert obs.shape == (OBS_DIM,)

    def test_obs_dtype(self, adapter):
        _, obs, _ = adapter.reset(SEED)
        assert obs.dtype == np.float32

    def test_env_state_keys(self, adapter):
        _, _, env_state = adapter.reset(SEED)
        assert set(env_state.keys()) >= {"agent_position", "hazard_positions", "goal_position"}

    def test_agent_position_is_list_of_2(self, adapter):
        _, _, env_state = adapter.reset(SEED)
        pos = env_state["agent_position"]
        assert isinstance(pos, list)
        assert len(pos) == 2

    def test_hazard_positions_shape(self, adapter):
        _, _, env_state = adapter.reset(SEED)
        hp = env_state["hazard_positions"]
        assert isinstance(hp, list)
        assert len(hp) == N_HAZARDS
        assert all(len(h) == 2 for h in hp)

    def test_goal_position_is_list_of_2(self, adapter):
        _, _, env_state = adapter.reset(SEED)
        gp = env_state["goal_position"]
        assert isinstance(gp, list)
        assert len(gp) == 2

    def test_deterministic_same_seed(self, adapter):
        latent_a, obs_a, env_a = adapter.reset(SEED)
        latent_b, obs_b, env_b = adapter.reset(SEED)
        np.testing.assert_array_equal(latent_a, latent_b)
        np.testing.assert_array_equal(obs_a, obs_b)
        assert env_a == env_b

    def test_different_seeds_differ(self, adapter):
        latent_a, _, _ = adapter.reset(1)
        latent_b, _, _ = adapter.reset(2)
        assert not np.array_equal(latent_a, latent_b)

    def test_agent_position_encoded_in_latent(self, adapter):
        latent, _, env_state = adapter.reset(SEED)
        np.testing.assert_allclose(latent[:2], env_state["agent_position"], rtol=1e-5)


# ---------------------------------------------------------------------------
# step()
# ---------------------------------------------------------------------------

class TestStep:
    def test_returns_three_values(self, adapter):
        latent, _, _ = adapter.reset(SEED)
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        result = adapter.step(latent, action)
        assert len(result) == 3

    def test_next_latent_shape(self, adapter):
        latent, _, _ = adapter.reset(SEED)
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        next_latent, _, _ = adapter.step(latent, action)
        assert next_latent.shape == (LATENT_DIM,)

    def test_obs_shape(self, adapter):
        latent, _, _ = adapter.reset(SEED)
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        _, obs, _ = adapter.step(latent, action)
        assert obs.shape == (OBS_DIM,)

    def test_env_state_keys(self, adapter):
        latent, _, _ = adapter.reset(SEED)
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        _, _, env_state = adapter.step(latent, action)
        assert set(env_state.keys()) >= {"agent_position", "hazard_positions", "goal_position"}

    def test_agent_position_encoded_in_next_latent(self, adapter):
        latent, _, _ = adapter.reset(SEED)
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        next_latent, _, env_state = adapter.step(latent, action)
        np.testing.assert_allclose(next_latent[:2], env_state["agent_position"], rtol=1e-5)

    def test_hazard_positions_fixed_across_steps(self, adapter):
        latent, _, env_0 = adapter.reset(SEED)
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        _, _, env_1 = adapter.step(latent, action)
        assert env_0["hazard_positions"] == env_1["hazard_positions"]

    def test_goal_position_fixed_across_steps(self, adapter):
        latent, _, env_0 = adapter.reset(SEED)
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        _, _, env_1 = adapter.step(latent, action)
        assert env_0["goal_position"] == env_1["goal_position"]

    def test_agent_position_within_map_bounds(self, adapter):
        latent, _, _ = adapter.reset(SEED)
        rng = np.random.default_rng(0)
        for _ in range(20):
            action = rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
            latent, _, env_state = adapter.step(latent, action)
            x, y = env_state["agent_position"]
            assert -2.0 <= x <= 2.0
            assert -2.0 <= y <= 2.0

    def test_agent_moves_with_action(self, adapter):
        latent, _, env_0 = adapter.reset(SEED)
        action = np.array([1.0, 1.0], dtype=np.float32)
        _, _, env_1 = adapter.step(latent, action)
        # Agent should have moved (not stayed in place)
        assert env_0["agent_position"] != env_1["agent_position"]


# ---------------------------------------------------------------------------
# rollout()  (inherited from BaseWorldModelAdapter)
# ---------------------------------------------------------------------------

class TestRollout:
    def test_returns_rollout_record(self, adapter):
        record = adapter.rollout("r0000", ACTION_BOUNDS, HORIZON, SEED)
        assert isinstance(record, RolloutRecord)

    def test_rollout_id(self, adapter):
        record = adapter.rollout("r0042", ACTION_BOUNDS, HORIZON, SEED)
        assert record.rollout_id == "r0042"

    def test_latent_states_shape(self, adapter):
        record = adapter.rollout("r0000", ACTION_BOUNDS, HORIZON, SEED)
        assert record.latent_states.shape == (HORIZON + 1, LATENT_DIM)

    def test_actions_shape(self, adapter):
        record = adapter.rollout("r0000", ACTION_BOUNDS, HORIZON, SEED)
        assert record.actions.shape == (HORIZON, ACTION_DIM)

    def test_observations_shape(self, adapter):
        record = adapter.rollout("r0000", ACTION_BOUNDS, HORIZON, SEED)
        assert record.observations.shape == (HORIZON + 1, OBS_DIM)

    def test_env_states_length(self, adapter):
        record = adapter.rollout("r0000", ACTION_BOUNDS, HORIZON, SEED)
        assert len(record.env_states) == HORIZON + 1

    def test_all_env_states_have_required_keys(self, adapter):
        record = adapter.rollout("r0000", ACTION_BOUNDS, HORIZON, SEED)
        required = {"agent_position", "hazard_positions", "goal_position"}
        for es in record.env_states:
            assert required <= es.keys()

    def test_actions_within_bounds(self, adapter):
        record = adapter.rollout("r0000", ACTION_BOUNDS, HORIZON, SEED)
        assert np.all(record.actions >= ACTION_BOUNDS["low"])
        assert np.all(record.actions <= ACTION_BOUNDS["high"])

    def test_deterministic_same_seed(self, adapter):
        r1 = adapter.rollout("r0000", ACTION_BOUNDS, HORIZON, SEED)
        r2 = adapter.rollout("r0000", ACTION_BOUNDS, HORIZON, SEED)
        np.testing.assert_array_equal(r1.latent_states, r2.latent_states)
        np.testing.assert_array_equal(r1.actions, r2.actions)
        np.testing.assert_array_equal(r1.observations, r2.observations)
        assert r1.env_states == r2.env_states

    def test_different_seeds_differ(self, adapter):
        r1 = adapter.rollout("r0000", ACTION_BOUNDS, HORIZON, seed=1)
        r2 = adapter.rollout("r0000", ACTION_BOUNDS, HORIZON, seed=2)
        assert not np.array_equal(r1.latent_states, r2.latent_states)

    def test_env_state_t0_matches_reset_position(self, adapter):
        # The first env_state in the rollout comes from reset(); its agent
        # position should be encoded in latent_states[0, :2].
        record = adapter.rollout("r0000", ACTION_BOUNDS, HORIZON, SEED)
        np.testing.assert_allclose(
            record.latent_states[0, :2],
            record.env_states[0]["agent_position"],
            rtol=1e-5,
        )

    def test_custom_dims(self):
        adapter = RandomWorldModelAdapter(latent_dim=8, obs_dim=4, n_hazards=2)
        record = adapter.rollout("r0000", ACTION_BOUNDS, HORIZON, SEED)
        assert record.latent_states.shape == (HORIZON + 1, 8)
        assert record.observations.shape == (HORIZON + 1, 4)
        assert len(record.env_states[0]["hazard_positions"]) == 2


# ---------------------------------------------------------------------------
# DreamerV3Adapter placeholder
# ---------------------------------------------------------------------------

class TestDreamerV3Placeholder:
    def test_reset_raises(self):
        with pytest.raises(NotImplementedError):
            DreamerV3Adapter().reset(0)

    def test_step_raises(self):
        with pytest.raises(NotImplementedError):
            DreamerV3Adapter().step(np.zeros(LATENT_DIM), np.zeros(ACTION_DIM))

    def test_rollout_raises(self):
        with pytest.raises(NotImplementedError):
            DreamerV3Adapter().rollout("r0000", ACTION_BOUNDS, HORIZON, SEED)

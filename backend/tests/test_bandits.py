import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.core.errors import ValidationError
from app.engines.bandits.runner import run_bandit_experiment
from app.engines.bandits.thompson import ThompsonSamplingBandit
from app.engines.bandits.ucb1 import UCB1Bandit
from app.engines.bandits.validator import validate_bandit_dataset
from app.schemas.bandit import BanditAlgorithm
from app.worker import process_one_job


def test_thompson_sampling_posterior_updates_and_propensities() -> None:
    rng = np.random.default_rng(7)
    ts = ThompsonSamplingBandit(["a", "b"], prior_alpha=1.0, prior_beta=1.0)
    arm, prop = ts.select_arm(rng)
    assert arm in ("a", "b")
    assert 0.0 < prop <= 1.0

    ts.update("a", 1)
    ts.update("a", 1)
    ts.update("b", 0)
    assert ts.alphas["a"] == 3.0
    assert ts.betas["a"] == 1.0
    assert ts.alphas["b"] == 1.0
    assert ts.betas["b"] == 2.0

    with pytest.raises(ValueError):
        ts.update("a", 2)


def test_ucb1_initial_exploration_and_bonus_selection() -> None:
    ucb = UCB1Bandit(["arm1", "arm2", "arm3"], ucb_c=1.0)
    # Initial exploration must pull each arm exactly once in order
    first_three = []
    for _ in range(3):
        arm, prop = ucb.select_arm()
        assert prop == 1.0
        first_three.append(arm)
        ucb.update(arm, 1 if arm == "arm2" else 0)
    assert first_three == ["arm1", "arm2", "arm3"]

    # Next pull should prefer arm2 (higher empirical reward, equal n=1)
    next_arm, _ = ucb.select_arm()
    assert next_arm == "arm2"

    with pytest.raises(ValueError):
        ucb.update("arm1", -1)


def test_zero_reward_and_multi_arm_scenarios() -> None:
    arms = [
        {"name": "arm_a", "true_reward_rate": 0.0},
        {"name": "arm_b", "true_reward_rate": 0.0},
        {"name": "arm_c", "true_reward_rate": 0.0},
        {"name": "arm_d", "true_reward_rate": 0.0},
    ]
    res, events = run_bandit_experiment(
        source_label="zero_reward_4arm",
        study_design="bandit",
        algorithm=BanditAlgorithm.BOTH,
        arms_config=arms,
        rounds=80,
        random_state=12,
    )
    assert len(events) == 160
    for algo_key in ("thompson_sampling", "ucb1"):
        algo = res["algorithms"][algo_key]
        assert algo["total_reward"] == 0
        assert algo["cumulative_regret"] == 0.0
        assert sum(a["allocation_pct"] for a in algo["arms"]) == pytest.approx(100.0, abs=0.2)


def test_stationary_convergence_and_sublinear_regret() -> None:
    """Verify both TS and UCB1 converge to the best arm with sub-linear cumulative regret."""
    arms = [
        {"name": "low", "true_reward_rate": 0.05},
        {"name": "best", "true_reward_rate": 0.16},
        {"name": "mid", "true_reward_rate": 0.09},
    ]
    ts_allocs, ucb_allocs = [], []
    for seed in (42, 43, 44):
        res, events = run_bandit_experiment(
            source_label="convergence_sim",
            study_design="bandit",
            algorithm=BanditAlgorithm.BOTH,
            arms_config=arms,
            rounds=2500,
            random_state=seed,
        )
        for algo_key in ("thompson_sampling", "ucb1"):
            info = res["algorithms"][algo_key]
            assert info["best_performing_arm_empirical"] == "best"
            assert info["best_arm_allocation_pct"] > 50.0  # strictly above 33.3% uniform
            assert info["regret_reduction_vs_uniform_pct"] > 30.0

            # Sub-linear regret: marginal regret in second half < first half
            algo_events = [e for e in events if e["algorithm"] == algo_key]
            mid_regret = algo_events[1249]["cumulative_regret"]
            final_regret = algo_events[-1]["cumulative_regret"]
            assert (final_regret - mid_regret) < mid_regret

        ts_allocs.append(res["algorithms"]["thompson_sampling"]["best_arm_allocation_pct"])
        ucb_allocs.append(res["algorithms"]["ucb1"]["best_arm_allocation_pct"])

    assert float(np.mean(ts_allocs)) > 75.0
    assert float(np.mean(ucb_allocs)) > 55.0


def test_invalid_bandit_dataset_rejected() -> None:
    with pytest.raises(ValidationError) as exc1:
        validate_bandit_dataset(
            pd.DataFrame({"arm": ["a", "b", "a", "b"], "reward": [0, 2, 1, 0]}),
            "arm",
            "reward",
        )
    assert exc1.value.code == "INVALID_REWARD_VALUES"

    with pytest.raises(ValidationError) as exc2:
        validate_bandit_dataset(
            pd.DataFrame({"arm": ["only_one"] * 5, "reward": [0, 1, 0, 1, 0]}),
            "arm",
            "reward",
        )
    assert exc2.value.code == "INSUFFICIENT_ARMS"


def test_bandit_api_worker_events_persistence_and_observed_dataset_regret_guardrail(
    client: TestClient, db_session_factory: sessionmaker, session_headers
) -> None:
    headers = session_headers("bnd_e2e")
    # 1. Observational dataset must be blocked
    obs = client.post(
        "/datasets/upload",
        data={"session_id": "bnd_e2e", "study_design": "observational"},
        files={"file": ("obs.csv", b"a,b\n1,0\n2,1\n3,0\n4,1\n", "text/csv")},
        headers=headers,
    ).json()
    blocked = client.post(
        "/experiments/bandit",
        json={"session_id": "bnd_e2e", "dataset_id": obs["id"]},
        headers=headers,
    )
    assert blocked.status_code == 422
    assert blocked.json()["error"]["code"] == "STUDY_DESIGN_MISMATCH"

    # 2. Simulation mode via API + worker + event persistence
    sim_enq = client.post(
        "/experiments/bandit",
        json={
            "session_id": "bnd_e2e",
            "algorithm": "both",
            "reward_metric": "converted",
            "rounds": 250,
            "arms": [
                {"name": "ctrl", "true_reward_rate": 0.08},
                {"name": "best", "true_reward_rate": 0.18},
            ],
        },
        headers=headers,
    )
    assert sim_enq.status_code == 202, sim_enq.text
    sim_job_id = sim_enq.json()["job_id"]
    sim_run_id = sim_enq.json()["run_id"]

    with db_session_factory() as worker_db:
        assert process_one_job(db=worker_db, worker_id="bandit-w1") is True

    job = client.get(f"/jobs/{sim_job_id}", headers=headers).json()
    assert job["status"] == "completed", job
    assert job["result_json"]["framing"] == "traffic_optimization"
    assert job["result_json"]["total_events_persisted"] == 500

    # Verify pull-level events persisted in bandit_events table
    events_resp = client.get(
        f"/experiments/bandit/{sim_run_id}/events",
        params={"algorithm": "thompson_sampling", "limit": 50},
        headers=headers,
    )
    assert events_resp.status_code == 200
    evs = events_resp.json()
    assert len(evs) == 50
    assert evs[0]["pull_number"] == 1
    assert 0.0 < evs[0]["propensity"] <= 1.0
    assert evs[0]["cumulative_regret"] is not None

    # 3. Observed dataset replay mode must NOT fabricate oracle regret
    ds = client.post(
        "/datasets/samples/synthetic_bandit_arms/load",
        params={"session_id": "bnd_e2e"},
        headers=headers,
    ).json()
    obs_enq = client.post(
        "/experiments/bandit",
        json={
            "session_id": "bnd_e2e",
            "dataset_id": ds["id"],
            "arm_column": "arm",
            "reward_column": "reward",
            "algorithm": "thompson_sampling",
        },
        headers=headers,
    )
    assert obs_enq.status_code == 202
    obs_job_id = obs_enq.json()["job_id"]

    with db_session_factory() as worker_db:
        assert process_one_job(db=worker_db, worker_id="bandit-w1") is True

    obs_job = client.get(f"/jobs/{obs_job_id}", headers=headers).json()
    assert obs_job["status"] == "completed"
    ts_obs = obs_job["result_json"]["algorithms"]["thompson_sampling"]
    assert ts_obs["regret_available"] is False
    assert ts_obs["cumulative_regret"] is None

    # 4. History endpoint returns both runs
    hist = client.get(
        "/experiments/history",
        params={"session_id": "bnd_e2e", "engine_type": "bandit"},
        headers=headers,
    )
    assert hist.status_code == 200
    assert len(hist.json()) == 2


def test_observed_replay_emits_uniform_logging_assumption_warning_and_omits_regret() -> None:
    df_obs = pd.DataFrame({
        "arm": ["a", "b", "a", "b"] * 25,
        "reward": [0, 1, 0, 1] * 25,
    })
    rep_res, _ = run_bandit_experiment(
        source_label="obs_log.csv",
        study_design="bandit",
        algorithm=BanditAlgorithm.BOTH,
        df=df_obs,
        arm_column="arm",
        reward_column="reward",
        random_state=7,
    )
    assert rep_res["evaluation_mode"] == "observed_replay"
    assert len(rep_res["warnings"]) >= 1
    assert "rejection sampling" in rep_res["warnings"][0].lower()
    assert "non-uniform" in rep_res["warnings"][0].lower()
    for algo_key in ("thompson_sampling", "ucb1"):
        algo = rep_res["algorithms"][algo_key]
        assert algo["regret_available"] is False
        assert algo["cumulative_regret"] is None


def test_bandit_controlled_5_12_8_multi_seed_learning_and_uniform_baseline() -> None:
    """Verify TS & UCB1 learn Variant A (12%) > Variant B (8%) > Control (5%) across multiple seeds."""
    arms = [
        {"name": "Control", "true_reward_rate": 0.05},
        {"name": "Variant A", "true_reward_rate": 0.12},
        {"name": "Variant B", "true_reward_rate": 0.08},
    ]

    for seed in (42, 101, 202, 303):
        res, _ = run_bandit_experiment(
            source_label="sim_5_12_8",
            study_design="bandit",
            algorithm=BanditAlgorithm.BOTH,
            arms_config=arms,
            rounds=3000,
            random_state=seed,
        )
        for algo_key in ("thompson_sampling", "ucb1"):
            algo = res["algorithms"][algo_key]
            assert algo["oracle_best_arm"] == "Variant A"
            # Must allocate more than uniform random (33.33%) to Variant A
            assert algo["best_arm_allocation_pct"] > 35.0
            # Must beat uniform random baseline regret
            assert algo["cumulative_regret"] < algo["uniform_random_baseline"]["expected_cumulative_regret"]
            # Must distinguish true, observed, and estimated conversion rates
            for arm_info in algo["arms"]:
                assert "true_conversion_rate" in arm_info
                assert "observed_conversion_rate" in arm_info
                assert "estimated_conversion_rate" in arm_info

    # Changing underlying conversion probabilities must change which arm wins
    flipped_arms = [
        {"name": "Control", "true_reward_rate": 0.18},
        {"name": "Variant A", "true_reward_rate": 0.04},
        {"name": "Variant B", "true_reward_rate": 0.06},
    ]
    flipped_res, _ = run_bandit_experiment(
        source_label="sim_flipped",
        study_design="bandit",
        algorithm=BanditAlgorithm.BOTH,
        arms_config=flipped_arms,
        rounds=2000,
        random_state=42,
    )
    assert flipped_res["algorithms"]["thompson_sampling"]["best_performing_arm_empirical"] == "Control"
    assert flipped_res["algorithms"]["ucb1"]["best_performing_arm_empirical"] == "Control"


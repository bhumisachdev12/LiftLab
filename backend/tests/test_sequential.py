import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.core.errors import ValidationError
from app.engines.sequential.alpha_spending import run_alpha_spending_sequence
from app.engines.sequential.msprt import run_msprt_sequence
from app.engines.sequential.validator import (
    CumulativeCheckpoint,
    build_checkpoints_from_dataframe,
    build_checkpoints_from_inputs,
)
from app.worker import process_one_job


def _simulate_stream(
    rng: np.random.Generator,
    p_c: float,
    p_t: float,
    n_per_look_per_group: int,
    n_looks: int,
) -> list[CumulativeCheckpoint]:
    c_conv = rng.binomial(n_per_look_per_group, p_c, size=n_looks)
    t_conv = rng.binomial(n_per_look_per_group, p_t, size=n_looks)
    cum_c = np.cumsum(c_conv)
    cum_t = np.cumsum(t_conv)
    return [
        CumulativeCheckpoint(
            step=i + 1,
            label=f"Look {i + 1}",
            control_n=(i + 1) * n_per_look_per_group,
            control_conversions=int(cum_c[i]),
            treatment_n=(i + 1) * n_per_look_per_group,
            treatment_conversions=int(cum_t[i]),
        )
        for i in range(n_looks)
    ]


def test_null_simulations_validate_type_1_error_control() -> None:
    """Monte Carlo null simulation (p_C == p_T == 0.10 across 10 looks) verifies Type I error <= alpha."""
    rng = np.random.default_rng(2026)
    n_sims = 400
    alpha = 0.05

    msprt_false_positives = 0
    alpha_spend_false_positives = 0

    for _ in range(n_sims):
        ckpts = _simulate_stream(rng, p_c=0.10, p_t=0.10, n_per_look_per_group=250, n_looks=10)
        res_m = run_msprt_sequence(ckpts, alpha=alpha, tau=0.05, min_sample_per_group=50)
        if res_m["current_decision"] == "STOP_EFFICACY":
            msprt_false_positives += 1

        res_a = run_alpha_spending_sequence(
            ckpts, alpha=alpha, min_sample_per_group=50, enable_futility=False
        )
        if res_a["current_decision"] == "STOP_EFFICACY":
            alpha_spend_false_positives += 1

    msprt_fpr = msprt_false_positives / n_sims
    alpha_spend_fpr = alpha_spend_false_positives / n_sims

    # Both must stay tightly controlled (naive 10-look peeking at p<0.05 yields ~19% FPR)
    assert msprt_fpr <= 0.06, f"mSPRT empirical Type I error too high: {msprt_fpr:.4f}"
    assert alpha_spend_fpr <= 0.065, f"Alpha-spending empirical Type I error too high: {alpha_spend_fpr:.4f}"


def test_alternative_simulations_validate_detection_power() -> None:
    """Monte Carlo alternative simulation (p_C=0.10, p_T=0.145) verifies >= 80% power."""
    rng = np.random.default_rng(99)
    n_sims = 200
    alpha = 0.05

    msprt_detections = 0
    alpha_spend_detections = 0

    for _ in range(n_sims):
        ckpts = _simulate_stream(rng, p_c=0.10, p_t=0.145, n_per_look_per_group=250, n_looks=10)
        if run_msprt_sequence(ckpts, alpha=alpha, tau=0.05, min_sample_per_group=50)["current_decision"] == "STOP_EFFICACY":
            msprt_detections += 1
        if run_alpha_spending_sequence(ckpts, alpha=alpha, min_sample_per_group=50, enable_futility=False)["current_decision"] == "STOP_EFFICACY":
            alpha_spend_detections += 1

    assert (msprt_detections / n_sims) >= 0.80
    assert (alpha_spend_detections / n_sims) >= 0.85


def test_early_stopping_and_futility_scenarios() -> None:
    # 1. Strong positive effect -> stops early for efficacy
    rng = np.random.default_rng(11)
    strong_ckpts = _simulate_stream(rng, p_c=0.10, p_t=0.18, n_per_look_per_group=250, n_looks=10)
    msprt_res = run_msprt_sequence(strong_ckpts, alpha=0.05, tau=0.05, min_sample_per_group=50)
    obf_res = run_alpha_spending_sequence(strong_ckpts, alpha=0.05, min_sample_per_group=50)
    assert msprt_res["current_decision"] == "STOP_EFFICACY"
    assert msprt_res["stopped_early"] is True
    assert obf_res["current_decision"] == "STOP_EFFICACY"
    assert obf_res["stopped_early"] is True

    # 2. Futility scenario under alpha-spending (0% lift at 75%+ info fraction with MDE=0.05)
    futile_ckpts = [
        CumulativeCheckpoint(step=i + 1, label=f"L{i+1}", control_n=(i + 1) * 400, control_conversions=(i + 1) * 40, treatment_n=(i + 1) * 400, treatment_conversions=(i + 1) * 40)
        for i in range(6)
    ]
    fut_res = run_alpha_spending_sequence(
        futile_ckpts,
        alpha=0.05,
        min_sample_per_group=50,
        enable_futility=True,
        futility_mde=0.05,
        futility_cp_threshold=0.15,
        futility_min_info_fraction=0.35,
    )
    assert fut_res["current_decision"] == "STOP_FUTILITY"
    assert fut_res["stopped_early"] is True


def test_small_samples_unequal_groups_and_degenerate_inputs() -> None:
    # 1. Small sample gating prevents premature stopping even with 100% vs 0% in first 10 users
    tiny_ckpts = [
        CumulativeCheckpoint(step=1, label="Early", control_n=10, control_conversions=0, treatment_n=10, treatment_conversions=10),
        CumulativeCheckpoint(step=2, label="Later", control_n=20, control_conversions=0, treatment_n=20, treatment_conversions=20),
    ]
    gated = run_msprt_sequence(tiny_ckpts, alpha=0.05, min_sample_per_group=50)
    assert gated["current_decision"] == "CONTINUE"
    assert "Minimum sample requirement" in gated["decision_explanation"]

    # 2. Zero conversions (0/n vs 0/n) does not crash
    zero_ckpts = [
        CumulativeCheckpoint(step=1, label="L1", control_n=100, control_conversions=0, treatment_n=100, treatment_conversions=0),
        CumulativeCheckpoint(step=2, label="L2", control_n=200, control_conversions=0, treatment_n=200, treatment_conversions=0),
    ]
    assert run_msprt_sequence(zero_ckpts)["current_decision"] == "CONTINUE"
    assert run_alpha_spending_sequence(zero_ckpts, enable_futility=False)["current_decision"] == "CONTINUE"

    # 3. Unequal group sizes (75/25)
    unequal_ckpts = [
        CumulativeCheckpoint(step=i + 1, label=f"U{i+1}", control_n=(i + 1) * 300, control_conversions=(i + 1) * 30, treatment_n=(i + 1) * 100, treatment_conversions=(i + 1) * 18)
        for i in range(5)
    ]
    res_unequal = run_alpha_spending_sequence(unequal_ckpts, alpha=0.05, min_sample_per_group=50)
    assert res_unequal["current_summary"]["control_n"] == 1500
    assert res_unequal["current_summary"]["treatment_n"] == 500

    # 4. Invalid inputs
    with pytest.raises(ValidationError) as exc_mono:
        build_checkpoints_from_inputs(
            [
                {"label": "A", "control_n": 100, "control_conversions": 10, "treatment_n": 100, "treatment_conversions": 15},
                {"label": "B", "control_n": 80, "control_conversions": 10, "treatment_n": 100, "treatment_conversions": 15},
            ],
            are_cumulative=True,
        )
    assert exc_mono.value.code == "NON_MONOTONIC_CHECKPOINTS"

    with pytest.raises(ValidationError) as exc_grp:
        build_checkpoints_from_dataframe(
            pd.DataFrame({"checkpoint": [1, 1, 2, 2], "group": ["control", "bad", "control", "treatment"], "converted": [0, 1, 0, 1]}),
            group_column="group",
            control_label="control",
            treatment_label="treatment",
            conversion_column="converted",
            checkpoint_column="checkpoint",
        )
    assert exc_grp.value.code == "INVALID_GROUP_ASSIGNMENT"


def test_sequential_api_worker_and_persistence_end_to_end(
    client: TestClient, db_session_factory: sessionmaker, session_headers
) -> None:
    headers = session_headers("seq_e2e")
    # 1. Observational dataset must be rejected
    obs_up = client.post(
        "/datasets/upload",
        data={"session_id": "seq_e2e", "study_design": "observational"},
        files={"file": ("obs.csv", b"x,y\n1,0\n2,1\n3,0\n4,1\n", "text/csv")},
        headers=headers,
    )
    obs_id = obs_up.json()["id"]
    blocked = client.post(
        "/experiments/sequential",
        json={"session_id": "seq_e2e", "dataset_id": obs_id},
        headers=headers,
    )
    assert blocked.status_code == 422
    assert blocked.json()["error"]["code"] == "STUDY_DESIGN_MISMATCH"

    # 2. Load synthetic sequential dataset & run both mSPRT and alpha-spending via worker
    ds = client.post(
        "/datasets/samples/synthetic_sequential_ab/load",
        params={"session_id": "seq_e2e"},
        headers=headers,
    ).json()

    for method in ("msprt", "alpha_spending"):
        enq = client.post(
            "/experiments/sequential",
            json={
                "session_id": "seq_e2e",
                "dataset_id": ds["id"],
                "checkpoint_column": "checkpoint",
                "group_column": "group",
                "control_label": "control",
                "treatment_label": "treatment",
                "conversion_column": "converted",
                "user_id_column": "user_id",
                "method": method,
                "alpha": 0.05,
                "min_sample_per_group": 50,
            },
            headers=headers,
        )
        assert enq.status_code == 202, enq.text
        job_id = enq.json()["job_id"]

        with db_session_factory() as worker_db:
            assert process_one_job(db=worker_db, worker_id="seq-worker") is True

        job = client.get(f"/jobs/{job_id}", headers=headers).json()
        assert job["status"] == "completed", job
        res = job["result_json"]
        assert res["method"] == method
        assert res["total_checkpoints"] == 10
        assert res["methodology_guardrails"]["repeated_fixed_alpha_tests_used"] is False
        assert res["current_decision"] in ("CONTINUE", "STOP_EFFICACY", "STOP_FUTILITY")

    # 3. Inline checkpoints submission
    inline_enq = client.post(
        "/experiments/sequential",
        json={
            "session_id": "seq_e2e",
            "method": "msprt",
            "alpha": 0.05,
            "min_sample_per_group": 50,
            "checkpoints_are_cumulative": False,
            "checkpoints": [
                {"label": "Day 1", "control_n": 200, "control_conversions": 20, "treatment_n": 200, "treatment_conversions": 28},
                {"label": "Day 2", "control_n": 200, "control_conversions": 18, "treatment_n": 200, "treatment_conversions": 35},
            ],
        },
        headers=headers,
    )
    assert inline_enq.status_code == 202
    with db_session_factory() as worker_db:
        assert process_one_job(db=worker_db, worker_id="seq-worker") is True

    hist = client.get(
        "/experiments/history",
        params={"session_id": "seq_e2e", "engine_type": "sequential"},
        headers=headers,
    )
    assert hist.status_code == 200
    assert len(hist.json()) == 3


def test_two_sided_futility_negative_effects_and_timestamp_ordering() -> None:
    # 1. Negative treatment effect (-4 pp) must be caught by two-sided OBF efficacy,
    # NOT wrongly terminated as STOP_FUTILITY under positive MDE=0.03.
    rng = np.random.default_rng(2027)
    neg_eff = 0
    neg_fut = 0
    for _ in range(100):
        ckpts = _simulate_stream(rng, p_c=0.14, p_t=0.10, n_per_look_per_group=500, n_looks=10)
        res = run_alpha_spending_sequence(
            ckpts,
            alpha=0.05,
            min_sample_per_group=50,
            enable_futility=True,
            futility_mde=0.03,
        )
        assert res["parameters"]["hypothesis_type"] == "two_sided"
        if res["current_decision"] == "STOP_EFFICACY":
            neg_eff += 1
        elif res["current_decision"] == "STOP_FUTILITY":
            neg_fut += 1
    assert neg_eff >= 95
    assert neg_fut == 0

    # 2. Out-of-order discrete string timestamps sort chronologically before cumulative aggregation
    df_ooo = pd.DataFrame({
        "timestamp": [
            "2026-01-03", "2026-01-03", "2026-01-03", "2026-01-03",
            "2026-01-01", "2026-01-01", "2026-01-01", "2026-01-01",
            "2026-01-02", "2026-01-02", "2026-01-02", "2026-01-02",
        ],
        "group": ["control", "control", "treatment", "treatment"] * 3,
        "converted": [
            1, 1, 1, 1,  # 2026-01-03: 2/2 vs 2/2
            0, 0, 1, 0,  # 2026-01-01: 0/2 vs 1/2
            0, 1, 0, 0,  # 2026-01-02: 1/2 vs 0/2
        ],
    })
    cks_ooo = build_checkpoints_from_dataframe(
        df_ooo,
        group_column="group",
        control_label="control",
        treatment_label="treatment",
        conversion_column="converted",
        checkpoint_column="timestamp",
    )
    assert [c.label for c in cks_ooo] == ["2026-01-01", "2026-01-02", "2026-01-03"]
    assert cks_ooo[0].control_conversions == 0 and cks_ooo[0].treatment_conversions == 1
    assert cks_ooo[1].control_conversions == 1 and cks_ooo[1].treatment_conversions == 1
    assert cks_ooo[2].control_conversions == 3 and cks_ooo[2].treatment_conversions == 3

    # 3. Invalid timestamps must raise explicit INVALID_TIMESTAMPS error
    df_bad_ts = pd.DataFrame({
        "timestamp": ["2026-01-01", "not_a_timestamp", "2026-01-02", "2026-01-03"],
        "group": ["control", "treatment", "control", "treatment"],
        "converted": [0, 1, 0, 1],
    })
    with pytest.raises(ValidationError) as exc_ts:
        build_checkpoints_from_dataframe(
            df_bad_ts,
            group_column="group",
            control_label="control",
            treatment_label="treatment",
            conversion_column="converted",
            checkpoint_column="timestamp",
        )
    assert exc_ts.value.code == "INVALID_TIMESTAMPS"


def test_alpha_spending_planned_max_n_and_duplicate_user_ids() -> None:
    from app.engines.sequential.runner import run_sequential_analysis
    from app.schemas.sequential import SequentialMethod

    # 1. Interim alpha_spending with planned_max_n > final_n uses partial info fraction (< 1.0)
    cks = [
        {"label": "batch_1", "control_n": 250, "control_conversions": 25, "treatment_n": 250, "treatment_conversions": 40},
        {"label": "batch_2", "control_n": 250, "control_conversions": 25, "treatment_n": 250, "treatment_conversions": 40},
    ]
    res_full = run_sequential_analysis(
        source_label="interim_test",
        study_design="sequential",
        raw_checkpoints=cks,
        method=SequentialMethod.ALPHA_SPENDING,
        alpha=0.05,
    )
    res_interim = run_sequential_analysis(
        source_label="interim_test",
        study_design="sequential",
        raw_checkpoints=cks,
        method=SequentialMethod.ALPHA_SPENDING,
        alpha=0.05,
        planned_max_n=4000,
    )

    last_full = res_full["checkpoints"][-1]
    last_interim = res_interim["checkpoints"][-1]
    assert last_full["info_fraction"] == pytest.approx(1.0, abs=1e-4)
    assert last_interim["info_fraction"] == pytest.approx(0.25, abs=1e-4)
    assert last_interim["cumulative_alpha_spent"] < last_full["cumulative_alpha_spent"]
    assert last_interim["boundary_value"] > last_full["boundary_value"]

    # 2. Duplicate user IDs across sequential batches must raise DUPLICATE_USER_IDS
    df_dup = pd.DataFrame({
        "checkpoint": [1, 1, 2, 2],
        "user_id": ["u1", "u2", "u1", "u3"],
        "group": ["control", "treatment", "control", "treatment"],
        "converted": [0, 1, 0, 1],
    })
    with pytest.raises(ValidationError) as exc_dup:
        build_checkpoints_from_dataframe(
            df_dup,
            group_column="group",
            control_label="control",
            treatment_label="treatment",
            conversion_column="converted",
            checkpoint_column="checkpoint",
            user_id_column="user_id",
        )
    assert exc_dup.value.code == "DUPLICATE_USER_IDS"


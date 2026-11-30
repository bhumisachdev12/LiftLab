import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_effectsize, proportions_ztest

from app.core.errors import ValidationError
from app.engines.ab_testing.cuped import compute_cuped_adjustment
from app.engines.ab_testing.runner import run_classical_ab_analysis
from app.engines.ab_testing.stats import compute_primary_ab_stats
from app.engines.ab_testing.validator import validate_ab_dataframe
from app.worker import process_one_job


def test_ab_analytic_parity_with_known_treatment_effect() -> None:
    # Exact analytic counts: control 100/1000 (10%), treatment 150/1000 (15%)
    res = compute_primary_ab_stats(
        control_conversions=100,
        control_n=1000,
        treatment_conversions=150,
        treatment_n=1000,
        alpha=0.05,
        n_bootstraps=10000,
        random_state=42,
    )
    expected_z, expected_p = proportions_ztest([150, 100], [1000, 1000], alternative="two-sided")
    expected_ci = confint_proportions_2indep(150, 1000, 100, 1000, method="newcomb", compare="diff", alpha=0.05)
    expected_h = proportion_effectsize(0.15, 0.10)

    assert res["groups"]["control"]["conversion_rate"] == pytest.approx(0.10, abs=1e-6)
    assert res["groups"]["treatment"]["conversion_rate"] == pytest.approx(0.15, abs=1e-6)
    assert res["lift"]["absolute_lift"] == pytest.approx(0.05, abs=1e-6)
    assert res["lift"]["relative_lift_pct"] == pytest.approx(50.0, abs=1e-4)
    assert res["hypothesis_test"]["z_statistic"] == pytest.approx(float(expected_z), abs=1e-4)
    assert res["hypothesis_test"]["p_value"] == pytest.approx(float(expected_p), abs=1e-6)
    assert res["hypothesis_test"]["confidence_interval"][0] == pytest.approx(float(expected_ci[0]), abs=1e-6)
    assert res["hypothesis_test"]["confidence_interval"][1] == pytest.approx(float(expected_ci[1]), abs=1e-6)
    assert res["hypothesis_test"]["statistically_significant"] is True
    assert res["effect_size"]["cohens_h"] == pytest.approx(float(expected_h), abs=1e-4)
    assert res["bootstrap"]["supports_effect"] is True
    assert res["power"]["observed_power"] > 0.90


def test_ab_no_effect_and_zero_conversions_edge_cases() -> None:
    # 1. Exact no-effect scenario (50/500 vs 50/500)
    df_null = pd.DataFrame({
        "group": ["control"] * 500 + ["treatment"] * 500,
        "converted": ([1] * 50 + [0] * 450) * 2,
    })
    out_null = run_classical_ab_analysis(df_null, "null_test", "randomized")
    assert out_null["primary_metrics"]["lift"]["absolute_lift"] == 0.0
    assert out_null["primary_metrics"]["hypothesis_test"]["p_value"] == pytest.approx(1.0, abs=1e-6)
    assert out_null["decision"]["verdict"] == "INCONCLUSIVE"

    # 2. Zero conversions in both groups (0/100 vs 0/100) — no NaN/division-by-zero
    df_zero = pd.DataFrame({
        "group": ["control"] * 100 + ["treatment"] * 100,
        "converted": [0] * 200,
    })
    out_zero = run_classical_ab_analysis(df_zero, "zero_conv", "randomized")
    assert out_zero["primary_metrics"]["lift"]["relative_lift_pct"] is None
    assert out_zero["primary_metrics"]["hypothesis_test"]["p_value"] == 1.0
    assert out_zero["decision"]["verdict"] == "INCONCLUSIVE"

    # 3. Zero conversions in control only (0/200 vs 20/200)
    df_ctrl_zero = pd.DataFrame({
        "group": ["control"] * 200 + ["treatment"] * 200,
        "converted": [0] * 200 + [1] * 20 + [0] * 180,
    })
    out_cz = run_classical_ab_analysis(df_ctrl_zero, "ctrl_zero", "randomized")
    assert out_cz["primary_metrics"]["lift"]["relative_lift_pct"] is None
    assert out_cz["primary_metrics"]["lift"]["absolute_lift"] == pytest.approx(0.10, abs=1e-6)
    assert out_cz["primary_metrics"]["hypothesis_test"]["statistically_significant"] is True


def test_ab_unequal_groups_and_srm_detection() -> None:
    df = pd.DataFrame({
        "group": ["control"] * 700 + ["treatment"] * 300,
        "converted": [1] * 70 + [0] * 630 + [1] * 45 + [0] * 255,
    })
    # Configured 70/30 split -> SRM passes
    ok = validate_ab_dataframe(
        df, "group", "control", "treatment", "converted", expected_control_ratio=0.70
    )
    assert ok.srm_result["passed"] is True
    assert ok.srm_result["srm_detected"] is False

    # Expected 50/50 split -> SRM triggers warning
    srm_fail = validate_ab_dataframe(
        df, "group", "control", "treatment", "converted", expected_control_ratio=0.50
    )
    assert srm_fail.srm_result["passed"] is False
    assert srm_fail.srm_result["srm_detected"] is True


def test_ab_validation_rejects_missing_invalid_groups_and_duplicates() -> None:
    # Missing values
    with pytest.raises(ValidationError) as exc1:
        validate_ab_dataframe(
            pd.DataFrame({"group": ["control", None], "converted": [0, 1]}),
            "group", "control", "treatment", "converted",
        )
    assert exc1.value.code == "MISSING_VALUES"

    # Invalid group assignment
    with pytest.raises(ValidationError) as exc2:
        validate_ab_dataframe(
            pd.DataFrame({"group": ["control", "treatment", "botched"], "converted": [0, 1, 0]}),
            "group", "control", "treatment", "converted",
        )
    assert exc2.value.code == "INVALID_GROUP_ASSIGNMENT"

    # Duplicate user IDs
    with pytest.raises(ValidationError) as exc3:
        validate_ab_dataframe(
            pd.DataFrame({
                "user_id": [1, 1, 2, 3],
                "group": ["control", "control", "treatment", "treatment"],
                "converted": [0, 1, 0, 1],
            }),
            "group", "control", "treatment", "converted", user_id_column="user_id",
        )
    assert exc3.value.code == "DUPLICATE_USER_IDS"

    # Invalid conversion values
    with pytest.raises(ValidationError) as exc4:
        validate_ab_dataframe(
            pd.DataFrame({"group": ["control", "treatment"], "converted": [0, 2]}),
            "group", "control", "treatment", "converted",
        )
    assert exc4.value.code == "INVALID_CONVERSION_VALUES"


def test_cuped_correlated_uncorrelated_and_post_treatment_covariates() -> None:
    rng = np.random.default_rng(77)
    n = 4000
    groups = rng.choice(["control", "treatment"], size=n, p=[0.5, 0.5])
    pre_corr = rng.normal(0.0, 1.0, size=n)
    pre_uncorr = rng.normal(0.0, 1.0, size=n)
    # Strong dependence on pre_corr + modest treatment effect
    probs = 1.0 / (1.0 + np.exp(-(-1.5 + 1.4 * pre_corr + np.where(groups == "treatment", 0.25, 0.0))))
    converted = rng.binomial(1, probs)
    # Post-treatment covariate directly affected by treatment assignment
    post_cov = converted * 10.0 + np.where(groups == "treatment", 5.0, 0.0) + rng.normal(0, 0.5, size=n)

    df = pd.DataFrame({
        "group": groups,
        "converted": converted,
        "pre_corr": pre_corr,
        "pre_uncorr": pre_uncorr,
        "bad_signal": post_cov,
        "post_score": pre_corr,  # post_* naming check
    })

    # 1. Correlated pre-experiment covariate -> measurable variance reduction & tighter SE
    cuped_corr = compute_cuped_adjustment(
        df, "group", "control", "treatment", "converted", "pre_corr"
    )
    assert abs(cuped_corr["covariate_outcome_correlation"]) > 0.35
    assert cuped_corr["adjusted_se"] < cuped_corr["original_se"]
    assert cuped_corr["variance_reduction_pct"] > 10.0
    assert cuped_corr["variance_reduced"] is True

    # 2. Uncorrelated pre-experiment covariate -> honestly measures ~0% reduction
    cuped_uncorr = compute_cuped_adjustment(
        df, "group", "control", "treatment", "converted", "pre_uncorr"
    )
    assert abs(cuped_uncorr["variance_reduction_pct"]) < 1.0
    assert cuped_uncorr["variance_reduced"] is False

    # 3. Post-treatment imbalanced covariate -> rejected with POST_TREATMENT_COVARIATE
    with pytest.raises(ValidationError) as exc_post:
        compute_cuped_adjustment(
            df, "group", "control", "treatment", "converted", "bad_signal"
        )
    assert exc_post.value.code == "POST_TREATMENT_COVARIATE"

    # 4. Post-treatment named covariate -> rejected
    with pytest.raises(ValidationError) as exc_name:
        compute_cuped_adjustment(
            df, "group", "control", "treatment", "converted", "post_score"
        )
    assert exc_name.value.code == "POST_TREATMENT_COVARIATE"


def test_ab_end_to_end_api_worker_persistence_and_observational_guardrail(
    client: TestClient, db_session_factory: sessionmaker, session_headers
) -> None:
    headers = session_headers("ab_e2e")
    # 1. Observational dataset must be rejected from /experiments/ab-test
    obs_csv = b"age,balance,y\n30,500,0\n45,1500,1\n"
    up_obs = client.post(
        "/datasets/upload",
        data={"session_id": "ab_e2e", "study_design": "observational"},
        files={"file": ("obs.csv", obs_csv, "text/csv")},
        headers=headers,
    )
    obs_id = up_obs.json()["id"]
    blocked = client.post(
        "/experiments/ab-test",
        json={"session_id": "ab_e2e", "dataset_id": obs_id},
        headers=headers,
    )
    assert blocked.status_code == 422
    assert blocked.json()["error"]["code"] == "STUDY_DESIGN_MISMATCH"

    # 2. Load synthetic randomized marketing A/B dataset and run with CUPED + guardrails + segments
    sample_resp = client.post(
        "/datasets/samples/synthetic_ab_marketing/load",
        params={"session_id": "ab_e2e"},
        headers=headers,
    )
    assert sample_resp.status_code == 201
    ds_id = sample_resp.json()["id"]

    enqueue_resp = client.post(
        "/experiments/ab-test",
        json={
            "session_id": "ab_e2e",
            "dataset_id": ds_id,
            "group_column": "group",
            "control_label": "control",
            "treatment_label": "treatment",
            "conversion_column": "converted",
            "user_id_column": "user_id",
            "cuped_covariate_column": "pre_experiment_score",
            "guardrail_columns": ["revenue", "refunded", "cancelled"],
            "segment_columns": ["device_type", "customer_type"],
            "alpha": 0.05,
        },
        headers=headers,
    )
    assert enqueue_resp.status_code == 202, enqueue_resp.text
    job_id = enqueue_resp.json()["job_id"]
    run_id = enqueue_resp.json()["run_id"]

    # 3. Execute in separate worker
    with db_session_factory() as worker_db:
        assert process_one_job(db=worker_db, worker_id="ab-worker-1") is True

    job = client.get(f"/jobs/{job_id}", headers=headers).json()
    assert job["status"] == "completed", job
    assert job["progress_pct"] == 100
    res = job["result_json"]
    assert res["cuped"]["variance_reduction_pct"] > 5.0
    assert res["guardrails"]["evaluated"] is True
    assert res["segments"]["evaluated"] is True
    assert res["validation"]["srm"]["passed"] is True

    # 4. Verify experiment history & run detail persistence
    hist = client.get(
        "/experiments/history",
        params={"session_id": "ab_e2e", "engine_type": "ab_test"},
        headers=headers,
    )
    assert hist.status_code == 200
    items = hist.json()
    assert len(items) == 1
    assert items[0]["id"] == run_id
    assert items[0]["status"] == "completed"
    assert items[0]["summary"]["cuped_variance_reduction_pct"] > 5.0

    run_detail = client.get(
        f"/experiments/runs/{run_id}",
        params={"session_id": "ab_e2e"},
        headers=headers,
    )
    assert run_detail.status_code == 200
    assert run_detail.json()["result_json"]["primary_metrics"]["lift"]["absolute_lift"] > 0


def test_z_sign_guardrail_non_null_counts_and_srm_threshold_decoupled() -> None:
    from app.engines.ab_testing.guardrails import evaluate_guardrails

    # 1. Positive vs negative lift must produce matching positive vs negative Z-statistic sign
    pos = compute_primary_ab_stats(100, 1000, 150, 1000, alpha=0.05, n_bootstraps=500)
    neg = compute_primary_ab_stats(150, 1000, 100, 1000, alpha=0.05, n_bootstraps=500)
    assert pos["lift"]["absolute_lift"] > 0
    assert pos["hypothesis_test"]["z_statistic"] > 0
    assert neg["lift"]["absolute_lift"] < 0
    assert neg["hypothesis_test"]["z_statistic"] < 0
    assert pos["hypothesis_test"]["z_statistic"] == pytest.approx(-neg["hypothesis_test"]["z_statistic"], abs=1e-4)

    # 2. Guardrails report non-null observation counts instead of raw dataframe lengths
    ctrl_df = pd.DataFrame({
        "converted": [0, 1, 0, 1, 0],
        "spend": [10.0, np.nan, 20.0, np.nan, 30.0],  # 3 non-null out of 5
    })
    trt_df = pd.DataFrame({
        "converted": [1, 1, 0, 1, 0],
        "spend": [12.0, 18.0, np.nan, 22.0, 28.0],  # 4 non-null out of 5
    })
    g_res = evaluate_guardrails(ctrl_df, trt_df, "converted", ["spend"], alpha=0.05)
    assert len(g_res["metrics"]) == 1
    assert g_res["metrics"][0]["n_control"] == 3
    assert g_res["metrics"][0]["n_treatment"] == 4

    # 3. SRM threshold (default 0.001) is decoupled from hypothesis alpha (0.05)
    # 545 vs 455 -> chi2=8.1, p=0.004427 (significant at 0.05, NOT below 0.001)
    df_mild_skew = pd.DataFrame({
        "group": ["control"] * 545 + ["treatment"] * 455,
        "converted": [1] * 55 + [0] * 490 + [1] * 50 + [0] * 405,
    })
    default_srm = validate_ab_dataframe(
        df_mild_skew, "group", "control", "treatment", "converted", alpha=0.05
    )
    assert default_srm.srm_result["srm_alpha"] == pytest.approx(0.001, abs=1e-9)
    assert default_srm.srm_result["p_value"] == pytest.approx(0.004427, abs=1e-4)
    assert default_srm.srm_result["passed"] is True
    assert default_srm.srm_result["srm_detected"] is False

    custom_srm = validate_ab_dataframe(
        df_mild_skew, "group", "control", "treatment", "converted", alpha=0.05, srm_alpha=0.01
    )
    assert custom_srm.srm_result["passed"] is False
    assert custom_srm.srm_result["srm_detected"] is True


def test_ab_audit_nine_scenarios_and_guardrail_segment_signs() -> None:
    from app.engines.ab_testing.guardrails import evaluate_guardrails
    from app.engines.ab_testing.runner import run_classical_ab_analysis
    from app.engines.ab_testing.segments import evaluate_segments

    # 1. No treatment effect
    no_eff = compute_primary_ab_stats(100, 1000, 100, 1000, alpha=0.05, n_bootstraps=500)
    assert no_eff["lift"]["absolute_lift"] == 0.0
    assert no_eff["hypothesis_test"]["z_statistic"] == 0.0
    assert no_eff["hypothesis_test"]["p_value"] == pytest.approx(1.0, abs=1e-6)
    assert no_eff["hypothesis_test"]["statistically_significant"] is False

    # 2 & 3. Positive and negative treatment effects
    pos_eff = compute_primary_ab_stats(100, 1000, 160, 1000, alpha=0.05, n_bootstraps=500)
    neg_eff = compute_primary_ab_stats(160, 1000, 100, 1000, alpha=0.05, n_bootstraps=500)
    assert pos_eff["lift"]["absolute_lift"] > 0 and pos_eff["hypothesis_test"]["z_statistic"] > 0
    assert neg_eff["lift"]["absolute_lift"] < 0 and neg_eff["hypothesis_test"]["z_statistic"] < 0
    assert pos_eff["hypothesis_test"]["statistically_significant"] is True
    assert neg_eff["hypothesis_test"]["statistically_significant"] is True

    # 4. Unequal traffic allocation (70/30) with matching expected_control_ratio=0.7
    df_7030 = pd.DataFrame({
        "variant": ["Control"] * 700 + ["Variant_A"] * 300,
        "converted": [1] * 70 + [0] * 630 + [1] * 54 + [0] * 246,
    })
    res_7030 = run_classical_ab_analysis(
        df=df_7030,
        dataset_name="unequal_7030.csv",
        study_design="randomized",
        group_column="variant",
        control_label="Control",
        treatment_label="Variant_A",
        conversion_column="converted",
        expected_control_ratio=0.7,
        n_bootstraps=500,
    )
    assert res_7030["validation"]["srm"]["passed"] is True
    assert res_7030["primary_metrics"]["groups"]["control"]["label"] == "Control"
    assert res_7030["primary_metrics"]["groups"]["treatment"]["label"] == "Variant_A"

    # 5. Three-arm experiment: blocked without allow_multi_arm_subset, succeeds with deliberate subset
    df_3arm = pd.DataFrame({
        "variant": ["Control"] * 200 + ["Variant_A"] * 200 + ["Variant_B"] * 200,
        "converted": [1] * 20 + [0] * 180 + [1] * 40 + [0] * 160 + [1] * 30 + [0] * 170,
    })
    with pytest.raises(ValidationError) as exc_3arm:
        validate_ab_dataframe(df_3arm, "variant", "Control", "Variant_A", "converted")
    assert exc_3arm.value.code == "INVALID_GROUP_ASSIGNMENT"
    assert exc_3arm.value.details["group_sample_sizes"]["Variant_B"] == 200

    res_3arm = run_classical_ab_analysis(
        df=df_3arm,
        dataset_name="three_arm.csv",
        study_design="randomized",
        group_column="variant",
        control_label="Control",
        treatment_label="Variant_A",
        conversion_column="converted",
        allow_multi_arm_subset=True,
        n_bootstraps=500,
    )
    assert res_3arm["validation"]["total_users"] == 400
    assert res_3arm["validation"]["excluded_groups"] == {"Variant_B": 200}
    assert res_3arm["primary_metrics"]["groups"]["control"]["label"] == "Control"
    assert res_3arm["primary_metrics"]["groups"]["treatment"]["label"] == "Variant_A"

    # 6. Missing outcomes
    df_missing = pd.DataFrame({
        "variant": ["Control", "Control", "Variant_A", "Variant_A"],
        "converted": [0, None, 1, 0],
    })
    with pytest.raises(ValidationError) as exc_missing:
        validate_ab_dataframe(df_missing, "variant", "Control", "Variant_A", "converted")
    assert exc_missing.value.code == "MISSING_VALUES"

    # 7. Invalid assignment labels
    with pytest.raises(ValidationError) as exc_invalid_lbl:
        validate_ab_dataframe(df_3arm, "variant", "Control", "NonExistentArm", "converted", allow_multi_arm_subset=True)
    assert exc_invalid_lbl.value.code == "INVALID_GROUP_ASSIGNMENT"

    # 8. Zero conversions in one group + extreme 0% vs 100% anomaly detection
    zero_ctrl = compute_primary_ab_stats(0, 100, 12, 100, alpha=0.05, n_bootstraps=500)
    assert zero_ctrl["lift"]["relative_lift_pct"] is None
    assert zero_ctrl["extreme_conversion_anomaly"] is False

    df_extreme = pd.DataFrame({
        "proxy": ["0"] * 100 + ["1"] * 100,
        "converted": [0] * 100 + [1] * 100,
    })
    res_extreme = run_classical_ab_analysis(
        df=df_extreme,
        dataset_name="extreme.csv",
        study_design="randomized",
        group_column="proxy",
        control_label="0",
        treatment_label="1",
        conversion_column="converted",
        n_bootstraps=500,
    )
    assert res_extreme["primary_metrics"]["extreme_conversion_anomaly"] is True
    assert any("Extreme conversion separation" in w for w in res_extreme["validation"]["warnings"])

    # 9. Incorrect column mapping (group_column == conversion_column)
    with pytest.raises(ValidationError) as exc_same_col:
        validate_ab_dataframe(df_extreme, "converted", "0", "1", "converted")
    assert exc_same_col.value.code == "IDENTICAL_GROUP_AND_CONVERSION_COLUMNS"

    # Guardrail & segment Z-stat sign must match (treatment - control)
    c_df = pd.DataFrame({"converted": [0] * 50, "refunded": [0] * 45 + [1] * 5, "spend": [10.0, 12.0] * 25})
    t_df = pd.DataFrame({"converted": [1] * 50, "refunded": [0] * 35 + [1] * 15, "spend": [20.0, 22.0] * 25})
    g_out = evaluate_guardrails(c_df, t_df, "converted", ["refunded", "spend"])
    for m in g_out["metrics"]:
        assert m["difference"] > 0 and m["test_statistic"] > 0

    seg_df = pd.DataFrame({
        "group": ["control"] * 100 + ["treatment"] * 100,
        "converted": [1] * 10 + [0] * 90 + [1] * 30 + [0] * 70,
        "device": ["Mobile"] * 200,
    })
    seg_out = evaluate_segments(seg_df, "group", "control", "treatment", "converted", ["device"])
    assert seg_out["segments"][0]["absolute_lift"] > 0
    assert seg_out["segments"][0]["z_statistic"] > 0



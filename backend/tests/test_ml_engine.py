from io import StringIO
from uuid import UUID

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.worker import process_one_job


def _make_synthetic_churn_csv(n: int = 240, seed: int = 123) -> bytes:
    """Create a synthetic imbalanced churn CSV with IDs, constants, missing values, and mixed dtypes."""
    rng = np.random.default_rng(seed)
    customer_ids = [f"CUST-{10000 + i}" for i in range(n)]
    tenure = rng.integers(1, 60, size=n).astype(float)
    monthly_spend = np.round(rng.uniform(20.0, 200.0, size=n), 2)
    plan = rng.choice(["basic", "pro", "enterprise"], size=n, p=[0.5, 0.35, 0.15])
    auto_pay = rng.choice([True, False], size=n, p=[0.6, 0.4])
    constant_region = ["global"] * n

    # Introduce missing values
    tenure[rng.random(n) < 0.10] = np.nan
    plan_series = pd.Series(plan, dtype=object)
    plan_series[rng.random(n) < 0.08] = np.nan

    # True signal: short tenure + high spend + non-autopay increases churn
    logit = -2.0 - 0.04 * np.nan_to_num(tenure, nan=20.0) + 0.012 * monthly_spend + np.where(~auto_pay, 0.9, -0.3)
    probs = 1.0 / (1.0 + np.exp(-logit))
    churn_flag = rng.binomial(1, probs)
    churn_label = np.where(churn_flag == 1, "churned", "retained")

    df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "tenure_months": tenure,
            "monthly_spend": monthly_spend,
            "plan_tier": plan_series,
            "auto_pay": auto_pay,
            "constant_region": constant_region,
            "churn_status": churn_label,
        }
    )
    return df.to_csv(index=False).encode("utf-8")


def test_end_to_end_dataset_agnostic_ml_train_persist_and_predict(
    client: TestClient, db_session_factory: sessionmaker, session_headers
) -> None:
    headers = session_headers("ml_e2e")
    csv_bytes = _make_synthetic_churn_csv(n=260, seed=7)
    up = client.post(
        "/datasets/upload",
        data={"session_id": "ml_e2e", "study_design": "observational"},
        files={"file": ("saas_churn.csv", csv_bytes, "text/csv")},
        headers=headers,
    )
    assert up.status_code == 201, up.text
    dataset_id = up.json()["id"]

    # 1. Pre-training validation
    val_resp = client.post(
        "/ml/validate",
        json={
            "dataset_id": dataset_id,
            "target_column": "churn_status",
            "training_mode": "fast",
        },
        headers=headers,
    )
    assert val_resp.status_code == 200, val_resp.text
    val = val_resp.json()
    assert val["valid"] is True
    assert val["target_mapping"]["1"] == "churned"
    assert val["target_mapping"]["0"] == "retained"
    dropped_names = {d["column"]: d["reason"] for d in val["dropped_columns"]}
    assert dropped_names["customer_id"] == "detected_identifier"
    assert dropped_names["constant_region"] == "constant_column"
    assert "tenure_months" in val["numeric_features"]
    assert "plan_tier" in val["categorical_features"]

    # 2. Enqueue async training job
    train_resp = client.post(
        "/ml/train",
        json={
            "session_id": "ml_e2e",
            "dataset_id": dataset_id,
            "target_column": "churn_status",
            "training_mode": "fast",
            "model_preference": "auto",
        },
        headers=headers,
    )
    assert train_resp.status_code == 202, train_resp.text
    job_id = train_resp.json()["job_id"]
    run_id = train_resp.json()["run_id"]

    # 3. Execute in separate worker
    with db_session_factory() as worker_db:
        processed = process_one_job(db=worker_db, worker_id="ml-test-worker")
        assert processed is True

    job_resp = client.get(f"/jobs/{job_id}", headers=headers)
    assert job_resp.status_code == 200
    job_body = job_resp.json()
    assert job_body["status"] == "completed", job_body
    assert job_body["progress_pct"] == 100
    result = job_body["result_json"]

    # Verify expanded dataset-aware candidate portfolio trained & evaluated with strict guardrails
    assert len(result["model_comparison"]) >= 5
    model_names = {m["model"] for m in result["model_comparison"]}
    assert {
        "Logistic Regression",
        "Random Forest",
        "Extra Trees",
        "HistGradientBoosting",
        "Tuned XGBoost",
        "Soft Voting Ensemble",
    }.issubset(model_names)
    assert "dataset_assessment" in result
    assert "feature_engineering" in result
    assert result["guardrails"]["test_set_used_for_threshold_tuning"] is False
    assert result["guardrails"]["test_set_used_for_hyperparameter_tuning"] is False
    assert result["guardrails"]["test_set_used_for_feature_engineering"] is False
    assert result["guardrails"]["test_set_used_for_model_selection"] is False
    assert result["guardrails"]["preprocessing_fitted_inside_cv_folds"] is True
    assert result["guardrails"]["causal_effect_claimed"] is False
    assert result["guardrails"]["dataset_is_observational"] is True
    assert result["cross_validation"]["logistic_regression"]["pr_auc"]["mean"] > 0
    assert result["cross_validation"]["xgboost_baseline"]["pr_auc"]["mean"] > 0
    assert len(result["cross_validation"]["candidates"]) >= 5
    assert result["selected_model_details"]["confusion_matrix"]["tp"] >= 0
    assert "classification_report" in result["selected_model_details"]
    assert "attention_records" in result and len(result["attention_records"]) > 0
    assert result["attention_records"][0]["record_id"].startswith("CUST-")
    assert result["attention_records"][0]["risk_level"] in ("High", "Medium", "Low")
    assert "what_to_do" in result["attention_records"][0]
    assert sum(result["risk_tier_counts"].values()) == result["data"]["test_rows"]

    # 4. Inspect persisted run & model metadata
    run_resp = client.get(f"/ml/runs/{run_id}", params={"session_id": "ml_e2e"}, headers=headers)
    assert run_resp.status_code == 200
    assert run_resp.json()["status"] == "completed"

    models_resp = client.get("/ml/models", params={"session_id": "ml_e2e"}, headers=headers)
    assert models_resp.status_code == 200
    models_list = models_resp.json()
    assert len(models_list) == 1
    model_id = models_list[0]["id"]

    detail_resp = client.get(f"/ml/models/{model_id}", headers=headers)
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["feature_schema"]["feature_columns"] == val["retained_features"]
    assert detail["target_mapping"]["1"] == "churned"

    # 5. Predict on unseen compatible data with REORDERED columns + unseen category + missing value
    pred_csv = (
        "auto_pay,plan_tier,monthly_spend,tenure_months,extra_notes\n"
        "False,vip_unseen,185.0,2,high_risk\n"
        "True,basic,25.0,,low_risk\n"
    ).encode("utf-8")
    pred_resp = client.post(
        "/ml/predict/csv",
        data={"model_id": model_id, "allow_extra_columns": "true"},
        files={"file": ("new_customers.csv", pred_csv, "text/csv")},
        headers=headers,
    )
    assert pred_resp.status_code == 200, pred_resp.text
    pred_body = pred_resp.json()
    assert pred_body["total_rows"] == 2
    assert pred_body["ignored_extra_columns"] == ["extra_notes"]
    assert len(pred_body["predictions"]) == 2
    for p in pred_body["predictions"]:
        assert 0.0 <= p["probability"] <= 1.0
        assert p["predicted_class"] in (0, 1)
        assert p["predicted_label"] in ("churned", "retained")
        assert p["risk_level"] in ("High", "Medium", "Low")
        assert p["record_id"] is not None
        assert p["what_to_do"]
    assert sum(pred_body["risk_tier_counts"].values()) == 2

    # 6. Missing prediction column -> 422
    bad_missing = client.post(
        "/ml/predict",
        json={
            "model_id": model_id,
            "rows": [{"monthly_spend": 100.0, "plan_tier": "pro"}],
        },
        headers=headers,
    )
    assert bad_missing.status_code == 422
    assert bad_missing.json()["error"]["code"] == "MISSING_PREDICTION_COLUMNS"

    # 7. Extra prediction column when strict (allow_extra_columns=False) -> 422
    bad_extra = client.post(
        "/ml/predict",
        json={
            "model_id": model_id,
            "rows": [
                {
                    "tenure_months": 10,
                    "monthly_spend": 50.0,
                    "plan_tier": "basic",
                    "auto_pay": True,
                    "unexpected": 999,
                }
            ],
            "allow_extra_columns": False,
        },
        headers=headers,
    )
    assert bad_extra.status_code == 422
    assert bad_extra.json()["error"]["code"] == "EXTRA_PREDICTION_COLUMNS"

    # 8. Invalid non-numeric value in numeric column -> 422
    bad_dtype = client.post(
        "/ml/predict",
        json={
            "model_id": model_id,
            "rows": [
                {
                    "tenure_months": "not_a_number",
                    "monthly_spend": 50.0,
                    "plan_tier": "basic",
                    "auto_pay": True,
                }
            ],
        },
        headers=headers,
    )
    assert bad_dtype.status_code == 422
    assert bad_dtype.json()["error"]["code"] == "INVALID_FEATURE_DTYPE"


def test_ml_validation_rejects_invalid_targets_and_detects_leakage(
    client: TestClient,
    session_headers,
) -> None:
    bad_headers = session_headers("ml_bad")
    leak_headers = session_headers("ml_leak")
    # 3-class target -> NON_BINARY_TARGET
    multi_csv = "\n".join(
        ["f1,f2,target"] + [f"{i},{i*2},{['a','b','c'][i%3]}" for i in range(40)]
    ).encode("utf-8")
    up1 = client.post(
        "/datasets/upload",
        data={"session_id": "ml_bad", "study_design": "observational"},
        files={"file": ("multi.csv", multi_csv, "text/csv")},
        headers=bad_headers,
    )
    ds_multi = up1.json()["id"]
    resp1 = client.post(
        "/ml/validate",
        json={"dataset_id": ds_multi, "target_column": "target"},
        headers=bad_headers,
    )
    assert resp1.status_code == 422
    assert resp1.json()["error"]["code"] == "NON_BINARY_TARGET"

    # Unknown target column -> TARGET_COLUMN_NOT_FOUND
    resp2 = client.post(
        "/ml/validate",
        json={"dataset_id": ds_multi, "target_column": "missing_col"},
        headers=bad_headers,
    )
    assert resp2.status_code == 422
    assert resp2.json()["error"]["code"] == "TARGET_COLUMN_NOT_FOUND"

    # Leakage detection (perfectly correlated numeric column)
    leak_rows = ["x_clean,leak_score,y"]
    for i in range(50):
        y = 1 if i % 5 == 0 else 0
        leak_rows.append(f"{i % 7},{float(y)},{y}")
    up2 = client.post(
        "/datasets/upload",
        data={"session_id": "ml_leak", "study_design": "observational"},
        files={"file": ("leak.csv", "\n".join(leak_rows).encode("utf-8"), "text/csv")},
        headers=leak_headers,
    )
    ds_leak = up2.json()["id"]
    resp3 = client.post(
        "/ml/validate",
        json={"dataset_id": ds_leak, "target_column": "y"},
        headers=leak_headers,
    )
    assert resp3.status_code == 200
    warnings_text = " ".join(resp3.json()["warnings"])
    assert "Potential target leakage" in warnings_text


def test_imbalanced_numeric_only_dataset_and_custom_threshold(
    client: TestClient, db_session_factory: sessionmaker, session_headers
) -> None:
    headers = session_headers("ml_imb")
    rng = np.random.default_rng(99)
    n = 180
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = ((x1 + 0.5 * x2) > 1.2).astype(int)  # ~11% positive class
    df = pd.DataFrame({"f1": x1, "f2": x2, "label": y})

    up = client.post(
        "/datasets/upload",
        data={"session_id": "ml_imb", "study_design": "observational"},
        files={"file": ("num_only.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
        headers=headers,
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    tr = client.post(
        "/ml/train",
        json={
            "session_id": "ml_imb",
            "dataset_id": ds_id,
            "target_column": "label",
            "training_mode": "fast",
            "custom_threshold": 0.45,
        },
        headers=headers,
    )
    assert tr.status_code == 202
    job_id = tr.json()["job_id"]

    with db_session_factory() as worker_db:
        assert process_one_job(db=worker_db, worker_id="w-imb") is True

    job = client.get(f"/jobs/{job_id}", headers=headers).json()
    assert job["status"] == "completed"
    res = job["result_json"]
    assert res["model_selection"]["selected_threshold"] == 0.45
    assert res["model_selection"]["custom_threshold_applied"] is True
    assert res["guardrails"]["threshold_selected_on_validation"] is False
    assert res["selected_model_details"]["metrics"]["roc_auc"] > 0.75
    assert "brier_score" in res["selected_model_details"]["metrics"]
    assert "majority_class_baseline_accuracy" in res["data"]
    assert "business_insights" in res


def test_numeric_string_with_blanks_target_priority_and_saved_model_metadata(
    client: TestClient, db_session_factory: sessionmaker, session_headers
) -> None:
    """Verify blank-padded numeric strings parse as numeric, targets rank above flags, and model summaries stay distinct."""
    headers = session_headers("ml_telco_style")
    rng = np.random.default_rng(2026)
    n = 220
    tenure = rng.integers(1, 72, size=n)
    monthly = np.round(rng.uniform(25.0, 115.0, size=n), 2)
    auto_pay = rng.choice(["True", "False"], size=n, p=[0.6, 0.4])
    total_charges = [
        " " if i < 6 else f"{round(float(tenure[i] * monthly[i]), 2)}"
        for i in range(n)
    ]
    logit = -1.6 - 0.03 * tenure + 0.015 * monthly + np.where(auto_pay == "False", 0.9, -0.3)
    churn_probs = 1.0 / (1.0 + np.exp(-logit))
    churned = np.where(rng.binomial(1, churn_probs) == 1, "yes", "no")

    df = pd.DataFrame(
        {
            "customer_id": [f"C-{i:04d}" for i in range(n)],
            "auto_pay": auto_pay,
            "tenure_months": tenure,
            "monthly_charge": monthly,
            "TotalCharges": total_charges,
            "churned": churned,
        }
    )

    up = client.post(
        "/datasets/upload",
        data={"session_id": "ml_telco_style", "study_design": "observational"},
        files={"file": ("churn_sample.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
        headers=headers,
    )
    assert up.status_code == 201, up.text
    profile = up.json()["profile"]
    # 'churned' must be prioritized ahead of feature flag 'auto_pay'
    assert profile["binary_target_candidates"][0] == "churned"

    ds_id = up.json()["id"]
    val = client.post(
        "/ml/validate",
        json={"dataset_id": ds_id, "target_column": "churned", "training_mode": "fast"},
        headers=headers,
    )
    assert val.status_code == 200, val.text
    val_body = val.json()
    assert "TotalCharges" in val_body["numeric_features"]
    assert "TotalCharges" not in val_body["categorical_features"]

    tr = client.post(
        "/ml/train",
        json={
            "session_id": "ml_telco_style",
            "dataset_id": ds_id,
            "target_column": "churned",
            "training_mode": "fast",
            "model_preference": "auto",
        },
        headers=headers,
    )
    assert tr.status_code == 202, tr.text
    job_id = tr.json()["job_id"]
    with db_session_factory() as worker_db:
        assert process_one_job(db=worker_db, worker_id="w-telco-style") is True

    job = client.get(f"/jobs/{job_id}", headers=headers).json()
    assert job["status"] == "completed", job
    res = job["result_json"]

    insights = res["business_insights"]
    assert insights["prediction_overview"]["total_records_analysed"] == res["data"]["test_rows"]
    assert insights["model_quality"]["test_accuracy"] == res["selected_model_details"]["metrics"]["accuracy"]
    assert (
        insights["model_quality"]["majority_class_baseline_accuracy"]
        == res["data"]["majority_class_baseline_accuracy"]
    )
    assert "not proven causal effects" in insights["discoveries"]["key_patterns_summary"].lower() or insights["model_quality"]["tier"] == "weak"

    models_list = client.get("/ml/models", params={"session_id": "ml_telco_style"}, headers=headers).json()
    assert len(models_list) == 1
    assert models_list[0]["dataset_name"] == "churn_sample.csv"
    assert models_list[0]["target_column"] == "churned"
    assert models_list[0]["training_mode"] == "fast"
    assert models_list[0]["is_selected_in_run"] is True

    # Prediction handles blank TotalCharges whitespace gracefully via median imputer
    pred = client.post(
        "/ml/predict",
        json={
            "model_id": models_list[0]["id"],
            "rows": [
                {
                    "auto_pay": "False",
                    "tenure_months": 2,
                    "monthly_charge": 99.0,
                    "TotalCharges": " ",
                }
            ],
        },
        headers=headers,
    )
    assert pred.status_code == 200, pred.text
    assert len(pred.json()["predictions"]) == 1


def test_find_best_f1_threshold_prevents_imbalanced_accuracy_collapse() -> None:
    """Validation threshold optimization must not drop accuracy far below majority baseline by over-flagging negatives."""
    from app.engines.ml.trainer import find_best_f1_threshold

    rng = np.random.default_rng(42)
    n = 200
    y_val = pd.Series([0] * 150 + [1] * 50)
    # Weak-to-moderate calibrated probabilities around 0.25 base rate where thr~0.18 bloats F1 via false positives
    probs = np.concatenate([
        np.clip(rng.normal(0.22, 0.08, size=150), 0.05, 0.80),
        np.clip(rng.normal(0.32, 0.12, size=50), 0.05, 0.90),
    ])
    thr, _ = find_best_f1_threshold(y_val, probs)
    acc = float(((probs >= thr).astype(int) == y_val.to_numpy()).mean())
    majority_acc = 0.75
    assert acc >= majority_acc - 0.08
    assert thr >= 0.25


def test_small_high_cardinality_dataset_and_explicit_model_preferences(
    client: TestClient, db_session_factory: sessionmaker, session_headers
) -> None:
    """Verify small dataset CV fold adaptation, high-cardinality categoricals, unseen categories, and model_preference."""
    headers = session_headers("ml_small_hc")
    rng = np.random.default_rng(77)
    n = 75
    seg_codes = [f"seg_{i % 18}" for i in range(n)]
    risk_score = np.array([1.2 if int(s.split("_")[1]) < 5 else -0.8 for s in seg_codes]) + rng.normal(0, 0.35, size=n)
    x1 = rng.normal(size=n)
    y = ((risk_score + 0.6 * x1) > 0.2).astype(int)
    df = pd.DataFrame({"x1": x1, "segment_code": seg_codes, "outcome": y})

    up = client.post(
        "/datasets/upload",
        data={"session_id": "ml_small_hc", "study_design": "observational"},
        files={"file": ("small_hc.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
        headers=headers,
    )
    assert up.status_code == 201, up.text
    ds_id = up.json()["id"]

    # Small dataset (n=75 < 250) selects RF/ET/XGB/LR cleanly via AUTO + Ensemble
    tr = client.post(
        "/ml/train",
        json={
            "session_id": "ml_small_hc",
            "dataset_id": ds_id,
            "target_column": "outcome",
            "training_mode": "fast",
            "model_preference": "hist_gradient_boosting",
        },
        headers=headers,
    )
    assert tr.status_code == 202, tr.text
    job_id = tr.json()["job_id"]
    with db_session_factory() as worker_db:
        assert process_one_job(db=worker_db, worker_id="w-small-hc") is True

    job = client.get(f"/jobs/{job_id}", headers=headers).json()
    assert job["status"] == "completed", job
    res = job["result_json"]
    assert res["model_selection"]["selected_model"] == "HistGradientBoosting"
    assert "segment_code" in res["dataset_assessment"]["high_cardinality_categoricals"]
    model_id = res["model_id"]

    # Scoring unseen high-cardinality category + missing numeric succeeds cleanly
    pred = client.post(
        "/ml/predict",
        json={
            "model_id": model_id,
            "rows": [{"x1": None, "segment_code": "brand_new_segment_999"}],
        },
        headers=headers,
    )
    assert pred.status_code == 200, pred.text
    assert 0.0 <= pred.json()["predictions"][0]["probability"] <= 1.0


def test_feature_engineer_leak_free_on_nonlinear_interaction_dataset() -> None:
    """Verify TabularFeatureEngineer fits bounds/maps strictly on train data and adds predictive signal on nonlinear data."""
    from app.engines.ml.feature_engineering import TabularFeatureEngineer

    rng = np.random.default_rng(101)
    n = 200
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    cats = rng.choice([f"cat_{i}" for i in range(6)], size=n)
    y = pd.Series(((x1 * x2) > 0).astype(int))
    X = pd.DataFrame({"x1": x1, "x2": x2, "cat": cats})

    fe = TabularFeatureEngineer(
        numeric_features=["x1", "x2"],
        categorical_features=["cat"],
        add_freq_encoding=True,
        add_interactions=True,
        max_interactions=3,
    )
    fe.fit(X.iloc[:140], y.iloc[:140])
    transformed_test = fe.transform(X.iloc[140:])
    assert "__fe_freq_cat" in transformed_test.columns
    assert any(c.startswith("__fe_mul_") for c in transformed_test.columns)
    # Frequency map must come from train rows only (no leakage of unseen test-only category)
    unseen_df = pd.DataFrame({"x1": [0.5], "x2": [0.5], "cat": ["never_seen_before"]})
    unseen_out = fe.transform(unseen_df)
    assert float(unseen_out["__fe_freq_cat"].iloc[0]) == 0.0


def test_distinct_domain_dataset_supports_lightgbm_and_catboost_without_churn_hardcoding(
    client: TestClient, db_session_factory: sessionmaker, session_headers
) -> None:
    """Verify distinct non-churn dataset (subscription upgrade) with CatBoost/LightGBM & >=90% on clean signal."""
    headers = session_headers("ml_distinct_domain")
    rng = np.random.default_rng(515)
    n = 260
    account_ids = [f"ACC-{500 + i}" for i in range(n)]
    seats = rng.integers(1, 50, size=n)
    api_calls = rng.integers(100, 10000, size=n)
    industry = rng.choice(["fintech", "retail", "healthcare", "saas"], size=n)
    is_annual = rng.choice(["yes", "no"], size=n)
    # Clean realistic upgrade boundary allowing >90% accuracy on genuine signal
    score = 0.08 * seats + 0.0004 * api_calls + np.where(is_annual == "yes", 1.2, -1.2) - 3.6
    upgraded = np.where((score + rng.normal(0, 0.35, size=n)) > 0, "upgraded", "standard")
    df = pd.DataFrame({
        "account_id": account_ids,
        "seats": seats,
        "api_calls": api_calls,
        "industry": industry,
        "annual_billing": is_annual,
        "plan_outcome": upgraded,
    })

    up = client.post(
        "/datasets/upload",
        data={"session_id": "ml_distinct_domain", "study_design": "observational"},
        files={"file": ("upgrade_propensity.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
        headers=headers,
    )
    assert up.status_code == 201, up.text
    ds_id = up.json()["id"]

    tr = client.post(
        "/ml/train",
        json={
            "session_id": "ml_distinct_domain",
            "dataset_id": ds_id,
            "target_column": "plan_outcome",
            "training_mode": "fast",
            "model_preference": "auto",
        },
        headers=headers,
    )
    assert tr.status_code == 202, tr.text
    job_id = tr.json()["job_id"]
    with db_session_factory() as worker_db:
        assert process_one_job(db=worker_db, worker_id="w-distinct") is True

    res = client.get(f"/jobs/{job_id}", headers=headers).json()["result_json"]
    model_names = {m["model"] for m in res["model_comparison"]}
    assert "LightGBM" in model_names
    assert "CatBoost" in model_names
    assert res["selected_model_details"]["metrics"]["accuracy"] >= 0.85
    assert res["selected_model_details"]["metrics"]["roc_auc"] >= 0.90
    assert res["attention_records"][0]["record_id"].startswith("ACC-")


def test_ml_prediction_missing_tokens_empty_csv_and_duplicate_headers(
    client: TestClient, session_headers, db_session_factory
) -> None:
    rng = np.random.default_rng(77)
    n = 120
    df = pd.DataFrame(
        {
            "spend": rng.normal(100, 25, size=n).round(2),
            "tier": rng.choice(["free", "pro", "enterprise"], size=n),
            "target": [1 if (i % 3 == 0) else 0 for i in range(n)],
        }
    )
    headers = session_headers("ml_pred_rel")
    up = client.post(
        "/datasets/upload",
        data={"session_id": "ml_pred_rel", "study_design": "observational"},
        files={"file": ("pred_rel.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
        headers=headers,
    )
    assert up.status_code == 201, up.text
    ds_id = up.json()["id"]

    tr = client.post(
        "/ml/train",
        json={
            "session_id": "ml_pred_rel",
            "dataset_id": ds_id,
            "target_column": "target",
            "training_mode": "fast",
            "model_preference": "logistic_regression",
            "custom_threshold": 0.42,
        },
        headers=headers,
    )
    assert tr.status_code == 202, tr.text
    job_id = tr.json()["job_id"]
    with db_session_factory() as worker_db:
        assert process_one_job(db=worker_db, worker_id="w-pred-rel") is True

    job_res = client.get(f"/jobs/{job_id}", headers=headers).json()["result_json"]
    assert abs(job_res["model_selection"]["selected_threshold"] - 0.42) < 1e-4
    model_id = job_res["model_id"]

    # Missing tokens NA, null, None, nan, and empty strings should predict cleanly
    csv_missing = b"spend,tier\nNA,pro\nnull,NA\n120.5,None\n,nan\n"
    pred_ok = client.post(
        "/ml/predict/csv",
        data={"model_id": model_id},
        files={"file": ("score.csv", csv_missing, "text/csv")},
        headers=headers,
    )
    assert pred_ok.status_code == 200, pred_ok.text
    assert pred_ok.json()["total_rows"] == 4

    # Empty CSV -> 422 EMPTY_FILE
    empty_resp = client.post(
        "/ml/predict/csv",
        data={"model_id": model_id},
        files={"file": ("empty.csv", b"", "text/csv")},
        headers=headers,
    )
    assert empty_resp.status_code == 422
    assert empty_resp.json()["error"]["code"] == "EMPTY_FILE"

    # Header-only CSV -> 422 EMPTY_PREDICTION_INPUT
    header_only = client.post(
        "/ml/predict/csv",
        data={"model_id": model_id},
        files={"file": ("hdr.csv", b"spend,tier\n", "text/csv")},
        headers=headers,
    )
    assert header_only.status_code == 422
    assert header_only.json()["error"]["code"] == "EMPTY_PREDICTION_INPUT"

    # Duplicate headers -> 422 DUPLICATE_COLUMN_HEADERS
    dup_hdr = client.post(
        "/ml/predict/csv",
        data={"model_id": model_id},
        files={"file": ("dup.csv", b"spend,spend\n10,20\n", "text/csv")},
        headers=headers,
    )
    assert dup_hdr.status_code == 422
    assert dup_hdr.json()["error"]["code"] == "DUPLICATE_COLUMN_HEADERS"

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split
from sqlalchemy.orm import sessionmaker

from app.engines.ml.leakage import audit_ml_artifact_leakage, diagnose_feature_leakage
from app.engines.ml.trainer import find_best_f1_threshold
from app.worker import process_one_job


def test_revenue_post_outcome_leakage_detected_and_blocks_silent_training(
    client: TestClient, db_session_factory: sessionmaker, session_headers
) -> None:
    """A. Post-outcome revenue (0 for non-converters, >0 for converters) is flagged critical and blocked unless excluded."""
    headers = session_headers("leak_rev")
    rng = np.random.default_rng(101)
    n = 200
    pre_eng = np.round(rng.normal(50.0, 15.0, size=n), 2)
    variant = rng.choice(["control", "treatment"], size=n)
    device = rng.choice(["desktop", "mobile", "tablet"], size=n)
    prob = 1.0 / (1.0 + np.exp(-( -2.2 + 0.025 * (pre_eng - 50.0) + 0.3 * (variant == "treatment"))))
    converted = (rng.random(n) < prob).astype(int)
    revenue = np.where(converted == 1, np.round(rng.uniform(5.0, 220.0, size=n), 2), 0.0)

    df = pd.DataFrame({
        "user_id": np.arange(100001, 100001 + n),
        "variant": variant,
        "device": device,
        "pre_experiment_engagement": pre_eng,
        "revenue": revenue,
        "converted": converted,
    })

    up = client.post(
        "/datasets/upload",
        data={"session_id": "leak_rev", "study_design": "observational"},
        files={"file": ("ab_seq_obs.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
        headers=headers,
    )
    assert up.status_code == 201, up.text
    prof = up.json()["profile"]
    rev_meta = next(c for c in prof["columns"] if c["name"] == "revenue")
    assert rev_meta["suspected_leakage"] is True
    assert rev_meta["leakage_severity"] == "critical"
    assert rev_meta["leakage_category"] == "confirmed_deterministic_proxy"

    ds_id = up.json()["id"]
    val = client.post(
        "/ml/validate",
        json={"dataset_id": ds_id, "target_column": "converted"},
        headers=headers,
    ).json()
    assert "revenue" in val["confirmed_leakage_columns"]

    # Silent training MUST be blocked when confirmed leakage column is retained
    blocked = client.post(
        "/ml/train",
        json={"session_id": "leak_rev", "dataset_id": ds_id, "target_column": "converted"},
        headers=headers,
    )
    assert blocked.status_code == 422
    assert blocked.json()["error"]["code"] == "CONFIRMED_TARGET_LEAKAGE"
    assert "revenue" in blocked.json()["error"]["details"]["confirmed_leakage_columns"]

    # Once user explicitly excludes revenue, clean training succeeds
    clean_train = client.post(
        "/ml/train",
        json={
            "session_id": "leak_rev",
            "dataset_id": ds_id,
            "target_column": "converted",
            "drop_columns": ["revenue"],
        },
        headers=headers,
    )
    assert clean_train.status_code == 202, clean_train.text
    with db_session_factory() as wdb:
        assert process_one_job(db=wdb, worker_id="leak-clean-w1") is True

    run_resp = client.get(
        f"/ml/runs/{clean_train.json()['run_id']}",
        params={"session_id": "leak_rev"},
        headers=headers,
    ).json()
    test_acc = run_resp["result_json"]["selected_model_details"]["metrics"]["accuracy"]
    assert test_acc < 0.99


def test_legitimate_strong_predictor_and_random_features_not_flagged_as_confirmed_leakage() -> None:
    """B & C. Strong pre-outcome signals (even ROC-AUC ~0.92) and random features must not be classified as leakage."""
    rng = np.random.default_rng(202)
    n = 400
    pre_usage = rng.normal(0.0, 1.0, size=n)
    noise_num = rng.normal(0.0, 1.0, size=n)
    noise_cat = rng.choice(["red", "blue", "green"], size=n)
    # High-signal pre-outcome target with natural probabilistic overlap (AUC ~ 0.92)
    probs = 1.0 / (1.0 + np.exp(-(3.2 * pre_usage)))
    y = pd.Series((rng.random(n) < probs).astype(int))

    X = pd.DataFrame({
        "pre_usage_score": pre_usage,
        "random_noise": noise_num,
        "random_color": noise_cat,
    })
    diags = diagnose_feature_leakage(
        X=X,
        y=y,
        numeric_features=["pre_usage_score", "random_noise"],
        categorical_features=["random_color"],
        study_design="observational",
        target_name="churned",
    )
    by_col = {d["column"]: d for d in diags}

    assert by_col["pre_usage_score"]["category"] == "potentially_predictive"
    assert by_col["pre_usage_score"]["suspected_leakage"] is False
    assert by_col["pre_usage_score"]["metrics"]["roc_auc"] > 0.85

    # Random features should never trigger leakage
    for rand_col in ("random_noise", "random_color"):
        if rand_col in by_col:
            assert by_col[rand_col]["suspected_leakage"] is False


def test_threshold_tie_breaking_prefers_closest_to_half_and_handles_imbalance() -> None:
    """D. Tied validation F1+accuracy must choose threshold closest to 0.50 rather than defaulting to 0.05."""
    y_val = pd.Series([0] * 160 + [1] * 40)
    # Clean separation: all negatives <= 0.02, all positives >= 0.96 -> [0.05..0.95] all tie at F1=1.0, Acc=1.0
    probs_tied = np.array([0.01] * 160 + [0.97] * 40)
    thr, _ = find_best_f1_threshold(y_val, probs_tied)
    assert thr == 0.50

    # Partial range tie [0.63..0.88] -> closest to 0.50 is 0.63
    probs_high_tie = np.array([0.62] * 160 + [0.88] * 40)
    thr_high, _ = find_best_f1_threshold(y_val, probs_high_tie)
    assert thr_high == 0.63


def test_test_split_never_influences_leakage_diagnostics_or_threshold(
    client: TestClient,
    session_headers,
) -> None:
    """E. Leakage diagnostics and threshold checks run strictly on training/validation slices, never test rows."""
    headers = session_headers("no_test_leak")
    rng = np.random.default_rng(42)
    n = 200
    pre_x = rng.normal(0.0, 1.0, size=n)
    y = pd.Series((rng.random(n) < 0.25).astype(int))
    X = pd.DataFrame({"pre_x": pre_x, "adversarial_col": rng.normal(0.0, 1.0, size=n)})

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    _, X_test, _, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

    # Inject deterministic leakage ONLY into holdout test rows; train rows remain uncorrelated noise
    df = X.copy()
    df["converted"] = y
    df.loc[X_test.index, "adversarial_col"] = np.where(y_test.to_numpy() == 1, 999.0, 0.0)

    up = client.post(
        "/datasets/upload",
        data={"session_id": "no_test_leak", "study_design": "observational"},
        files={"file": ("no_test_leak.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
        headers=headers,
    )
    val = client.post(
        "/ml/validate",
        json={"dataset_id": up.json()["id"], "target_column": "converted"},
        headers=headers,
    ).json()
    # Because test rows were never inspected by validate_and_prepare_ml_data, adversarial_col is NOT flagged
    assert "adversarial_col" not in val["confirmed_leakage_columns"]


def test_historical_leaked_model_audit_annotation_non_destructive() -> None:
    """Historical leaked artifacts retain original numbers while receiving affected_by_leakage audit flag."""
    affected, note, flagged = audit_ml_artifact_leakage(
        feature_columns=["variant", "pre_experiment_engagement", "revenue", "device"],
        test_metrics={"accuracy": 1.0, "roc_auc": 1.0, "pr_auc": 1.0},
    )
    assert affected is True
    assert "revenue" in flagged
    assert "Not" in note or "not" in note

    clean_affected, _, _ = audit_ml_artifact_leakage(
        feature_columns=["variant", "pre_experiment_engagement", "device"],
        test_metrics={"accuracy": 0.85, "roc_auc": 0.60, "pr_auc": 0.16},
    )
    assert clean_affected is False

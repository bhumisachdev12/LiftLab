from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from app.core.errors import ValidationError
from app.engines.ab_testing.validator import validate_ab_dataframe
from app.services.ab_cleaning import (
    assess_randomized_experiment_quality,
    clean_ab_data_reference,
)


def test_classification_never_silently_upgrades_observational_to_randomized(
    client: TestClient,
    session_headers,
) -> None:
    # Even when a CSV contains group/control/treatment/converted columns,
    # uploading as observational MUST keep study_design='observational'.
    rows = ["user_id,group,landing_page,converted"]
    for i in range(40):
        grp = "control" if i % 2 == 0 else "treatment"
        page = "old_page" if grp == "control" else "new_page"
        rows.append(f"{1000 + i},{grp},{page},{i % 2}")
    raw_csv = "\n".join(rows).encode("utf-8")

    headers = session_headers("sess_cls")
    obs_resp = client.post(
        "/datasets/upload",
        data={
            "session_id": "sess_cls",
            "study_design": "observational",
            "dataset_classification": "observational",
        },
        files={"file": ("looks_like_ab.csv", raw_csv, "text/csv")},
        headers=headers,
    )
    assert obs_resp.status_code == 201, obs_resp.text
    obs_body = obs_resp.json()
    assert obs_body["study_design"] == "observational"
    assert obs_body["profile"]["allowed_engines"] == ["ml"]
    assert obs_body["profile"]["dataset_classification"] == "observational"
    assert obs_body["profile"]["experiment_quality"] is None

    # Uploading the exact same file explicitly declared as simulated experiment data
    # preserves backend compatibility while recording classification metadata.
    sim_resp = client.post(
        "/datasets/upload",
        data={
            "session_id": "sess_cls",
            "study_design": "randomized",
            "dataset_classification": "simulated",
        },
        files={"file": ("sim_ab.csv", raw_csv, "text/csv")},
        headers=headers,
    )
    assert sim_resp.status_code == 201, sim_resp.text
    sim_body = sim_resp.json()
    assert sim_body["study_design"] == "randomized"
    assert sim_body["profile"]["dataset_classification"] == "simulated"
    assert sim_body["profile"]["experiment_quality"]["evaluated"] is True
    assert sim_body["profile"]["experiment_quality"]["has_blocking_errors"] is False


def test_randomized_quality_validation_distinguishes_blocking_errors_and_warnings(
    client: TestClient,
    session_headers,
) -> None:
    # Construct a messy randomized CSV with:
    # - duplicate user_id (u_dup appears twice -> blocking error)
    # - missing group assignment (1 row -> blocking error)
    # - missing conversion outcome (1 row -> blocking error)
    # - assignment/exposure mismatch (2 rows control+new_page, 1 row treatment+old_page -> warning)
    # - heavy SRM skew (control dominates -> warning)
    rows = [
        "user_id,group,landing_page,converted",
        "101,control,old_page,0",
        "101,control,new_page,1",  # duplicate user + mismatch
        "102,control,new_page,0",  # mismatch
        "103,,old_page,0",  # missing group
        "104,treatment,new_page,",  # missing conversion
        "105,treatment,old_page,1",  # mismatch
    ]
    for uid in range(200, 260):
        rows.append(f"{uid},control,old_page,0")
    for uid in range(300, 315):
        rows.append(f"{uid},treatment,new_page,1")

    raw_csv = "\n".join(rows).encode("utf-8")
    resp = client.post(
        "/datasets/upload",
        data={
            "session_id": "sess_qual",
            "study_design": "randomized",
            "dataset_classification": "randomized",
        },
        files={"file": ("messy_ab.csv", raw_csv, "text/csv")},
        headers=session_headers("sess_qual"),
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    # Records are NEVER silently dropped
    assert body["row_count"] == len(rows) - 1

    eq = body["profile"]["experiment_quality"]
    assert eq["evaluated"] is True
    assert eq["has_blocking_errors"] is True
    assert eq["has_warnings"] is True

    err_codes = {e["code"] for e in eq["blocking_errors"]}
    warn_codes = {w["code"] for w in eq["warnings"]}
    assert "DUPLICATE_USER_IDS" in err_codes
    assert "MISSING_ASSIGNMENT_VALUES" in err_codes
    assert "MISSING_CONVERSION_VALUES" in err_codes
    assert "ASSIGNMENT_EXPOSURE_MISMATCH" in warn_codes
    assert "SAMPLE_RATIO_MISMATCH" in warn_codes
    assert eq["srm"]["srm_detected"] is True
    assert eq["exposure_consistency"]["mismatch_count"] == 3


def test_randomized_quality_flags_invalid_group_labels_and_ab_validator_preserves_rows() -> None:
    # 1-arm dataset (< 2 groups) must still emit blocking INVALID_GROUP_LABELS
    df_single_arm = pd.DataFrame({
        "user_id": [1, 2, 3, 4],
        "group": ["control", "control", "control", "control"],
        "converted": [0, 1, 0, 1],
    })
    eq_single = assess_randomized_experiment_quality(df_single_arm)
    assert eq_single["has_blocking_errors"] is True
    assert "INVALID_GROUP_LABELS" in {e["code"] for e in eq_single["blocking_errors"]}

    # 3-arm dataset (> 2 groups) emits non-blocking MULTI_ARM_GROUP_LABELS warning
    df_multi_labels = pd.DataFrame({
        "user_id": [1, 2, 3, 4, 5, 6],
        "group": ["control", "treatment", "holdout_extra", "control", "treatment", "control"],
        "converted": [0, 1, 0, 1, 0, 1],
    })
    eq = assess_randomized_experiment_quality(df_multi_labels)
    assert eq["has_blocking_errors"] is False
    warn_codes = {w["code"] for w in eq["warnings"]}
    assert "MULTI_ARM_GROUP_LABELS" in warn_codes

    # A/B validator must detect companion assignment/exposure inconsistency as a non-destructive warning
    rows = []
    for i in range(50):
        rows.append({"user_id": i, "group": "control", "landing_page": "old_page", "converted": int(i % 5 == 0)})
    for i in range(50, 95):
        rows.append({"user_id": i, "group": "treatment", "landing_page": "new_page", "converted": int(i % 4 == 0)})
    for i in range(95, 100):
        rows.append({"user_id": i, "group": "treatment", "landing_page": "old_page", "converted": 0})
    df_mismatch = pd.DataFrame(rows)

    validated = validate_ab_dataframe(
        df=df_mismatch,
        group_column="group",
        control_label="control",
        treatment_label="treatment",
        conversion_column="converted",
        user_id_column="user_id",
    )
    # Zero rows deleted
    assert len(validated.df) == 100
    assert any("assignment/exposure inconsistency" in w.lower() for w in validated.warnings)
    exp_check = next(c for c in validated.validation_checks if c["component"] == "Assignment vs exposure consistency")
    assert exp_check["status"] == "WARNING"

    # Missing values still block in A/B validator
    with pytest.raises(ValidationError) as exc_missing:
        validate_ab_dataframe(
            df=pd.DataFrame({"group": ["control", None], "converted": [0, 1]}),
            group_column="group",
            control_label="control",
            treatment_label="treatment",
            conversion_column="converted",
        )
    assert exc_missing.value.code == "MISSING_VALUES"


def test_reproducible_ab_cleaning_utility_preserves_original_and_passes_checks(
    tmp_path: Path,
) -> None:
    raw_df = pd.DataFrame([
        {"user_id": 1, "timestamp": "2017-01-01", "group": "control", "landing_page": "old_page", "converted": 0},
        {"user_id": 2, "timestamp": "2017-01-01", "group": "control", "landing_page": "new_page", "converted": 1},  # mismatch
        {"user_id": 2, "timestamp": "2017-01-02", "group": "treatment", "landing_page": "new_page", "converted": 0},
        {"user_id": 3, "timestamp": "2017-01-01", "group": "treatment", "landing_page": "old_page", "converted": 1},  # mismatch
        {"user_id": 3, "timestamp": "2017-01-02", "group": "control", "landing_page": "old_page", "converted": 1},
        {"user_id": 4, "timestamp": "2017-01-01", "group": "treatment", "landing_page": "new_page", "converted": 1},
        {"user_id": 4, "timestamp": "2017-01-03", "group": "treatment", "landing_page": "new_page", "converted": 0},  # dup after alignment
        {"user_id": 5, "timestamp": "2017-01-01", "group": "control", "landing_page": "old_page", "converted": 0},
        {"user_id": 6, "timestamp": "2017-01-01", "group": "treatment", "landing_page": "new_page", "converted": 0},
    ])
    src_csv = tmp_path / "ab_data.csv"
    dst_csv = tmp_path / "ab_data_cleaned.csv"
    report_path = tmp_path / "report.json"
    raw_df.to_csv(src_csv, index=False)
    original_bytes = src_csv.read_bytes()

    # Refuses to overwrite original CSV
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        clean_ab_data_reference(src_csv, src_csv)

    report = clean_ab_data_reference(src_csv, dst_csv, report_path)

    # Original file is completely untouched
    assert src_csv.read_bytes() == original_bytes
    assert dst_csv.exists()
    assert report_path.exists()

    assert report["input_summary"]["total_rows"] == 9
    assert report["removed_records"]["mismatched_exposure_rows"] == 2
    assert report["removed_records"]["control_with_wrong_page"] == 1
    assert report["removed_records"]["treatment_with_wrong_page"] == 1
    assert report["removed_records"]["duplicate_user_rows_after_alignment"] == 1
    assert report["removed_records"]["deduplicated_user_ids_after_alignment"] == [4]
    assert report["removed_records"]["total_rows_removed"] == 3

    cleaned_summary = report["cleaned_summary"]
    assert cleaned_summary["final_rows"] == 6
    assert cleaned_summary["unique_user_ids_verified"] is True
    assert cleaned_summary["group_counts_verified"] is True
    assert cleaned_summary["group_counts"] == {"control": 3, "treatment": 3}
    assert cleaned_summary["srm_50_50"]["srm_detected"] is False
    assert cleaned_summary["srm_50_50"]["p_value"] == pytest.approx(1.0, abs=1e-6)

    # Cleaned CSV passes A/B dataframe validation with zero warnings and zero errors
    cleaned_df = pd.read_csv(dst_csv)
    validated = validate_ab_dataframe(
        cleaned_df,
        group_column="group",
        control_label="control",
        treatment_label="treatment",
        conversion_column="converted",
        user_id_column="user_id",
    )
    assert len(validated.df) == 6
    assert validated.srm_result["passed"] is True
    eq_clean = assess_randomized_experiment_quality(cleaned_df)
    assert eq_clean["has_blocking_errors"] is False
    assert eq_clean["has_warnings"] is False


def test_multi_arm_ab_cleaning_non_blocking_and_pairwise_run() -> None:
    from app.engines.ab_testing.runner import run_classical_ab_analysis

    rows = []
    for arm, rate in [("control", 0.10), ("variant_a", 0.25), ("variant_b", 0.15)]:
        n = 60
        conv_n = int(n * rate)
        for i in range(n):
            rows.append(
                {
                    "user_id": f"{arm}_{i}",
                    "group": arm,
                    "converted": 1 if i < conv_n else 0,
                }
            )
    df = pd.DataFrame(rows)
    eq = assess_randomized_experiment_quality(df)
    assert eq["has_blocking_errors"] is False
    assert any(w["code"] == "MULTI_ARM_GROUP_LABELS" and not w["blocking"] for w in eq["warnings"])

    res = run_classical_ab_analysis(
        df=df,
        dataset_name="multi_arm.csv",
        study_design="randomized",
        group_column="group",
        control_label="control",
        treatment_label="variant_a",
        conversion_column="converted",
        user_id_column="user_id",
        allow_multi_arm_subset=True,
        n_bootstraps=500,
    )
    assert res["validation"]["excluded_groups"] == {"variant_b": 60}
    assert any("variant_b" in w for w in res["validation"]["warnings"])
    assert res["primary_metrics"]["lift"]["absolute_lift_pp"] == pytest.approx(15.0, abs=0.1)

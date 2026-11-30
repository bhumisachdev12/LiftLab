from fastapi.testclient import TestClient


def test_upload_and_profile_csv_detects_types_flags_and_candidates(
    client: TestClient,
    session_headers,
) -> None:
    rows = ["user_id,age,segment,constant_col,duration,converted"]
    for i in range(1, 26):
        seg = "mobile" if i % 2 == 0 else "desktop"
        conv = 1 if i % 5 == 0 else 0
        age = "" if i % 4 == 0 else str(20 + i)
        rows.append(f"usr_{i:04d},{age},{seg},only_one,{100 + i},{conv}")
    csv_content = "\n".join(rows).encode("utf-8")

    resp = client.post(
        "/datasets/upload",
        data={"session_id": "sess_prof", "study_design": "observational"},
        files={"file": ("marketing_obs.csv", csv_content, "text/csv")},
        headers=session_headers("sess_prof"),
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["row_count"] == 25
    assert body["column_count"] == 6
    assert body["study_design"] == "observational"

    profile = body["profile"]
    assert "converted" in profile["binary_target_candidates"]
    assert "segment" in profile["binary_target_candidates"]
    assert "constant_col" in profile["constant_columns"]
    assert "user_id" in profile["identifier_columns"]
    assert len(profile["leakage_warnings"]) >= 1
    assert profile["allowed_engines"] == ["ml"]

    cols_by_name = {c["name"]: c for c in profile["columns"]}
    assert cols_by_name["age"]["inferred_type"] == "numeric"
    assert cols_by_name["age"]["missing_count"] == 6
    assert cols_by_name["user_id"]["is_potential_identifier"] is True
    assert cols_by_name["constant_col"]["is_constant"] is True
    assert cols_by_name["duration"]["suspected_leakage"] is True


def test_upload_rejects_invalid_files(client: TestClient, session_headers) -> None:
    headers = session_headers("sess_bad")
    # Non-CSV extension
    resp = client.post(
        "/datasets/upload",
        data={"session_id": "sess_bad", "study_design": "observational"},
        files={"file": ("data.txt", b"a,b\n1,2\n", "text/plain")},
        headers=headers,
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "INVALID_FILE_TYPE"

    # Empty CSV
    resp = client.post(
        "/datasets/upload",
        data={"session_id": "sess_bad", "study_design": "observational"},
        files={"file": ("empty.csv", b"", "text/csv")},
        headers=headers,
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "EMPTY_FILE"

    # Duplicate columns
    resp = client.post(
        "/datasets/upload",
        data={"session_id": "sess_bad", "study_design": "observational"},
        files={"file": ("dup.csv", b"a,a\n1,2\n3,4\n", "text/csv")},
        headers=headers,
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "DUPLICATE_COLUMN_NAMES"

    # Insufficient rows (< 2)
    resp = client.post(
        "/datasets/upload",
        data={"session_id": "sess_bad", "study_design": "observational"},
        files={"file": ("one_row.csv", b"a,b\n1,2\n", "text/csv")},
        headers=headers,
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "INSUFFICIENT_ROWS"


def test_list_and_load_synthetic_samples(client: TestClient, session_headers) -> None:
    list_resp = client.get("/datasets/samples")
    assert list_resp.status_code == 200
    keys = {item["key"]: item for item in list_resp.json()}
    assert keys["uci_bank_marketing"]["study_design"] == "observational"
    assert keys["synthetic_ab_marketing"]["study_design"] == "randomized"
    assert keys["synthetic_sequential_ab"]["study_design"] == "sequential"
    assert keys["synthetic_bandit_arms"]["study_design"] == "bandit"

    headers = session_headers("sess_samples")
    for key in (
        "synthetic_ab_marketing",
        "synthetic_sequential_ab",
        "synthetic_bandit_arms",
    ):
        load_resp = client.post(
            f"/datasets/samples/{key}/load",
            params={"session_id": "sess_samples"},
            headers=headers,
        )
        assert load_resp.status_code == 201, load_resp.text
        ds = load_resp.json()
        assert ds["source_type"] == "synthetic_demo"
        assert ds["row_count"] > 100


def test_independent_dataset_origin_and_experiment_design_matrix(
    client: TestClient,
    session_headers,
) -> None:
    headers = session_headers("sess_origin_design")
    csv_bytes = b"user_id,group,converted,feature_x\n1,control,0,10\n2,treatment,1,20\n3,control,0,15\n4,treatment,1,25\n"

    # Simulated without explicit experiment_design or study_design must NOT silently become randomized
    missing_design = client.post(
        "/datasets/upload",
        data={"dataset_origin": "simulated"},
        files={"file": ("sim_no_design.csv", csv_bytes, "text/csv")},
        headers=headers,
    )
    assert missing_design.status_code == 422
    assert missing_design.json()["error"]["code"] == "EXPERIMENT_DESIGN_REQUIRED"

    cases = [
        ("simulated", "randomized", "randomized", 202),
        ("simulated", "observational", "observational", 422),
        ("real", "randomized", "randomized", 202),
        ("real", "observational", "observational", 422),
        ("synthetic", "not_applicable", "observational", 422),
    ]
    for origin, exp_design, study_design, expected_ab_status in cases:
        up = client.post(
            "/datasets/upload",
            data={
                "dataset_origin": origin,
                "experiment_design": exp_design,
                "study_design": study_design,
            },
            files={"file": (f"{origin}_{exp_design}.csv", csv_bytes, "text/csv")},
            headers=headers,
        )
        assert up.status_code == 201, up.text
        ds = up.json()
        assert ds["dataset_origin"] == origin
        assert ds["experiment_design"] == exp_design

        ab_resp = client.post(
            "/experiments/ab-test",
            json={
                "dataset_id": ds["id"],
                "group_column": "group",
                "control_label": "control",
                "treatment_label": "treatment",
                "conversion_column": "converted",
            },
            headers=headers,
        )
        assert ab_resp.status_code == expected_ab_status, ab_resp.text

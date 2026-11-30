import json
from typing import Any
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.analyst.groundedness import validate_response_grounding
from app.analyst.providers import GroqProvider, LLMProvider, get_llm_provider
from app.analyst.rate_limiter import SlidingWindowRateLimiter
from app.analyst.service import execute_analyst_query
from app.config import Settings
from app.core.errors import LLMProviderError
from app.db.models import AnalystMessage, ExperimentRun
from app.schemas.analyst import AnalystMode
from app.worker import process_one_job


class _HallucinatingMockProvider(LLMProvider):
    provider_name = "mock_hallucinator"

    def generate(self, messages, context, mode, user_query) -> str:
        return (
            "The experiment achieved a p-value of 0.00012 and a massive lift of 48.75% "
            "across 99999 users."
        )

    def stream_generate(self, messages, context, mode, user_query):
        yield self.generate(messages, context, mode, user_query)


class _PolicyViolatingMockProvider(LLMProvider):
    provider_name = "mock_policy_violator"

    def generate(self, messages, context, mode, user_query) -> str:
        return "The randomized treatment caused a statistically significant lift in term deposits."

    def stream_generate(self, messages, context, mode, user_query):
        yield self.generate(messages, context, mode, user_query)


def _create_completed_run(
    db: Session,
    session_id: str,
    engine_type: str,
    result_json: dict[str, Any],
    config_json: dict[str, Any] | None = None,
) -> ExperimentRun:
    run = ExperimentRun(
        session_id=session_id,
        engine_type=engine_type,
        status="completed",
        config_json=config_json or {"alpha": 0.05},
        result_json=result_json,
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def test_analyst_rejects_missing_result_context_and_invalid_run_id(
    client: TestClient, db_session_factory: sessionmaker, session_headers
) -> None:
    headers = session_headers("an_err")
    # 1. Invalid experiment ID -> 404
    missing_resp = client.post(
        "/analyst/query",
        json={"run_id": str(uuid4()), "session_id": "an_err", "mode": "plain"},
        headers=headers,
    )
    assert missing_resp.status_code == 404
    assert missing_resp.json()["error"]["code"] == "EXPERIMENT_RUN_NOT_FOUND"

    # 2. Queued run without result_json -> 422 MISSING_RESULT_CONTEXT
    with db_session_factory() as db:
        queued_run = ExperimentRun(
            session_id="an_err",
            engine_type="ab_test",
            status="queued",
            config_json={"alpha": 0.05},
            result_json=None,
        )
        db.add(queued_run)
        db.commit()
        db.refresh(queued_run)
        queued_id = queued_run.id

    ctx_resp = client.post(
        "/analyst/query",
        json={"run_id": str(queued_id), "session_id": "an_err", "mode": "plain"},
        headers=headers,
    )
    assert ctx_resp.status_code == 422
    assert ctx_resp.json()["error"]["code"] == "MISSING_RESULT_CONTEXT"


def test_grounding_catches_unsupported_numbers_and_methodology_violations(
    db_session: Session, test_settings: Settings
) -> None:
    ab_run = _create_completed_run(
        db_session,
        session_id="an_ground",
        engine_type="ab_test",
        result_json={
            "dataset": "demo",
            "study_design": "randomized",
            "primary_metrics": {
                "groups": {
                    "control": {"users": 500, "conversion_rate": 0.10},
                    "treatment": {"users": 500, "conversion_rate": 0.15},
                },
                "lift": {"absolute_lift_pp": 5.0, "relative_lift_pct": 50.0},
                "hypothesis_test": {
                    "z_statistic": -2.4,
                    "p_value": 0.0164,
                    "confidence_interval": [0.009, 0.091],
                },
            },
            "decision": {"verdict": "POSITIVE TREATMENT EFFECT"},
        },
    )

    # 1. Hallucinated numbers flagged and persisted
    res = execute_analyst_query(
        db=db_session,
        settings=test_settings,
        run_id=ab_run.id,
        mode=AnalystMode.QA,
        question="What happened?",
        provider_override=_HallucinatingMockProvider(),
    )
    assert res.is_grounded is False
    assert "0.00012" in res.ungrounded_values or "48.75%" in res.ungrounded_values
    assert "99999" in res.ungrounded_values

    # 2. Observational ML claiming causal lift -> policy violation
    ml_run = _create_completed_run(
        db_session,
        session_id="an_ground",
        engine_type="ml",
        result_json={
            "dataset": "uci_bank",
            "study_design": "observational",
            "model_selection": {"selected_model": "Tuned XGBoost", "selected_threshold": 0.71},
            "selected_model_details": {"metrics": {"roc_auc": 0.92, "pr_auc": 0.61}},
            "guardrails": {"dataset_is_observational": True},
        },
    )
    ml_res = execute_analyst_query(
        db=db_session,
        settings=test_settings,
        run_id=ml_run.id,
        mode=AnalystMode.PLAIN,
        provider_override=_PolicyViolatingMockProvider(),
    )
    assert ml_res.is_grounded is False
    assert len(ml_res.policy_violations) >= 1

    # 3. Bandit output claiming hypothesis-testing p-value -> policy violation
    bandit_report = validate_response_grounding(
        response_text="The p-value shows null hypothesis rejection.",
        result_json={"framing": "traffic_optimization", "algorithms": {}},
        config_json={},
        engine_type="bandit",
    )
    assert bandit_report.is_grounded is False
    assert len(bandit_report.policy_violations) == 1


def test_deterministic_fallback_grounded_across_all_four_engines_and_missing_regret(
    client: TestClient,
    db_session_factory: sessionmaker,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    session_headers,
) -> None:
    headers = session_headers("an_all")
    wrong_headers = session_headers("wrong_sess")
    monkeypatch.setattr(test_settings, "llm_provider", "deterministic_fallback")
    # Run real Bandit observed-replay (regret_available=False) and ML/AB/Seq fallback
    with db_session_factory() as db:
        runs = [
            _create_completed_run(
                db,
                "an_all",
                "ml",
                {
                    "dataset": "churn.csv",
                    "study_design": "observational",
                    "data": {"test_rows": 40, "positive_class_percentage": 15.0},
                    "model_selection": {
                        "selected_model": "Tuned XGBoost",
                        "selected_threshold": 0.62,
                        "selection_criterion": "Validation PR-AUC",
                    },
                    "selected_model_details": {
                        "metrics": {"accuracy": 0.85, "precision": 0.7, "recall": 0.6, "f1": 0.65, "roc_auc": 0.88, "pr_auc": 0.72},
                        "confusion_matrix": {"tn": 30, "fp": 4, "fn": 2, "tp": 4},
                        "feature_importances": [{"feature": "tenure"}],
                    },
                    "guardrails": {"dataset_is_observational": True, "test_set_used_for_threshold_tuning": False},
                },
            ),
            _create_completed_run(
                db,
                "an_all",
                "ab_test",
                {
                    "dataset": "ab.csv",
                    "study_design": "randomized",
                    "validation": {"srm": {"chi_square": 0.05, "p_value": 0.82, "passed": True}},
                    "primary_metrics": {
                        "groups": {
                            "control": {"users": 500, "conversion_rate": 0.10},
                            "treatment": {"users": 500, "conversion_rate": 0.14},
                        },
                        "lift": {"absolute_lift_pp": 4.0, "relative_lift_pct": 40.0},
                        "hypothesis_test": {"z_statistic": -1.96, "p_value": 0.05, "confidence_interval": [0.0, 0.08]},
                        "effect_size": {"cohens_h": 0.123, "interpretation": "Small effect"},
                        "power": {"observed_power": 0.50},
                    },
                    "cuped": {
                        "covariate_column": "pre_score",
                        "covariate_outcome_correlation": 0.45,
                        "theta": 0.12,
                        "original_se": 0.02,
                        "adjusted_se": 0.017,
                        "variance_reduction_pct": 20.25,
                    },
                    "decision": {"verdict": "POSITIVE TREATMENT EFFECT", "explanation": "Significant lift."},
                },
            ),
            _create_completed_run(
                db,
                "an_all",
                "sequential",
                {
                    "dataset": "seq.csv",
                    "study_design": "sequential",
                    "method_label": "mSPRT",
                    "total_checkpoints": 4,
                    "current_decision": "CONTINUE",
                    "decision_explanation": "Likelihood ratio below boundary.",
                    "current_summary": {
                        "control_n": 400,
                        "control_rate": 0.10,
                        "treatment_n": 400,
                        "treatment_rate": 0.12,
                        "absolute_lift_pp": 2.0,
                        "evidence_metric": "likelihood_ratio",
                        "evidence_value": 3.5,
                        "boundary_value": 20.0,
                    },
                    "methodology_guardrails": {"repeated_fixed_alpha_tests_used": False},
                },
            ),
            _create_completed_run(
                db,
                "an_all",
                "bandit",
                {
                    "dataset": "observed_bandit.csv",
                    "study_design": "bandit",
                    "framing": "traffic_optimization",
                    "primary_algorithm": "thompson_sampling",
                    "algorithms": {
                        "thompson_sampling": {
                            "total_reward": 45,
                            "total_pulls": 300,
                            "overall_reward_rate": 0.15,
                            "best_performing_arm_empirical": "arm_b",
                            "best_arm_allocation_pct": 68.0,
                            "regret_available": False,
                            "cumulative_regret": None,
                        }
                    },
                },
            ),
        ]
        run_ids = [(r.engine_type, str(r.id)) for r in runs]

    # Clear key so factory uses deterministic fallback
    runs_list = client.get("/analyst/runs", params={"session_id": "an_all"}, headers=headers)
    assert runs_list.status_code == 200
    assert len(runs_list.json()) == 4

    for engine, rid in run_ids:
        q_resp = client.post(
            "/analyst/query",
            json={"run_id": rid, "session_id": "an_all", "mode": "technical"},
            headers=headers,
        )
        assert q_resp.status_code == 200, q_resp.text
        body = q_resp.json()
        assert body["is_grounded"] is True, f"{engine} ungrounded: {body}"
        if engine == "bandit":
            assert "unknown" in body["response_text"].lower()

    # Verify streaming SSE endpoint & conversation history persistence
    ab_rid = run_ids[1][1]
    with client.stream(
        "POST",
        "/analyst/stream",
        json={"run_id": ab_rid, "session_id": "an_all", "mode": "business"},
        headers=headers,
    ) as stream_resp:
        assert stream_resp.status_code == 200
        raw_sse = "".join(stream_resp.iter_text())
    assert "event: chunk" in raw_sse
    assert "event: done" in raw_sse

    hist = client.get(f"/analyst/history/{ab_rid}", params={"session_id": "an_all"}, headers=headers)
    assert hist.status_code == 200
    assert len(hist.json()) == 2

    # Authorized suggestions succeeds; unauthorized session denied on history and suggestions
    sug_ok = client.get(f"/analyst/suggestions/{ab_rid}", params={"session_id": "an_all"}, headers=headers)
    assert sug_ok.status_code == 200
    assert len(sug_ok.json()["suggested_questions"]) >= 1

    hist_denied = client.get(
        f"/analyst/history/{ab_rid}",
        params={"session_id": "wrong_sess"},
        headers=wrong_headers,
    )
    assert hist_denied.status_code == 403
    assert hist_denied.json()["error"]["code"] == "SESSION_ACCESS_DENIED"

    sug_denied = client.get(
        f"/analyst/suggestions/{ab_rid}",
        params={"session_id": "wrong_sess"},
        headers=wrong_headers,
    )
    assert sug_denied.status_code == 403
    assert sug_denied.json()["error"]["code"] == "SESSION_ACCESS_DENIED"


def test_groq_provider_timeouts_rate_limits_errors_and_secret_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = GroqProvider(
        api_key="gsk_top_secret_never_leak",
        model="llama-3.3-70b-versatile",
        timeout_seconds=1.0,
    )

    # 1. Timeout handling
    def mock_timeout(*args, **kwargs):
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(httpx.Client, "post", mock_timeout)
    with pytest.raises(LLMProviderError) as exc_to:
        provider.generate([{"role": "user", "content": "hi"}], {}, AnalystMode.PLAIN, "hi")
    assert exc_to.value.code == "LLM_TIMEOUT"
    assert exc_to.value.status_code == 504
    assert "gsk_top_secret" not in exc_to.value.message

    # 2. Upstream 429 rate-limit handling
    def mock_429(*args, **kwargs):
        return httpx.Response(status_code=429, json={"error": {"message": "rate limit"}})

    monkeypatch.setattr(httpx.Client, "post", mock_429)
    with pytest.raises(LLMProviderError) as exc_429:
        provider.generate([{"role": "user", "content": "hi"}], {}, AnalystMode.PLAIN, "hi")
    assert exc_429.value.code == "LLM_UPSTREAM_RATE_LIMIT"
    assert exc_429.value.status_code == 429

    # 3. Upstream 500 error handling
    def mock_500(*args, **kwargs):
        return httpx.Response(status_code=500, text="server error")

    monkeypatch.setattr(httpx.Client, "post", mock_500)
    with pytest.raises(LLMProviderError) as exc_500:
        provider.generate([{"role": "user", "content": "hi"}], {}, AnalystMode.PLAIN, "hi")
    assert exc_500.value.code == "LLM_PROVIDER_HTTP_ERROR"
    assert exc_500.value.status_code == 502

    # 4. Successful mocked Groq call
    def mock_ok(*args, **kwargs):
        return httpx.Response(
            status_code=200,
            json={"choices": [{"message": {"content": "Mocked Groq answer."}}]},
        )

    monkeypatch.setattr(httpx.Client, "post", mock_ok)
    assert provider.generate([{"role": "user", "content": "hi"}], {}, AnalystMode.PLAIN, "hi") == "Mocked Groq answer."

    # 5. Local sliding window rate limiter
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
    limiter.check_and_consume("sess_1")
    limiter.check_and_consume("sess_1")
    with pytest.raises(Exception) as exc_rl:
        limiter.check_and_consume("sess_1")
    assert getattr(exc_rl.value, "code", "") == "LLM_RATE_LIMITED"

    # 6. Provider selection: falls back cleanly when API key is blank
    s_no_key = Settings(groq_api_key="", llm_provider="groq")
    assert get_llm_provider(s_no_key).provider_name == "deterministic_fallback"
    s_with_key = Settings(groq_api_key="gsk_123", llm_provider="groq")
    assert get_llm_provider(s_with_key).provider_name == "groq"


def test_ml_analyst_strips_customer_pii_records_and_translates_business_insights(
    db_session: Session,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify attention_records/customer IDs never reach the LLM context and fallback narrates business insights."""
    from app.analyst.context import build_analyst_context

    monkeypatch.setattr(test_settings, "llm_provider", "deterministic_fallback")

    ml_run = _create_completed_run(
        db_session,
        session_id="an_ml_priv",
        engine_type="ml",
        result_json={
            "dataset": "saas_churn.csv",
            "study_design": "observational",
            "data": {"test_rows": 180, "positive_class_percentage": 24.8},
            "model_selection": {"selected_model": "Logistic Regression", "selected_threshold": 0.32},
            "selected_model_details": {
                "metrics": {"accuracy": 0.7722, "precision": 0.5333, "recall": 0.5455, "f1": 0.5393, "roc_auc": 0.8015, "pr_auc": 0.6771},
                "confusion_matrix": {"tn": 115, "fp": 21, "fn": 20, "tp": 24},
            },
            "risk_tier_counts": {"High": 25, "Medium": 35, "Low": 120},
            "attention_records": [
                {"record_id": "CUST_PII_SECRET_999", "risk_level": "High", "attributes": {"email": "secret@example.com"}}
            ],
            "business_insights": {
                "prediction_overview": {
                    "total_records_analysed": 180,
                    "predicted_positive_count": 45,
                    "summary_text": "Out of 180 unseen records, 45 were flagged at risk.",
                },
                "discoveries": {"key_patterns_summary": "LiftLab identified 45 records that may be at risk."},
                "recommended_actions": ["Contact High Risk accounts first."],
                "model_quality": {"quality_label": "Performing well", "approx_correct_per_100": 77, "summary": "LiftLab classified 77 out of 100 accurately."},
            },
            "guardrails": {"dataset_is_observational": True},
        },
    )

    ctx = build_analyst_context(ml_run)
    ctx_serialized = json.dumps(ctx)
    assert "attention_records" not in ctx["structured_results"]
    assert "CUST_PII_SECRET_999" not in ctx_serialized
    assert "secret@example.com" not in ctx_serialized

    resp = execute_analyst_query(
        db=db_session,
        settings=test_settings,
        run_id=ml_run.id,
        mode=AnalystMode.BUSINESS,
        question="What did LiftLab discover and what should we do next?",
    )
    assert resp.is_grounded is True
    assert "Performing well" in resp.response_text
    assert "25 High Risk" in resp.response_text


def test_ml_summary_counts_grounded_invented_rejected_and_insights_numeric_fields(
    db_session: Session,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legitimate '<correct> of <total>' counts pass grounding; invented counts still fail."""
    import numpy as np
    import pandas as pd
    from app.engines.ml.insights import build_business_insights

    monkeypatch.setattr(test_settings, "llm_provider", "deterministic_fallback")

    X_tr = pd.DataFrame({"monthly_charge": [50.0, 90.0, 40.0, 100.0] * 10})
    y_tr = pd.Series([0, 1, 0, 1] * 10)
    insights = build_business_insights(
        X_train=X_tr,
        y_train=y_tr,
        numeric_features=["monthly_charge"],
        categorical_features=[],
        feature_importances=[{"feature": "numeric__monthly_charge", "importance": 0.9}],
        test_eval={
            "metrics": {
                "accuracy": 0.7722,
                "roc_auc": 0.8015,
                "pr_auc": 0.6771,
                "precision": 0.5333,
                "recall": 0.5455,
            },
            "confusion_matrix": {"tn": 115, "fp": 21, "fn": 20, "tp": 24},
        },
        majority_baseline_test=0.7556,
        target_column="churned",
        target_mapping={"0": "no", "1": "yes"},
        dataset_name="saas_churn.csv",
    )
    assert insights["model_quality"]["correct_predictions"] == 139
    assert insights["model_quality"]["total_evaluated"] == 180
    assert "139 of 180" in insights["model_quality"]["summary"]

    result_json = {
        "dataset": "saas_churn.csv",
        "study_design": "observational",
        "data": {"test_rows": 180, "positive_class_percentage": 24.83},
        "model_selection": {"selected_model": "Logistic Regression", "selected_threshold": 0.32},
        "selected_model_details": {
            "metrics": {"accuracy": 0.7722, "roc_auc": 0.8015, "pr_auc": 0.6771, "f1": 0.5393, "precision": 0.5333, "recall": 0.5455},
            "confusion_matrix": {"tn": 115, "fp": 21, "fn": 20, "tp": 24},
        },
        "risk_tier_counts": {"High": 25, "Medium": 35, "Low": 120},
        "business_insights": insights,
        "guardrails": {"dataset_is_observational": True},
    }
    ml_run = _create_completed_run(
        db_session,
        session_id="an_ml_counts",
        engine_type="ml",
        result_json=result_json,
    )

    for mode in (AnalystMode.BUSINESS, AnalystMode.PLAIN, AnalystMode.QA, AnalystMode.TECHNICAL):
        res = execute_analyst_query(
            db=db_session,
            settings=test_settings,
            run_id=ml_run.id,
            mode=mode,
            session_id="an_ml_counts",
        )
        assert res.is_grounded is True, f"Mode {mode} failed grounding: {res.ungrounded_values}"

    # Invented count must still be rejected
    bad_rep = validate_response_grounding(
        "Model classified 999 of 180 holdout records with 99.4% accuracy.",
        result_json,
        {},
        "ml",
    )
    assert bad_rep.is_grounded is False
    assert "999" in bad_rep.ungrounded_values


def test_groq_provider_failure_triggers_deterministic_fallback_and_streaming(
    db_session: Session,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Groq fails (timeout/500), both query and stream fall back to deterministic analyst cleanly."""
    from app.analyst.service import stream_analyst_query

    secret_key = "gsk_live_secret_never_leak"
    monkeypatch.setattr(test_settings, "llm_provider", "groq")
    monkeypatch.setattr(test_settings, "groq_api_key", secret_key)

    run = _create_completed_run(
        db_session,
        session_id="an_fb",
        engine_type="ab_test",
        result_json={
            "dataset": "ab.csv",
            "study_design": "randomized",
            "validation": {"srm": {"chi_square": 0.1, "p_value": 0.75, "passed": True}},
            "primary_metrics": {
                "groups": {
                    "control": {"users": 500, "conversion_rate": 0.10},
                    "treatment": {"users": 500, "conversion_rate": 0.14},
                },
                "lift": {"absolute_lift_pp": 4.0, "relative_lift_pct": 40.0},
                "hypothesis_test": {"z_statistic": 1.96, "p_value": 0.05, "confidence_interval": [0.0, 0.08]},
                "effect_size": {"cohens_h": 0.123, "interpretation": "Small effect"},
                "power": {"observed_power": 0.50},
            },
            "decision": {"verdict": "POSITIVE TREATMENT EFFECT", "explanation": "Significant lift."},
        },
    )

    def fail_post(*args, **kwargs):
        raise httpx.ReadTimeout("upstream timeout")

    monkeypatch.setattr(httpx.Client, "post", fail_post)
    resp = execute_analyst_query(
        db=db_session,
        settings=test_settings,
        run_id=run.id,
        mode=AnalystMode.BUSINESS,
        session_id="an_fb",
    )
    assert resp.provider == "deterministic_fallback"
    assert resp.is_grounded is True
    assert secret_key not in resp.response_text

    # Streaming failure triggers deterministic stream fallback
    def fail_stream(*args, **kwargs):
        raise httpx.ConnectError("network unreachable")

    monkeypatch.setattr(httpx.Client, "stream", fail_stream)
    sse_events = "".join(
        stream_analyst_query(
            db=db_session,
            settings=test_settings,
            run_id=run.id,
            mode=AnalystMode.PLAIN,
            session_id="an_fb",
        )
    )
    assert "event: chunk" in sse_events
    assert "event: done" in sse_events
    assert "deterministic_fallback" in sse_events
    assert secret_key not in sse_events

    # Verify GroqProvider.stream_generate parses valid SSE lines cleanly
    class _FakeStreamResp:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_lines(self):
            return iter([
                'data: {"choices":[{"delta":{"content":"Control "}}]}',
                'data: {"choices":[{"delta":{"content":"was 10%."}}]}',
                "data: [DONE]",
            ])

    monkeypatch.setattr(httpx.Client, "stream", lambda *a, **kw: _FakeStreamResp())
    gp = GroqProvider(api_key=secret_key, model="llama-3.3-70b-versatile")
    chunks = list(gp.stream_generate([{"role": "user", "content": "hi"}], {}, AnalystMode.PLAIN, "hi"))
    assert "".join(chunks) == "Control was 10%."


def test_grounding_handles_unicode_thousands_separators_without_weakening() -> None:
    """Groundedness must accept 10,000 / 10 000 / 10\\u202f000 / 10\\u00a0000 while rejecting invented numbers."""
    result_json = {
        "validation": {"total_users": 10000},
        "primary_metrics": {
            "groups": {
                "control": {"users": 5015, "conversion_rate": 0.12},
                "treatment": {"users": 4985, "conversion_rate": 0.1442},
            },
            "lift": {"absolute_lift_pp": 2.42},
        },
    }
    config_json = {"alpha": 0.05}

    # All four thousands-separator variants must pass grounding
    text_variants = (
        "Total users: 10,000. Control had 10 000? No, 5\u202f015 in control and 4\u00a0985 in treatment "
        "out of 10\u202f000 and 10\u00a0000 total, with +2.42% lift."
    )
    rep_ok = validate_response_grounding(text_variants, result_json, config_json, "ab_test")
    assert rep_ok.is_grounded is True, rep_ok.ungrounded_values

    # Invented numbers (even with Unicode thousands separators) must still be rejected
    bad_text = "Total users: 10\u202f000, but 99\u00a0999 users converted at 77.7%."
    rep_bad = validate_response_grounding(bad_text, result_json, config_json, "ab_test")
    assert rep_bad.is_grounded is False
    assert len(rep_bad.ungrounded_values) == 2


def test_question_aware_fallback_followup_context_and_error_logging(
    db_session: Session,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify distinct intents, baseline-aware rollout advice, follow-up history, and logged Groq errors."""
    monkeypatch.setattr(test_settings, "llm_provider", "deterministic_fallback")

    run = _create_completed_run(
        db_session,
        session_id="an_qaware",
        engine_type="ml",
        result_json={
            "dataset": "liftlab_randomized_experiment_demo.csv",
            "study_design": "observational",
            "data": {
                "test_rows": 1800,
                "positive_class_percentage": 9.4,
                "majority_class_baseline_accuracy": 0.906,
            },
            "guardrails": {"dataset_is_observational": True, "test_set_used_for_threshold_tuning": True},
            "model_selection": {
                "selected_model": "Logistic Regression",
                "selected_threshold": 0.16,
                "selection_criterion": "Composite CV & Val",
            },
            "selected_model_details": {
                "metrics": {
                    "accuracy": 0.8511,
                    "precision": 0.15,
                    "recall": 0.12,
                    "f1": 0.1333,
                    "roc_auc": 0.6106,
                    "pr_auc": 0.1398,
                },
                "confusion_matrix": {"tp": 20, "fp": 119, "fn": 149, "tn": 1512},
            },
            "model_comparison": [
                {"model": "Logistic Regression", "roc_auc": 0.6106, "pr_auc": 0.1398, "accuracy": 0.8511},
                {"model": "Tuned XGBoost", "roc_auc": 0.5827, "pr_auc": 0.1301, "accuracy": 0.8583},
            ],
        },
    )

    q_rollout = execute_analyst_query(
        db=db_session, settings=test_settings, run_id=run.id, mode=AnalystMode.QA,
        question="Should we roll this out?", session_id="an_qaware",
    )
    q_rely = execute_analyst_query(
        db=db_session, settings=test_settings, run_id=run.id, mode=AnalystMode.QA,
        question="How reliable are these predictions?", session_id="an_qaware",
    )
    q_metric = execute_analyst_query(
        db=db_session, settings=test_settings, run_id=run.id, mode=AnalystMode.QA,
        question="What does ROC-AUC mean?", session_id="an_qaware",
    )
    q_compare = execute_analyst_query(
        db=db_session, settings=test_settings, run_id=run.id, mode=AnalystMode.QA,
        question="Which model performed better?", session_id="an_qaware",
    )
    q_improve = execute_analyst_query(
        db=db_session, settings=test_settings, run_id=run.id, mode=AnalystMode.QA,
        question="What should we improve?", session_id="an_qaware",
    )

    answers = [
        q_rollout.response_text,
        q_rely.response_text,
        q_metric.response_text,
        q_compare.response_text,
        q_improve.response_text,
    ]
    assert len(set(answers)) == 5
    assert "not recommend" in q_rollout.response_text.lower()
    assert "90.6%" in q_rollout.response_text
    assert "0.6106" in q_rely.response_text
    assert "roc-auc" in q_metric.response_text.lower()
    assert "xgboost" in q_compare.response_text.lower()
    assert "improve" in q_improve.response_text.lower()
    for resp in (q_rollout, q_rely, q_metric, q_compare, q_improve):
        assert resp.is_grounded is True

    # Follow-up question preserves conversation history in messages sent to provider
    captured_messages: list[list[dict[str, str]]] = []

    class _CapturingProvider(GroqProvider):
        def generate(self, messages, context, mode, user_query):
            captured_messages.append(messages)
            return "Based on our discussion, start by adding stronger pre-event features."

    followup = execute_analyst_query(
        db=db_session,
        settings=test_settings,
        run_id=run.id,
        mode=AnalystMode.QA,
        question="What should we improve first?",
        provider_override=_CapturingProvider(api_key="test", model="openai/gpt-oss-120b"),
        session_id="an_qaware",
    )
    assert followup.is_grounded is True
    assert len(captured_messages[0]) > 2  # system + prior history turns + current question
    assert any("Should we roll this out?" in m["content"] for m in captured_messages[0])

    # Groq HTTP 413/500 failure logs actual status code & reason and falls back cleanly
    class _ErrResp:
        status_code = 413
        text = '{"error":{"message":"Request too large"}}'

    monkeypatch.setattr(test_settings, "llm_provider", "groq")
    monkeypatch.setattr(test_settings, "groq_api_key", "gsk_test_only")
    monkeypatch.setattr(httpx.Client, "post", lambda *a, **kw: _ErrResp())
    with caplog.at_level("WARNING", logger="liftlab.analyst"):
        fb = execute_analyst_query(
            db=db_session, settings=test_settings, run_id=run.id, mode=AnalystMode.QA,
            question="Should we roll this out?", session_id="an_qaware",
        )
    assert fb.provider == "deterministic_fallback"
    assert any("413" in rec.message for rec in caplog.records)


def test_analyst_midstream_sse_error_event(db_session: Session, test_settings) -> None:
    from app.analyst.service import stream_analyst_query
    from app.core.errors import LLMProviderError

    run = _create_completed_run(
        db_session,
        engine_type="ab_test",
        result_json={
            "dataset": "demo",
            "decision": {"verdict": "SHIP"},
            "primary_metrics": {
                "lift": {"absolute_lift_pp": 2.0},
                "hypothesis_test": {"p_value": 0.01},
            },
        },
        session_id="an_midstream",
    )

    class _MidstreamFailProvider:
        provider_name = "groq"
        model_name = "openai/gpt-oss-120b"

        def generate(self, **kwargs):
            raise AssertionError("not used")

        def stream_generate(self, **kwargs):
            yield "Observed lift is "
            raise LLMProviderError("Upstream socket dropped", code="LLM_TRANSPORT_ERROR")

    events = list(
        stream_analyst_query(
            db=db_session,
            settings=test_settings,
            run_id=run.id,
            mode=AnalystMode.BUSINESS,
            question="Summarize",
            provider_override=_MidstreamFailProvider(),
            session_id="an_midstream",
        )
    )
    assert any(ev.startswith("event: chunk\n") for ev in events)
    err_events = [ev for ev in events if ev.startswith("event: error\n")]
    assert len(err_events) == 1
    payload = json.loads(err_events[0].split("data: ", 1)[1])
    assert payload["code"] == "LLM_TRANSPORT_ERROR"
    assert payload["partial_text"] == "Observed lift is"





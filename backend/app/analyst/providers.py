from abc import ABC, abstractmethod
from collections.abc import Iterator
import json
import logging
from typing import Any

import httpx

from app.config import Settings
from app.core.errors import LLMProviderError
from app.schemas.analyst import AnalystMode

logger = logging.getLogger("liftlab.analyst")


class LLMProvider(ABC):
    """Modular LLM provider interface."""

    provider_name: str

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        context: dict[str, Any],
        mode: AnalystMode,
        user_query: str,
    ) -> str:
        """Return a complete text response."""

    @abstractmethod
    def stream_generate(
        self,
        messages: list[dict[str, str]],
        context: dict[str, Any],
        mode: AnalystMode,
        user_query: str,
    ) -> Iterator[str]:
        """Yield text chunks for streaming responses."""


class GroqProvider(LLMProvider):
    """Server-side Groq Chat Completions client via httpx."""

    provider_name = "groq"

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_seconds: float = 20.0,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def generate(
        self,
        messages: list[dict[str, str]],
        context: dict[str, Any],
        mode: AnalystMode,
        user_query: str,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 1500,
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(url, headers=self._headers(), json=payload)
        except httpx.TimeoutException:
            logger.warning("Groq API request timed out after %ss", self.timeout_seconds)
            raise LLMProviderError(
                message="LLM provider request timed out. Please retry shortly.",
                code="LLM_TIMEOUT",
                status_code=504,
            )
        except httpx.HTTPError as exc:
            logger.warning("Groq API transport error: %s", type(exc).__name__)
            raise LLMProviderError(
                message="Failed to reach the LLM provider.",
                code="LLM_TRANSPORT_ERROR",
                status_code=502,
            )

        if resp.status_code == 429:
            raise LLMProviderError(
                message="Upstream LLM rate limit reached. Please wait and retry.",
                code="LLM_UPSTREAM_RATE_LIMIT",
                status_code=429,
            )
        if resp.status_code >= 400:
            err_detail = resp.text[:300]
            logger.warning("Groq API returned status=%s detail=%s", resp.status_code, err_detail)
            raise LLMProviderError(
                message=f"LLM provider returned HTTP {resp.status_code}.",
                code="LLM_PROVIDER_HTTP_ERROR",
                status_code=502,
            )

        data = resp.json()
        choices = data.get("choices") or []
        if not choices or not choices[0].get("message", {}).get("content"):
            raise LLMProviderError(
                message="LLM provider returned an empty response.",
                code="LLM_EMPTY_RESPONSE",
                status_code=502,
            )
        return str(choices[0]["message"]["content"]).strip()

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        context: dict[str, Any],
        mode: AnalystMode,
        user_query: str,
    ) -> Iterator[str]:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 1500,
            "stream": True,
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                with client.stream("POST", url, headers=self._headers(), json=payload) as resp:
                    if resp.status_code == 429:
                        logger.warning("Groq streaming API returned status=429 rate limit")
                        raise LLMProviderError(
                            message="Upstream LLM rate limit reached.",
                            code="LLM_UPSTREAM_RATE_LIMIT",
                            status_code=429,
                        )
                    if resp.status_code >= 400:
                        err_body = resp.read().decode("utf-8", errors="ignore")[:300]
                        logger.warning(
                            "Groq streaming API returned status=%s detail=%s",
                            resp.status_code,
                            err_body,
                        )
                        raise LLMProviderError(
                            message=f"LLM provider returned HTTP {resp.status_code}.",
                            code="LLM_PROVIDER_HTTP_ERROR",
                            status_code=502,
                        )
                    yielded_any = False
                    for line in resp.iter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        chunk_raw = line[6:].strip()
                        if chunk_raw == "[DONE]":
                            break
                        chunk = json.loads(chunk_raw)
                        delta = (
                            (chunk.get("choices") or [{}])[0]
                            .get("delta", {})
                            .get("content")
                        )
                        if delta:
                            yielded_any = True
                            yield str(delta)
                    if not yielded_any:
                        logger.warning("Groq streaming API completed with empty content")
                        raise LLMProviderError(
                            message="LLM streaming provider returned an empty response.",
                            code="LLM_EMPTY_RESPONSE",
                            status_code=502,
                        )
        except httpx.TimeoutException:
            raise LLMProviderError(
                message="LLM streaming request timed out.",
                code="LLM_TIMEOUT",
                status_code=504,
            )
        except httpx.HTTPError:
            raise LLMProviderError(
                message="Failed to stream from the LLM provider.",
                code="LLM_TRANSPORT_ERROR",
                status_code=502,
            )


class DeterministicFallbackProvider(LLMProvider):
    """Deterministic, strictly JSON-grounded analyst used when no Groq API key is set."""

    provider_name = "deterministic_fallback"

    def generate(
        self,
        messages: list[dict[str, str]],
        context: dict[str, Any],
        mode: AnalystMode,
        user_query: str,
    ) -> str:
        engine = context["engine_type"]
        res = context["structured_results"]

        if engine == "ml":
            return self._narrate_ml(res, mode, user_query)
        if engine == "ab_test":
            return self._narrate_ab(res, mode, user_query)
        if engine == "sequential":
            return self._narrate_sequential(res, mode, user_query)
        if engine == "bandit":
            return self._narrate_bandit(res, mode, user_query)
        return "Structured results loaded; no engine-specific template available."

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        context: dict[str, Any],
        mode: AnalystMode,
        user_query: str,
    ) -> Iterator[str]:
        full = self.generate(messages, context, mode, user_query)
        words = full.split(" ")
        for idx in range(0, len(words), 6):
            piece = " ".join(words[idx : idx + 6])
            if idx + 6 < len(words):
                piece += " "
            yield piece

    @staticmethod
    def _classify_intent(query: str) -> str:
        q = (query or "").strip().lower()
        if any(k in q for k in ("discover", "key findings", "summarize", "summary", "what happened")):
            return "summary"
        if any(k in q for k in ("what does", "what is", "mean", "define", "roc-auc", "roc auc", "pr-auc", "pr auc", "precision", "recall", "f1")):
            return "metric_explain"
        if any(k in q for k in ("roll out", "roll this out", "rollout", "deploy", "ship", "launch", "use this model", "production")):
            return "rollout"
        if any(k in q for k in ("which model", "compare", "better", "xgboost", "logistic")):
            return "model_compare"
        if any(k in q for k in ("improve", "weakness", "fix", "better results")):
            return "improve"
        if any(k in q for k in ("reliable", "reliability", "trust", "accurate", "accuracy", "confidence")):
            return "reliability"
        if any(k in q for k in ("business manager", "non-technical", "simple", "stakeholder")):
            return "business_manager"
        return "summary"

    def _narrate_ml(self, res: dict[str, Any], mode: AnalystMode, query: str) -> str:
        sel = res.get("model_selection", {})
        details = res.get("selected_model_details", {})
        metrics = details.get("metrics", {})
        data_info = res.get("data", {})
        guard = res.get("guardrails", {})
        insights = res.get("business_insights") or {}
        qual = insights.get("model_quality") or {}
        comp = res.get("model_comparison") or []

        model_name = sel.get("selected_model") or "Selected model"
        acc = metrics.get("accuracy")
        prec = metrics.get("precision")
        rec = metrics.get("recall")
        f1 = metrics.get("f1")
        roc_auc = metrics.get("roc_auc")
        pr_auc = metrics.get("pr_auc")
        thr = sel.get("selected_threshold")
        test_rows = data_info.get("test_rows")
        pos_pct = data_info.get("positive_class_percentage")
        baseline = qual.get("majority_class_baseline_accuracy") or data_info.get("majority_class_baseline_accuracy")
        if baseline is None and isinstance(pos_pct, (int, float)):
            baseline = round(max(pos_pct / 100.0, 1.0 - pos_pct / 100.0), 4)

        intent = self._classify_intent(query)
        prefix = "[Fallback summary — live AI unavailable] "

        if mode == AnalystMode.TECHNICAL and intent == "summary":
            cm = details.get("confusion_matrix", {})
            return (
                f"{prefix}{model_name} on {res.get('dataset')} (`test_rows`={test_rows}, threshold={thr}): "
                f"`accuracy`={acc}, `precision`={prec}, `recall`={rec}, `f1`={f1}, `roc_auc`={roc_auc}, `pr_auc`={pr_auc}. "
                f"Confusion matrix: TP={cm.get('tp')}, FP={cm.get('fp')}, FN={cm.get('fn')}, TN={cm.get('tn')}."
            )

        if intent == "rollout":
            below_base = isinstance(acc, (int, float)) and isinstance(baseline, (int, float)) and acc < baseline
            weak_auc = isinstance(roc_auc, (int, float)) and roc_auc < 0.70
            if below_base or weak_auc:
                base_txt = f" (below the majority-class baseline of {baseline:.1%})" if isinstance(baseline, (int, float)) else ""
                return (
                    f"{prefix}I would not recommend rolling {model_name} out to production yet. "
                    f"Its test accuracy is {acc:.1%}{base_txt} on {test_rows} holdout records, "
                    f"with ROC-AUC {roc_auc} and PR-AUC {pr_auc}, meaning it struggles to separate positive cases "
                    f"(precision {prec}, recall {rec}). Use it only for exploratory scoring until signal quality improves."
                )
            return (
                f"{prefix}{model_name} is a reasonable candidate for a controlled rollout: test accuracy is {acc} "
                f"with ROC-AUC {roc_auc}, precision {prec}, and recall {rec} at cutoff {thr}. "
                "Start with human-in-the-loop review on top-scored records before automating actions."
            )

        if intent == "reliability":
            base_note = f" vs. a {baseline:.1%} majority-class baseline" if isinstance(baseline, (int, float)) else ""
            return (
                f"{prefix}Prediction reliability is {'limited' if (roc_auc or 0) < 0.7 else 'solid'}: "
                f"{model_name} achieved {acc} accuracy{base_note}, ROC-AUC {roc_auc}, PR-AUC {pr_auc}, "
                f"precision {prec}, and recall {rec} across {test_rows} unseen holdout records (positive rate {pos_pct}%)."
            )

        if intent == "metric_explain":
            ql = (query or "").lower()
            if "pr-auc" in ql or "pr auc" in ql:
                return (
                    f"{prefix}PR-AUC measures how well the model balances precision (avoiding false alarms) and recall "
                    f"(catching real positives) across all cutoffs. Here, {model_name} scored {pr_auc} against a {pos_pct}% positive base rate."
                )
            if "precision" in ql or "recall" in ql:
                return (
                    f"{prefix}Precision ({prec}) is the share of flagged records that actually turned out positive, "
                    f"while recall ({rec}) is the share of all actual positives the model caught at cutoff {thr}."
                )
            return (
                f"{prefix}ROC-AUC measures how well {model_name} ranks positive outcomes ahead of negative ones "
                f"(higher is better, up to 1.00). This model scored {roc_auc} on {test_rows} holdout records."
            )

        if intent == "model_compare" and comp:
            top_rows = comp[:3]
            parts = [
                f"{r.get('model')}: ROC-AUC {r.get('roc_auc')}, PR-AUC {r.get('pr_auc')}, accuracy {r.get('accuracy')}"
                for r in top_rows
            ]
            return (
                f"{prefix}{model_name} was selected as the top performer among the evaluated candidates: "
                + "; ".join(parts)
                + "."
            )

        if intent == "improve":
            weaknesses = []
            if isinstance(acc, (int, float)) and isinstance(baseline, (int, float)) and acc < baseline:
                weaknesses.append(f"test accuracy ({acc:.1%}) trails the {baseline:.1%} majority-class baseline")
            if isinstance(roc_auc, (int, float)) and roc_auc < 0.70:
                weaknesses.append(f"ROC-AUC ({roc_auc}) shows modest ranking power")
            if isinstance(rec, (int, float)) and rec < 0.50:
                weaknesses.append(f"recall ({rec}) misses most positive cases")
            w_text = "; ".join(weaknesses) if weaknesses else f"precision ({prec}) and recall ({rec}) trade off at cutoff {thr}"
            return (
                f"{prefix}The main limitation is that {w_text}. "
                "To improve results, add stronger behavioral or pre-event features, test higher/lower probability cutoffs, "
                "and collect more positive examples (currently "
                f"{pos_pct}% of rows)."
            )

        if intent == "business_manager":
            return (
                f"{prefix}In plain terms, {model_name} was tested on {test_rows} past records to spot likely positive outcomes "
                f"(which happen {pos_pct}% of the time). It correctly flags {rec:.0%} of actual positives with {prec:.0%} precision "
                f"(overall accuracy {acc:.1%}). Because these are observational patterns, treat scores as prioritization signals rather than guarantees."
            )

        # Default concise summary
        risk_counts = res.get("risk_tier_counts") or {}
        qual_label = qual.get("quality_label")
        qual_part = f" ({qual_label})" if qual_label else ""
        risk_part = (
            f" Holdout breakdown: {risk_counts.get('High', 0)} High Risk, "
            f"{risk_counts.get('Medium', 0)} Medium Risk, {risk_counts.get('Low', 0)} Low Risk."
            if risk_counts
            else ""
        )
        return (
            f"{prefix}{model_name} was selected for {res.get('dataset')} ({test_rows} holdout rows, cutoff {thr}){qual_part}. "
            f"It achieved {acc} accuracy (ROC-AUC {roc_auc}, PR-AUC {pr_auc}, precision {prec}, recall {rec}, F1 {f1})."
            f"{risk_part}"
        )

    def _narrate_ab(self, res: dict[str, Any], mode: AnalystMode, query: str) -> str:
        pm = res.get("primary_metrics", {})
        groups = pm.get("groups", {})
        ctrl = groups.get("control", {})
        trt = groups.get("treatment", {})
        lift = pm.get("lift", {})
        ht = pm.get("hypothesis_test", {})
        es = pm.get("effect_size", {})
        pwr = pm.get("power", {})
        srm = res.get("validation", {}).get("srm", {})
        cuped = res.get("cuped")
        decision = res.get("decision", {})

        cuped_line = ""
        if cuped:
            cuped_line = (
                f"\n- **CUPED (`{cuped.get('covariate_column')}`)**: `covariate_outcome_correlation` = "
                f"{cuped.get('covariate_outcome_correlation')}, `theta` = {cuped.get('theta')}, "
                f"`original_se` = {cuped.get('original_se')} -> `adjusted_se` = {cuped.get('adjusted_se')} "
                f"(`variance_reduction_pct` = {cuped.get('variance_reduction_pct')}%)."
            )

        if mode == AnalystMode.BUSINESS:
            return (
                f"**Experiment Verdict: {decision.get('verdict')}** (`decision.verdict`).\n"
                f"{decision.get('explanation')}\n"
                f"- **Conversion Impact**: Control (`groups.control.conversion_rate` = "
                f"{round((ctrl.get('conversion_rate') or 0) * 100, 2)}%) vs. Treatment "
                f"(`groups.treatment.conversion_rate` = {round((trt.get('conversion_rate') or 0) * 100, 2)}%), "
                f"an absolute lift of `lift.absolute_lift_pp` = {lift.get('absolute_lift_pp')} pp.\n"
                f"- **Reliability**: `srm.passed` = {srm.get('passed')} (`srm.p_value` = {srm.get('p_value')}); "
                f"hypothesis test `p_value` = {ht.get('p_value')}."
                f"{cuped_line}"
            )

        return (
            f"**Classical A/B Statistical Analysis (`decision.verdict`: {decision.get('verdict')}):**\n"
            f"- **Sample & SRM**: Control `users` = {ctrl.get('users')}, Treatment `users` = {trt.get('users')}; "
            f"`srm.chi_square` = {srm.get('chi_square')}, `srm.p_value` = {srm.get('p_value')}.\n"
            f"- **Primary Inference**: `absolute_lift_pp` = {lift.get('absolute_lift_pp')} pp "
            f"(`relative_lift_pct` = {lift.get('relative_lift_pct')}%), `z_statistic` = {ht.get('z_statistic')}, "
            f"`p_value` = {ht.get('p_value')}, `Newcombe CI` = {ht.get('confidence_interval')}.\n"
            f"- **Effect Size & Power**: `cohens_h` = {es.get('cohens_h')} ({es.get('interpretation')}), "
            f"`observed_power` = {pwr.get('observed_power')}."
            f"{cuped_line}"
        )

    def _narrate_sequential(self, res: dict[str, Any], mode: AnalystMode, query: str) -> str:
        cs = res.get("current_summary", {})
        return (
            f"**Sequential Testing Analysis ({res.get('method_label')}):**\n"
            f"- **Decision**: `{res.get('current_decision')}` — {res.get('decision_explanation')}\n"
            f"- **Current Cumulative Counts**: `control_n` = {cs.get('control_n')} "
            f"(`control_rate` = {round((cs.get('control_rate') or 0) * 100, 2)}%), "
            f"`treatment_n` = {cs.get('treatment_n')} "
            f"(`treatment_rate` = {round((cs.get('treatment_rate') or 0) * 100, 2)}%), "
            f"`absolute_lift_pp` = {cs.get('absolute_lift_pp')} pp.\n"
            f"- **Sequential Evidence**: `{cs.get('evidence_metric')}` = {cs.get('evidence_value')} vs. "
            f"`boundary_value` = {cs.get('boundary_value')} across `total_checkpoints` = {res.get('total_checkpoints')} "
            f"(`repeated_fixed_alpha_tests_used` = {res.get('methodology_guardrails', {}).get('repeated_fixed_alpha_tests_used')})."
        )

    def _narrate_bandit(self, res: dict[str, Any], mode: AnalystMode, query: str) -> str:
        algos = res.get("algorithms", {})
        prim = res.get("primary_algorithm", "thompson_sampling")
        info = algos.get(prim, {})
        comp = res.get("comparison")

        regret_text = (
            f"`cumulative_regret` = {info.get('cumulative_regret')} "
            f"(`regret_reduction_vs_uniform_pct` = {info.get('regret_reduction_vs_uniform_pct')}% vs. uniform allocation)."
            if info.get("regret_available")
            else "Oracle regret is unavailable (`regret_available` = false) because true counterfactual reward probabilities are unknown in real observed data."
        )
        comp_line = ""
        if comp:
            comp_line = (
                f"\n- **TS vs. UCB1 Comparison**: `winner_by_total_reward` = {comp.get('winner_by_total_reward')} "
                f"(Thompson Sampling `total_reward` = {comp.get('thompson_sampling_total_reward')} vs. "
                f"UCB1 `total_reward` = {comp.get('ucb1_total_reward')})."
            )
        return (
            f"**Traffic Optimization Summary (Multi-Armed Bandit — NOT Hypothesis Testing):**\n"
            f"- **Primary Policy (`{prim}`)**: `total_reward` = {info.get('total_reward')} over "
            f"`total_pulls` = {info.get('total_pulls')} (`overall_reward_rate` = {info.get('overall_reward_rate')}).\n"
            f"- **Leading Arm**: `{info.get('best_performing_arm_empirical')}` receiving "
            f"`best_arm_allocation_pct` = {info.get('best_arm_allocation_pct')}% of traffic.\n"
            f"- **Regret**: {regret_text}"
            f"{comp_line}"
        )


def get_llm_provider(settings: Settings) -> LLMProvider:
    provider_key = settings.llm_provider.strip().lower()
    if provider_key == "groq" and settings.groq_api_key.strip():
        return GroqProvider(
            api_key=settings.groq_api_key.strip(),
            model=settings.groq_model,
            base_url=settings.groq_api_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return DeterministicFallbackProvider()

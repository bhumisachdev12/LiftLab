import json
from typing import Any

from app.schemas.analyst import AnalystMode

MODE_INSTRUCTIONS: dict[AnalystMode, str] = {
    AnalystMode.PLAIN: (
        "Answer in natural, conversational English as if speaking to a colleague in a meeting. "
        "Lead with a direct answer to the user's question, keep it concise, avoid jargon, and only "
        "mention numbers that directly support your answer."
    ),
    AnalystMode.TECHNICAL: (
        "Give a direct, rigorous technical answer to the user's question using the exact test "
        "statistics, confidence intervals, baselines, or validation metrics from the JSON."
    ),
    AnalystMode.BUSINESS: (
        "Speak like an approachable data analyst advising a business manager. Avoid statistical jargon, "
        "answer the specific question directly, highlight practical risks (e.g., if accuracy is below "
        "the majority-class baseline), and give clear next steps."
    ),
    AnalystMode.QA: (
        "Answer the user's exact question directly and conversationally using the JSON context and "
        "prior conversation. Do not repeat the whole report. If a requested metric is absent, say so."
    ),
}


def build_prompt_messages(
    context: dict[str, Any],
    mode: AnalystMode,
    user_query: str,
    history: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Construct conversational, question-aware, strictly JSON-grounded messages."""
    rules_text = "\n".join(f"- {r}" for r in context["guardrail_rules"])
    system_prompt = (
        "You are LiftLab's AI Experiment Analyst—an intelligent, approachable data analyst "
        "helping a teammate interpret one specific completed experiment.\n\n"
        "COMMUNICATION STYLE:\n"
        "- Use natural, conversational English. Skip generic introductions and robotic headings.\n"
        "- Give a direct answer to the user's specific question first, then briefly explain why.\n"
        "- Do NOT dump the entire report or list every metric unless the user asks for a full summary.\n"
        "- Use bullet points only when they genuinely make a comparison or action list clearer.\n"
        "- Use prior conversation history naturally for follow-up questions.\n\n"
        "STATISTICAL INTEGRITY (STRICT):\n"
        "1. ONLY use numbers present in the JSON context below—never invent, round loosely, or extrapolate.\n"
        "2. Distinguish accuracy, precision, recall, ROC-AUC, PR-AUC, and prediction confidence.\n"
        "3. For ML rollout/reliability questions, compare test accuracy against `majority_class_baseline_accuracy` "
        "(do NOT recommend deploying a model whose accuracy is below the majority-class baseline or whose "
        "discrimination/recall is weak).\n"
        "4. If a metric is null or missing, state that it is unavailable.\n"
        "5. Methodological framing:\n"
        f"   Framing: {context['framing']}\n"
        f"{rules_text}\n\n"
        f"RESPONSE STYLE ({mode.value}): {MODE_INSTRUCTIONS[mode]}\n\n"
        "EXPERIMENT RESULTS (JSON ONLY — NO RAW CSV DATA):\n"
        f"{json.dumps(context['structured_results'])}"
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for item in history:
        messages.append({"role": "user", "content": item["user_query"]})
        messages.append({"role": "assistant", "content": item["response_text"]})
    messages.append({"role": "user", "content": user_query})
    return messages

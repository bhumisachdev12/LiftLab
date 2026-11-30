import re
from dataclasses import dataclass
from typing import Any

THOUSANDS_SEP_PATTERN = re.compile(r"[,\u0020\u00a0\u202f]")
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:[,\u0020\u00a0\u202f]\d{3})*(?:\.\d+)?%?")
FIELD_PATH_PATTERN = re.compile(r"`([a-zA-Z0-9_.\[\]]+)`")


@dataclass
class GroundingReport:
    is_grounded: bool
    cited_fields: list[str]
    ungrounded_values: list[str]
    policy_violations: list[str]


def _collect_allowed_numbers(
    obj: Any,
    out: set[float],
    path_keys: set[str],
    prefix: str = "",
) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            full_key = f"{prefix}.{k}" if prefix else str(k)
            path_keys.add(str(k))
            path_keys.add(full_key)
            _collect_allowed_numbers(v, out, path_keys, full_key)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _collect_allowed_numbers(item, out, path_keys, f"{prefix}[{idx}]")
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        val = float(obj)
        out.add(val)
        out.add(abs(val))
        # Allow percentage & percentage-point conversions for proportions/rates
        if -1.0 <= val <= 1.0:
            out.add(val * 100.0)
            out.add(abs(val * 100.0))


def _build_allowed_set(
    result_json: dict[str, Any],
    config_json: dict[str, Any],
) -> tuple[set[float], set[str]]:
    allowed: set[float] = {0.0, 1.0, 100.0}
    path_keys: set[str] = set()
    _collect_allowed_numbers(result_json, allowed, path_keys)
    _collect_allowed_numbers(config_json, allowed, path_keys)

    # Allow confidence level percentages derived from alpha (e.g. alpha=0.05 -> 95%)
    alpha = config_json.get("alpha") or result_json.get("parameters", {}).get("alpha")
    if isinstance(alpha, (int, float)) and 0 < alpha < 1:
        allowed.add((1.0 - float(alpha)) * 100.0)
        allowed.add(float(alpha) * 100.0)

    # Allow step indices 1..total_checkpoints if checkpoints exist
    total_ckpts = result_json.get("total_checkpoints")
    if isinstance(total_ckpts, int):
        for s in range(1, total_ckpts + 1):
            allowed.add(float(s))

    # Allow exact confusion-matrix sums (correct predictions & total evaluated) for historical and new ML runs
    cm = (result_json.get("selected_model_details") or {}).get("confusion_matrix")
    if isinstance(cm, dict) and all(isinstance(cm.get(k), int) for k in ("tp", "tn", "fp", "fn")):
        correct = cm["tp"] + cm["tn"]
        total_eval = correct + cm["fp"] + cm["fn"]
        allowed.add(float(correct))
        allowed.add(float(total_eval))

    return allowed, path_keys


def _is_number_grounded(val: float, allowed: set[float]) -> bool:
    for target in allowed:
        tol = max(0.015, 0.01 * abs(target))
        if abs(val - target) <= tol:
            return True
    return False


def validate_response_grounding(
    response_text: str,
    result_json: dict[str, Any],
    config_json: dict[str, Any],
    engine_type: str,
) -> GroundingReport:
    """Verify numeric claims and methodological guardrails against persisted result JSON."""
    allowed, path_keys = _build_allowed_set(result_json, config_json)

    # Strip numbered markdown list prefixes ("1. ", "2. ") and inline code field paths
    cleaned_lines = []
    for line in response_text.splitlines():
        stripped = re.sub(r"^\s*\d+\.\s+", "", line)
        cleaned_lines.append(stripped)
    scan_text = "\n".join(cleaned_lines)

    # Remove identifier-embedded numbers like "UCB1", "v1.0.0", "llama-3.3-70b"
    scan_text = re.sub(r"\b[A-Za-z]+[-_]?\d+(?:\.\d+)*\b", "", scan_text)

    ungrounded: list[str] = []
    for match in NUMBER_PATTERN.finditer(scan_text):
        token = match.group(0)
        num_str = THOUSANDS_SEP_PATTERN.sub("", token.rstrip("%"))
        try:
            num_val = float(num_str)
        except ValueError:
            continue
        if not _is_number_grounded(num_val, allowed):
            if token not in ungrounded:
                ungrounded.append(token)

    cited_fields = [
        f for f in FIELD_PATH_PATTERN.findall(response_text)
        if f in path_keys or f.split(".")[0] in path_keys
    ]

    # Methodology guardrail checks
    policy_violations: list[str] = []
    lowered = response_text.lower()
    if engine_type == "ml" and result_json.get("study_design") == "observational":
        if re.search(r"\b(caused|causal effect|statistically significant lift|randomized treatment)\b", lowered):
            policy_violations.append(
                "Observational ML results must not claim causal treatment effects or randomized lift."
            )
    if engine_type == "bandit":
        if re.search(r"\b(p-value|null hypothesis|confidence interval)\b", lowered):
            policy_violations.append(
                "Multi-Armed Bandit outputs represent traffic optimization, not hypothesis testing."
            )

    is_grounded = len(ungrounded) == 0 and len(policy_violations) == 0
    return GroundingReport(
        is_grounded=is_grounded,
        cited_fields=list(dict.fromkeys(cited_fields)),
        ungrounded_values=ungrounded,
        policy_violations=policy_violations,
    )

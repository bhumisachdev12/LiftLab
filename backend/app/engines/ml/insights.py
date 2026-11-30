from typing import Any

import numpy as np
import pandas as pd


def _humanize_feature_name(raw_name: str) -> tuple[str, str | None]:
    """Convert sklearn transformer names ('numeric__x', 'categorical__col_val') into clean labels."""
    if raw_name.startswith("numeric__"):
        return raw_name[len("numeric__") :], None
    if raw_name.startswith("categorical__"):
        rest = raw_name[len("categorical__") :]
        return rest, "categorical"
    return raw_name, None


def _build_action_for_factor(
    column: str,
    direction: str,
    target_column: str,
    pos_label: str,
) -> str:
    low = column.lower()
    if "ticket" in low or "support" in low:
        return "Audit recurring support tickets and fast-track unresolved issues for flagged accounts."
    if "login" in low or "inactiv" in low or "usage" in low or "recency" in low:
        return f"Trigger proactive engagement or re-onboarding when '{column}' indicates declining activity."
    if "contract" in low or "plan" in low or "tier" in low:
        return f"Review contract/plan terms around '{column}' and test targeted incentives for higher-risk tiers."
    if "tenure" in low:
        return "Strengthen early-lifecycle onboarding for newer customers who show elevated positive risk."
    if "charge" in low or "price" in low or "balance" in low or "debt" in low:
        return f"Review pricing, billing, or financial stress indicators linked to '{column}'."
    if "auto_pay" in low or "payment" in low:
        return f"Evaluate friction in '{column}' and encourage lower-friction billing options where appropriate."
    if direction == "higher":
        return f"Monitor records with elevated '{column}' as a priority indicator for '{target_column} = {pos_label}'."
    return f"Monitor records with lower '{column}' values when prioritizing '{target_column} = {pos_label}' outreach."


def build_business_insights(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
    feature_importances: list[dict[str, Any]],
    test_eval: dict[str, Any],
    majority_baseline_test: float,
    target_column: str,
    target_mapping: dict[str, Any],
    dataset_name: str,
) -> dict[str, Any]:
    """Generate strictly data-grounded business summaries, discoveries, and actions."""
    pos_label = str(target_mapping.get("1", "1"))
    neg_label = str(target_mapping.get("0", "0"))

    cm = test_eval["confusion_matrix"]
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
    total_test = tn + fp + fn + tp
    predicted_pos = tp + fp
    predicted_neg = tn + fn
    predicted_pos_pct = round((predicted_pos / total_test) * 100.0, 1) if total_test else 0.0
    actual_pos = tp + fn
    actual_pos_pct = round((actual_pos / total_test) * 100.0, 1) if total_test else 0.0

    overview_text = (
        f"Out of {total_test:,} unseen records analyzed from {dataset_name}, the model flagged "
        f"{predicted_pos:,} ({predicted_pos_pct}%) as likely '{pos_label}' and "
        f"{predicted_neg:,} ({round(100.0 - predicted_pos_pct, 1)}%) as '{neg_label}' "
        f"(actual '{pos_label}' rate in holdout: {actual_pos_pct}%)."
    )

    prediction_overview = {
        "total_records_analysed": total_test,
        "predicted_positive_count": predicted_pos,
        "predicted_negative_count": predicted_neg,
        "predicted_positive_pct": predicted_pos_pct,
        "actual_positive_count": actual_pos,
        "actual_positive_pct": actual_pos_pct,
        "positive_label": pos_label,
        "negative_label": neg_label,
        "summary_text": overview_text,
    }

    # Discover directional associations strictly on X_train / y_train (never test set)
    base_rate = float(y_train.mean())
    higher_risk_factors: list[dict[str, Any]] = []
    lower_risk_factors: list[dict[str, Any]] = []
    seen_columns: set[str] = set()

    for item in feature_importances:
        raw_name = item["feature"]
        clean_name, kind = _humanize_feature_name(raw_name)

        if kind is None and clean_name in numeric_features:
            col = clean_name
            if col in seen_columns:
                continue
            valid = X_train[col].notna()
            if valid.sum() < 10:
                continue
            pos_vals = X_train.loc[valid & (y_train == 1), col]
            neg_vals = X_train.loc[valid & (y_train == 0), col]
            if pos_vals.empty or neg_vals.empty:
                continue
            pos_mean = float(pos_vals.mean())
            neg_mean = float(neg_vals.mean())
            if abs(pos_mean - neg_mean) < 1e-9:
                continue
            seen_columns.add(col)
            if pos_mean > neg_mean:
                higher_risk_factors.append(
                    {
                        "column": col,
                        "pattern": f"Higher '{col}'",
                        "direction": "higher",
                        "evidence": (
                            f"Average '{col}' is {pos_mean:.2f} among '{pos_label}' cases vs. "
                            f"{neg_mean:.2f} among '{neg_label}' cases."
                        ),
                    }
                )
            else:
                lower_risk_factors.append(
                    {
                        "column": col,
                        "pattern": f"Higher '{col}' (lower risk) / Lower '{col}' (higher risk)",
                        "direction": "lower",
                        "evidence": (
                            f"Average '{col}' is {neg_mean:.2f} among '{neg_label}' cases vs. "
                            f"{pos_mean:.2f} among '{pos_label}' cases."
                        ),
                    }
                )
        elif kind is None and clean_name in categorical_features:
            matched_col = clean_name
            vc = X_train[matched_col].fillna("__MISSING__").astype(str).value_counts()
            for cat_val, count in vc.items():
                if int(count) < 5:
                    continue
                key_id = f"{matched_col}={cat_val}"
                if key_id in seen_columns:
                    continue
                mask = X_train[matched_col].fillna("__MISSING__").astype(str) == str(cat_val)
                cat_rate = float(y_train.loc[mask].mean())
                if abs(cat_rate - base_rate) < 0.03:
                    continue
                seen_columns.add(key_id)
                bucket = higher_risk_factors if cat_rate >= base_rate + 0.03 else lower_risk_factors
                direction = "higher" if cat_rate >= base_rate + 0.03 else "lower"
                bucket.append(
                    {
                        "column": matched_col,
                        "pattern": f"{matched_col} = '{cat_val}'",
                        "direction": direction,
                        "evidence": (
                            f"'{matched_col} = {cat_val}' has a {cat_rate * 100:.1f}% "
                            f"'{pos_label}' rate vs. {base_rate * 100:.1f}% overall ({int(count)} training records)."
                        ),
                    }
                )
        elif kind == "categorical":
            matched_col = None
            matched_val = None
            for cat_col in sorted(categorical_features, key=len, reverse=True):
                prefix = f"{cat_col}_"
                if clean_name.startswith(prefix):
                    matched_col = cat_col
                    matched_val = clean_name[len(prefix) :]
                    break
            if matched_col is None or matched_val is None:
                continue
            key_id = f"{matched_col}={matched_val}"
            if key_id in seen_columns:
                continue
            mask = X_train[matched_col].astype(str) == matched_val
            count = int(mask.sum())
            if count < 5:
                continue
            cat_rate = float(y_train.loc[mask].mean())
            seen_columns.add(key_id)
            if cat_rate >= base_rate + 0.03:
                higher_risk_factors.append(
                    {
                        "column": matched_col,
                        "pattern": f"{matched_col} = '{matched_val}'",
                        "direction": "higher",
                        "evidence": (
                            f"'{matched_col} = {matched_val}' has a {cat_rate * 100:.1f}% "
                            f"'{pos_label}' rate vs. {base_rate * 100:.1f}% overall ({count} training records)."
                        ),
                    }
                )
            elif cat_rate <= base_rate - 0.03:
                lower_risk_factors.append(
                    {
                        "column": matched_col,
                        "pattern": f"{matched_col} = '{matched_val}'",
                        "direction": "lower",
                        "evidence": (
                            f"'{matched_col} = {matched_val}' has a {cat_rate * 100:.1f}% "
                            f"'{pos_label}' rate vs. {base_rate * 100:.1f}% overall ({count} training records)."
                        ),
                    }
                )

    higher_risk_factors = higher_risk_factors[:4]
    lower_risk_factors = lower_risk_factors[:4]

    metrics = test_eval["metrics"]
    roc_auc = metrics.get("roc_auc")
    pr_auc = metrics.get("pr_auc")
    acc = metrics["accuracy"]
    recall = metrics["recall"]
    precision = metrics["precision"]

    approx_correct = round(acc * 100)
    approx_base = round(majority_baseline_test * 100)
    correct_test_count = int(cm["tn"] + cm["tp"])
    acc_pct_str = f"{acc * 100:.1f}%" if (acc * 100) % 1 >= 0.05 else f"{round(acc * 100)}%"

    if roc_auc is None or roc_auc < 0.60 or acc < majority_baseline_test - 0.02:
        tier = "weak"
        quality_label = "Needs improvement"
        headline = "Needs improvement — limited predictive signal"
        quality_summary = (
            f"{acc_pct_str} test accuracy — {correct_test_count:,} of {total_test:,} holdout records correctly classified "
            f"(compared to {majority_baseline_test * 100:.1f}% from always guessing the most common outcome). "
            "Current columns show weak separation; review your selected outcome or add stronger historical behavior signals."
        )
    elif roc_auc >= 0.80 and acc >= majority_baseline_test:
        tier = "strong"
        quality_label = "Performing well"
        headline = "Performing well — strong signal on unseen test data"
        quality_summary = (
            f"{acc_pct_str} test accuracy — {correct_test_count:,} of {total_test:,} holdout records correctly classified "
            f"(outperforming the {majority_baseline_test * 100:.1f}% baseline). It catches {recall * 100:.1f}% of actual '{pos_label}' cases "
            f"with {precision * 100:.1f}% precision when flagged."
        )
    elif roc_auc >= 0.70:
        tier = "moderate"
        quality_label = "Performing reasonably"
        headline = "Performing reasonably — useful for prioritizing attention"
        quality_summary = (
            f"{acc_pct_str} test accuracy — {correct_test_count:,} of {total_test:,} holdout records correctly classified "
            f"(baseline: {majority_baseline_test * 100:.1f}%). It identifies {recall * 100:.1f}% of actual '{pos_label}' cases "
            "and ranks higher-risk records reliably for review."
        )
    else:
        tier = "fair"
        quality_label = "Performing reasonably"
        headline = "Performing reasonably — best suited for directional prioritization"
        quality_summary = (
            f"{acc_pct_str} test accuracy — {correct_test_count:,} of {total_test:,} holdout records correctly classified "
            f"(baseline: {majority_baseline_test * 100:.1f}%). Use risk rankings to prioritize human review rather than automated decisions."
        )

    if tier == "weak":
        key_patterns_summary = (
            f"LiftLab flagged {predicted_pos:,} records as higher risk, though no single feature strongly separates '{pos_label}' from '{neg_label}'. "
            "Confirm that the intended outcome column was selected and key predictive features were not excluded."
        )
        recommended_actions = [
            f"Verify that '{target_column}' is the intended outcome column before taking action.",
            "Include richer customer history or engagement signals before acting on automated risk flags.",
        ]
    else:
        lead_high = higher_risk_factors[0]["pattern"] if higher_risk_factors else "top risk drivers"
        lead_low = lower_risk_factors[0]["pattern"] if lower_risk_factors else "lower-risk segments"
        key_patterns_summary = (
            f"LiftLab identified {predicted_pos:,} records ({predicted_pos_pct}%) that may be at higher risk of '{pos_label}'. "
            f"Records with {lead_high} appear more often in the higher-risk group, while {lead_low} tends to appear more often "
            "among lower-risk records. These reflect statistical associations, not proven causal effects."
        )
        actions: list[str] = [
            f"Prioritize outreach or review for the {predicted_pos:,} records flagged as likely '{pos_label}', starting with High Risk cases.",
        ]
        seen_actions: set[str] = set()
        for factor in (higher_risk_factors + lower_risk_factors)[:4]:
            act = _build_action_for_factor(
                factor["column"], factor["direction"], target_column, pos_label
            )
            if act not in seen_actions:
                seen_actions.add(act)
                actions.append(act)
        recommended_actions = actions[:4]

    return {
        "prediction_overview": prediction_overview,
        "discoveries": {
            "higher_risk_factors": higher_risk_factors,
            "lower_risk_factors": lower_risk_factors,
            "key_patterns_summary": key_patterns_summary,
        },
        "recommended_actions": recommended_actions,
        "model_quality": {
            "tier": tier,
            "quality_label": quality_label,
            "headline": headline,
            "summary": quality_summary,
            "correct_predictions": correct_test_count,
            "total_evaluated": int(total_test),
            "approx_correct_per_100": approx_correct,
            "approx_baseline_per_100": approx_base,
            "majority_class_baseline_accuracy": round(majority_baseline_test, 4),
            "test_accuracy": acc,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
        },
    }


def classify_risk_level(probability: float, threshold: float) -> str:
    """Derive consistent High / Medium / Low risk tiers from predicted probability and model threshold."""
    high_cutoff = max(threshold, min(0.75, round(threshold + 0.15, 2)))
    med_cutoff = max(0.10, round(threshold * 0.70, 2))
    if probability >= high_cutoff:
        return "High"
    if probability >= med_cutoff:
        return "Medium"
    return "Low"


def _row_action_hint(
    risk_level: str,
    row_values: dict[str, Any],
    higher_risk_cols: list[str],
) -> str:
    """Generate a concise, consistent recommended action grounded in risk tier and row drivers."""
    if risk_level == "Low":
        return "No immediate action"

    driver_note = ""
    for col in higher_risk_cols:
        if col not in row_values:
            continue
        low = col.lower()
        val = row_values[col]
        if val is None or str(val).strip() == "":
            continue
        if ("ticket" in low or "support" in low) and isinstance(val, (int, float)) and val > 0:
            driver_note = " — review support history"
            break
        if ("login" in low or "inactiv" in low) and isinstance(val, (int, float)) and val > 14:
            driver_note = " — re-engage inactive account"
            break
        if "contract" in low or "plan" in low:
            driver_note = f" — review {val} plan"
            break

    if risk_level == "High":
        return f"Contact customer{driver_note}"
    return f"Monitor engagement{driver_note}"


def build_attention_records(
    X_split: pd.DataFrame,
    probabilities: np.ndarray,
    preds: np.ndarray,
    record_ids: pd.Series,
    threshold: float,
    target_mapping: dict[str, Any],
    higher_risk_factors: list[dict[str, Any]],
    display_columns: list[str],
    max_records: int = 200,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build sorted record-level attention list and aggregate risk tier counts without inventing rows."""
    higher_cols = [str(f.get("column", "")) for f in higher_risk_factors if f.get("column")]
    cols_to_include = [c for c in display_columns if c in X_split.columns][:6]

    records: list[dict[str, Any]] = []
    tier_counts = {"High": 0, "Medium": 0, "Low": 0}

    for idx in range(len(X_split)):
        prob = float(probabilities[idx])
        cls_int = int(preds[idx])
        risk = classify_risk_level(prob, threshold)
        tier_counts[risk] += 1

        row_series = X_split.iloc[idx]
        attrs: dict[str, Any] = {}
        for col in cols_to_include:
            val = row_series[col]
            if pd.isna(val):
                attrs[col] = None
            elif hasattr(val, "item"):
                attrs[col] = val.item()
            else:
                attrs[col] = val

        records.append({
            "row_index": idx,
            "record_id": str(record_ids.iloc[idx]),
            "probability": round(prob, 4),
            "predicted_class": cls_int,
            "predicted_label": str(target_mapping.get(str(cls_int), str(cls_int))),
            "risk_level": risk,
            "what_to_do": _row_action_hint(risk, attrs, higher_cols),
            "attributes": attrs,
        })

    records.sort(key=lambda r: r["probability"], reverse=True)
    return records[:max_records], tier_counts

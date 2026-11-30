from typing import Any, Optional

import pandas as pd

from app.config import get_settings
from app.core.errors import ValidationError
from app.core.memory import heavy_work
from app.db.models import MLModel
from app.engines.ml.insights import _row_action_hint, classify_risk_level
from app.engines.ml.preparation import MISSING_STRING_TOKENS, normalize_feature_types
from app.schemas.ml import MLPredictResponse, PredictionRowResult


@heavy_work
def predict_with_saved_model(
    model_row: MLModel,
    bundle: dict[str, Any],
    df_input: pd.DataFrame,
    threshold_override: Optional[float] = None,
    allow_extra_columns: bool = True,
) -> MLPredictResponse:
    """Validate incoming features and score with the fitted preprocessing+model pipeline."""
    max_rows = get_settings().ml_max_prediction_rows
    if 0 < max_rows < len(df_input):
        raise ValidationError(
            message=(
                f"This server scores up to {max_rows:,} rows at a time; the file has "
                f"{len(df_input):,}. Split it into smaller files."
            ),
            module="ml",
            code="TOO_MANY_PREDICTION_ROWS",
            details={"max_rows": max_rows, "rows": int(len(df_input))},
        )

    if df_input.empty:
        raise ValidationError(
            message="Prediction input contains no rows.",
            module="ml",
            code="EMPTY_PREDICTION_INPUT",
        )

    expected_cols: list[str] = list(model_row.feature_schema.get("feature_columns", []))
    numeric_cols: list[str] = list(model_row.feature_schema.get("numeric_features", []))
    categorical_cols: list[str] = list(model_row.feature_schema.get("categorical_features", []))

    incoming_cols = [str(c).strip() for c in df_input.columns]
    df_work = df_input.copy()
    df_work.columns = incoming_cols

    missing_cols = [c for c in expected_cols if c not in df_work.columns]
    if missing_cols:
        raise ValidationError(
            message=f"Prediction input is missing required feature column(s): {', '.join(missing_cols)}",
            module="ml",
            code="MISSING_PREDICTION_COLUMNS",
            details={
                "missing_columns": missing_cols,
                "expected_columns": expected_cols,
            },
        )

    extra_cols = [c for c in incoming_cols if c not in expected_cols]
    if extra_cols and not allow_extra_columns:
        raise ValidationError(
            message=f"Prediction input contains unexpected extra column(s): {', '.join(extra_cols)}",
            module="ml",
            code="EXTRA_PREDICTION_COLUMNS",
            details={
                "extra_columns": extra_cols,
                "expected_columns": expected_cols,
            },
        )

    # Preserve exact feature ordering expected by fitted pipeline
    X_aligned = df_work[expected_cols].copy()

    # Reject non-numeric strings in columns trained as numeric (while allowing standard missing tokens)
    for col in numeric_cols:
        raw_series = X_aligned[col]
        stripped = raw_series.astype(str).str.strip()
        non_null_mask = raw_series.notna() & (~stripped.isin(MISSING_STRING_TOKENS))
        coerced = pd.to_numeric(raw_series, errors="coerce")
        bad_mask = non_null_mask & coerced.isna()
        if bad_mask.any():
            bad_examples = raw_series.loc[bad_mask].head(3).tolist()
            raise ValidationError(
                message=f"Numeric feature '{col}' received non-numeric value(s): {bad_examples}",
                module="ml",
                code="INVALID_FEATURE_DTYPE",
                details={"column": col, "invalid_examples": bad_examples},
            )

    X_ready = normalize_feature_types(X_aligned, numeric_cols, categorical_cols)

    pipeline = bundle["pipeline"]
    probabilities = pipeline.predict_proba(X_ready)[:, 1]
    threshold = float(threshold_override if threshold_override is not None else model_row.threshold)
    predicted_classes = (probabilities >= threshold).astype(int)

    target_map = model_row.target_mapping or {"0": "0", "1": "1"}
    schema = model_row.feature_schema or {}
    id_col = schema.get("identifier_column") or next(
        (d.get("column") for d in (schema.get("dropped_columns") or []) if d.get("reason") == "detected_identifier"),
        None,
    )
    higher_risk_cols: list[str] = list(schema.get("higher_risk_columns") or [])
    display_cols = expected_cols[:6]

    predictions: list[PredictionRowResult] = []
    risk_tier_counts = {"High": 0, "Medium": 0, "Low": 0}
    for idx, (prob, cls) in enumerate(zip(probabilities, predicted_classes)):
        prob_f = float(prob)
        cls_int = int(cls)
        risk = classify_risk_level(prob_f, threshold)
        risk_tier_counts[risk] += 1

        if id_col and id_col in df_work.columns:
            raw_id = df_work[id_col].iloc[idx]
            rec_id = str(raw_id).strip() if pd.notna(raw_id) and str(raw_id).strip() else f"Record #{idx + 1}"
        else:
            rec_id = f"Record #{idx + 1}"

        attrs: dict[str, Any] = {}
        row_series = X_aligned.iloc[idx]
        for col in display_cols:
            val = row_series[col]
            if pd.isna(val):
                attrs[col] = None
            elif hasattr(val, "item"):
                attrs[col] = val.item()
            else:
                attrs[col] = val

        predictions.append(
            PredictionRowResult(
                row_index=idx,
                record_id=rec_id,
                probability=round(prob_f, 6),
                predicted_class=cls_int,
                predicted_label=str(target_map.get(str(cls_int), str(cls_int))),
                risk_level=risk,
                what_to_do=_row_action_hint(risk, attrs, higher_risk_cols),
                attributes=attrs,
            )
        )

    positive_predictions = int(sum(p.predicted_class for p in predictions))
    total_rows = len(predictions)
    warnings: list[str] = []
    if extra_cols:
        warnings.append(
            f"Ignored {len(extra_cols)} extra column(s) not used during training: {', '.join(extra_cols)}"
        )

    return MLPredictResponse(
        model_id=model_row.id,
        model_name=model_row.model_name,
        model_version=model_row.model_version,
        threshold_used=round(threshold, 4),
        total_rows=total_rows,
        positive_predictions=positive_predictions,
        positive_rate=round(positive_predictions / total_rows, 4) if total_rows else 0.0,
        risk_tier_counts=risk_tier_counts,
        ignored_extra_columns=extra_cols,
        warnings=warnings,
        predictions=predictions,
    )

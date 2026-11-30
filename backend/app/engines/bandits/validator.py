import pandas as pd

from app.core.errors import ValidationError


def validate_bandit_dataset(
    df: pd.DataFrame,
    arm_column: str,
    reward_column: str,
) -> pd.DataFrame:
    """Validate observed bandit reward logs (binary rewards, >=2 arms, no nulls)."""
    if df.empty or len(df) < 4:
        raise ValidationError(
            message="Bandit dataset must contain at least 4 logged observations.",
            module="bandits",
            code="INSUFFICIENT_OBSERVATIONS",
        )

    missing = [c for c in (arm_column, reward_column) if c not in df.columns]
    if missing:
        raise ValidationError(
            message=f"Missing required column(s): {', '.join(missing)}",
            module="bandits",
            code="MISSING_REQUIRED_COLUMNS",
            details={"missing_columns": missing, "available_columns": df.columns.tolist()},
        )

    null_cols = [c for c in (arm_column, reward_column) if df[c].isna().any()]
    if null_cols:
        raise ValidationError(
            message=f"Missing values detected in column(s): {', '.join(null_cols)}",
            module="bandits",
            code="MISSING_VALUES",
        )

    work = df.copy()
    work[arm_column] = work[arm_column].astype(str).str.strip()
    if work[arm_column].nunique() < 2:
        raise ValidationError(
            message="Bandit dataset must contain at least 2 distinct arms.",
            module="bandits",
            code="INSUFFICIENT_ARMS",
        )

    if pd.api.types.is_bool_dtype(work[reward_column]):
        work[reward_column] = work[reward_column].astype(int)
    else:
        num = pd.to_numeric(work[reward_column], errors="coerce")
        if num.isna().any() or not set(num.unique().tolist()).issubset({0, 1, 0.0, 1.0}):
            raise ValidationError(
                message="Reward column must contain only binary conversion values (0 or 1).",
                module="bandits",
                code="INVALID_REWARD_VALUES",
            )
        work[reward_column] = num.astype(int)

    return work

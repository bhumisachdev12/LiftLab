from dataclasses import dataclass
import importlib.util
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

from app.config import get_settings
from app.engines.ml.preparation import PreparedMLData
from app.schemas.job import TrainingMode
from app.schemas.ml import ModelPreference

HAS_LIGHTGBM = importlib.util.find_spec("lightgbm") is not None
HAS_CATBOOST = importlib.util.find_spec("catboost") is not None


@dataclass
class DatasetAssessment:
    n_rows: int
    n_features: int
    numeric_count: int
    categorical_count: int
    missing_cell_pct: float
    duplicate_feature_rows: int
    high_cardinality_categoricals: list[str]
    skewed_numeric_columns: list[str]
    imbalance_ratio: float
    imbalance_severity: str
    max_mutual_information: float
    max_univariate_roc_auc: float
    suitability_tier: str
    suitability_summary: str
    suitability_warnings: list[str]
    selected_candidates: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_features": self.n_features,
            "numeric_count": self.numeric_count,
            "categorical_count": self.categorical_count,
            "missing_cell_pct": self.missing_cell_pct,
            "duplicate_feature_rows": self.duplicate_feature_rows,
            "high_cardinality_categoricals": self.high_cardinality_categoricals,
            "skewed_numeric_columns": self.skewed_numeric_columns,
            "imbalance_ratio": self.imbalance_ratio,
            "imbalance_severity": self.imbalance_severity,
            "max_mutual_information": self.max_mutual_information,
            "max_univariate_roc_auc": self.max_univariate_roc_auc,
            "suitability_tier": self.suitability_tier,
            "suitability_summary": self.suitability_summary,
            "suitability_warnings": self.suitability_warnings,
            "selected_candidates": self.selected_candidates,
        }


def assess_dataset_for_training(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    prepared: PreparedMLData,
    training_mode: TrainingMode,
    model_preference: ModelPreference,
) -> DatasetAssessment:
    """Inspect training split & schema characteristics without touching validation or test data."""
    n_rows = int(len(prepared.X))
    n_features = int(len(prepared.feature_columns))
    missing_cell_pct = round(float(X_train.isna().mean().mean() * 100.0), 2) if not X_train.empty else 0.0
    dup_feature_rows = int(prepared.X.duplicated().sum())

    high_card_cats = [
        c
        for c in prepared.categorical_features
        if int(X_train[c].nunique(dropna=True)) >= 12
    ]

    skewed_nums: list[str] = []
    for c in prepared.numeric_features:
        s = pd.to_numeric(X_train[c], errors="coerce").dropna()
        if len(s) >= 20 and s.nunique() > 5 and abs(float(s.skew())) >= 0.9:
            skewed_nums.append(c)

    pos_cnt = int((y_train == 1).sum())
    neg_cnt = int((y_train == 0).sum())
    minority_cnt = max(min(pos_cnt, neg_cnt), 1)
    imbalance_ratio = round(max(pos_cnt, neg_cnt) / minority_cnt, 2)
    if imbalance_ratio >= 4.0:
        imbalance_severity = "severe"
    elif imbalance_ratio >= 2.0:
        imbalance_severity = "moderate"
    else:
        imbalance_severity = "balanced"

    # Training-only univariate signal inspection (never touches val or test)
    max_mi = 0.0
    max_auc = 0.5
    if not X_train.empty and len(np.unique(y_train)) == 2:
        for c in prepared.numeric_features:
            s = pd.to_numeric(X_train[c], errors="coerce")
            valid = s.notna()
            if int(valid.sum()) >= 20 and s.loc[valid].nunique() >= 2:
                vals = s.loc[valid].to_numpy(dtype=float).reshape(-1, 1)
                yt = y_train.loc[valid].to_numpy(dtype=int)
                if len(np.unique(yt)) == 2:
                    mi_val = float(mutual_info_classif(vals, yt, random_state=42)[0])
                    auc_raw = float(roc_auc_score(yt, vals[:, 0]))
                    auc_sym = max(auc_raw, 1.0 - auc_raw)
                    max_mi = max(max_mi, mi_val)
                    max_auc = max(max_auc, auc_sym)
        for c in prepared.categorical_features:
            codes, _ = pd.factorize(X_train[c].fillna("__MISSING__").astype(str))
            if len(np.unique(codes)) >= 2:
                mi_val = float(
                    mutual_info_classif(
                        codes.reshape(-1, 1),
                        y_train.to_numpy(dtype=int),
                        discrete_features=True,
                        random_state=42,
                    )[0]
                )
                max_mi = max(max_mi, mi_val)

    max_mi = round(max_mi, 4)
    max_auc = round(max_auc, 4)

    suitability_warnings: list[str] = []
    if dup_feature_rows > 0:
        suitability_warnings.append(
            f"Found {dup_feature_rows} duplicate feature record(s); conflicting outcomes for identical feature profiles constrain achievable accuracy."
        )
    if imbalance_severity in {"moderate", "severe"}:
        suitability_warnings.append(
            f"Class imbalance ({imbalance_ratio}:1) means raw accuracy alone can be misleading; LiftLab reports ROC-AUC, PR-AUC, F1, Precision, Recall, and majority-class baseline."
        )

    if max_mi >= 0.08 or max_auc >= 0.72:
        suitability_tier = "high"
        suitability_summary = (
            f"Dataset has usable predictive signal (top feature MI={max_mi:.3f}, univariate ROC-AUC={max_auc:.3f}). "
            "Ensemble and regularized models are well suited."
        )
    elif max_mi >= 0.03 or max_auc >= 0.60:
        suitability_tier = "moderate"
        suitability_summary = (
            f"Dataset shows moderate predictive signal (top feature MI={max_mi:.3f}, univariate ROC-AUC={max_auc:.3f}); "
            "stochastic outcome overlap may cap raw classification accuracy below 90% even with optimal models."
        )
    else:
        suitability_tier = "limited"
        suitability_summary = (
            f"Weak univariate feature signal detected in training data (top feature MI={max_mi:.3f}, ROC-AUC={max_auc:.3f}). "
            "High accuracy may not be achievable unless stronger multivariate interactions or missing predictive columns exist."
        )
        suitability_warnings.append(suitability_summary)

    candidates = select_candidate_models(
        n_rows=n_rows,
        n_features=n_features,
        has_high_cardinality=bool(high_card_cats),
        training_mode=training_mode,
        model_preference=model_preference,
    )

    return DatasetAssessment(
        n_rows=n_rows,
        n_features=n_features,
        numeric_count=len(prepared.numeric_features),
        categorical_count=len(prepared.categorical_features),
        missing_cell_pct=missing_cell_pct,
        duplicate_feature_rows=dup_feature_rows,
        high_cardinality_categoricals=high_card_cats,
        skewed_numeric_columns=skewed_nums,
        imbalance_ratio=imbalance_ratio,
        imbalance_severity=imbalance_severity,
        max_mutual_information=max_mi,
        max_univariate_roc_auc=max_auc,
        suitability_tier=suitability_tier,
        suitability_summary=suitability_summary,
        suitability_warnings=suitability_warnings,
        selected_candidates=candidates,
    )


def select_candidate_models(
    n_rows: int,
    n_features: int,
    has_high_cardinality: bool,
    training_mode: TrainingMode,
    model_preference: ModelPreference,
) -> list[str]:
    """Select an appropriate, dataset-aware set of candidate model algorithms."""
    if model_preference == ModelPreference.LOGISTIC_REGRESSION:
        return ["logistic_regression"]
    if model_preference == ModelPreference.XGBOOST:
        return ["xgboost"]
    if model_preference == ModelPreference.RANDOM_FOREST:
        return ["random_forest"]
    if model_preference == ModelPreference.EXTRA_TREES:
        return ["extra_trees"]
    if model_preference == ModelPreference.HIST_GRADIENT_BOOSTING:
        return ["hist_gradient_boosting"]
    if model_preference == ModelPreference.LIGHTGBM and HAS_LIGHTGBM:
        return ["lightgbm"]
    if model_preference == ModelPreference.CATBOOST and HAS_CATBOOST:
        return ["catboost"]

    if get_settings().ml_lean_models:
        # Small servers: fast, compact models only (others remain available by explicit choice)
        lean = ["logistic_regression", "xgboost"]
        if n_rows >= 250:
            lean.append("hist_gradient_boosting")
            if HAS_LIGHTGBM:
                lean.append("lightgbm")
        else:
            lean.append("random_forest")
        return lean

    # Intelligent dataset-aware portfolio selection (never blindly identical everywhere)
    candidates = ["logistic_regression"]
    if n_rows < 250:
        # Small sample datasets: keep regularized linear + low-variance bagging + shallow XGBoost
        candidates.extend(["random_forest", "extra_trees", "xgboost"])
        if HAS_CATBOOST:
            candidates.append("catboost")
    elif n_rows <= 2500:
        candidates.extend(["random_forest", "extra_trees", "hist_gradient_boosting", "xgboost"])
        if HAS_LIGHTGBM:
            candidates.append("lightgbm")
        if HAS_CATBOOST:
            candidates.append("catboost")
    else:
        # Larger tabular datasets benefit strongly from LightGBM / CatBoost / HistGB / XGBoost + RF linear diversity
        candidates.extend(["hist_gradient_boosting", "xgboost", "random_forest"])
        if HAS_LIGHTGBM:
            candidates.append("lightgbm")
        if HAS_CATBOOST:
            candidates.append("catboost")
        if training_mode == TrainingMode.FULL or has_high_cardinality or n_features >= 12:
            candidates.append("extra_trees")
    return candidates

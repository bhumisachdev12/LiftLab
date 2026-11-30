from dataclasses import dataclass
import time
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import VarianceThreshold
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from app.core.memory import release_memory
from app.engines.ml.dataset_intelligence import (
    HAS_CATBOOST,
    HAS_LIGHTGBM,
    DatasetAssessment,
    assess_dataset_for_training,
)
from app.engines.ml.feature_engineering import TabularFeatureEngineer, build_column_preprocessor
from app.engines.ml.insights import build_attention_records, build_business_insights
from app.engines.ml.preparation import PreparedMLData
from app.schemas.job import TrainingMode
from app.schemas.ml import ModelPreference

ProgressCallback = Optional[Callable[[int, str], None]]

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "extra_trees": "Extra Trees",
    "hist_gradient_boosting": "HistGradientBoosting",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "xgboost": "Tuned XGBoost",
    "ensemble": "Soft Voting Ensemble",
}

XGB_PARAM_GRID = {
    "classifier__n_estimators": [100, 150, 250, 350],
    "classifier__max_depth": [2, 3, 4, 5],
    "classifier__learning_rate": [0.03, 0.05, 0.08, 0.1],
    "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
    "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "classifier__min_child_weight": [1, 3, 5, 7],
    "classifier__gamma": [0, 0.1, 0.3],
    "classifier__reg_alpha": [0.0, 0.1, 0.5, 1.0],
    "classifier__reg_lambda": [1.0, 2.0, 5.0],
}


@dataclass
class MLTrainingArtifacts:
    result_json: dict[str, Any]
    selected_model_name: str
    selected_threshold: float
    model_bundle: dict[str, Any]
    feature_schema: dict[str, Any]
    target_mapping: dict[str, Any]
    training_config: dict[str, Any]
    evaluation_metrics: dict[str, Any]


def find_best_f1_threshold(
    y_true: pd.Series, probabilities: np.ndarray
) -> tuple[float, list[dict[str, float]]]:
    """
    Sweep validation thresholds [0.05..0.95] strictly on validation probabilities to
    maximize F1 (with accuracy fallback), guarded against dropping far below majority baseline.
    When multiple thresholds tie on (f1, accuracy), deterministically prefer the threshold
    closest to 0.50 (then lower threshold only if equidistant from 0.50).
    """
    thresholds = np.arange(0.05, 0.96, 0.01)
    rows: list[dict[str, float]] = []

    y_arr = np.asarray(y_true)
    pos_rate = float(np.mean(y_arr)) if len(y_arr) else 0.0
    majority_acc = max(pos_rate, 1.0 - pos_rate)
    min_guarded_acc = majority_acc - 0.05

    guarded_best_key = (-1.0, -1.0, -1.0)
    guarded_best_threshold: Optional[float] = None
    fallback_best_key = (-1.0, -1.0)
    fallback_threshold = 0.50

    for threshold in thresholds:
        thr_val = round(float(threshold), 2)
        preds = (probabilities >= thr_val).astype(int)
        pos_preds = int(preds.sum())
        p = float(precision_score(y_arr, preds, zero_division=0))
        r = float(recall_score(y_arr, preds, zero_division=0))
        f1 = float(f1_score(y_arr, preds, zero_division=0))
        acc = float(accuracy_score(y_arr, preds))
        rows.append(
            {
                "threshold": thr_val,
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(f1, 4),
                "accuracy": round(acc, 4),
            }
        )
        # Tie-breaker: prefer threshold closest to 0.50 when (f1, accuracy) are identical
        dist_from_half = -round(abs(thr_val - 0.50), 6)
        if pos_preds > 0 and acc >= min_guarded_acc:
            key = (round(f1, 10), round(acc, 10), dist_from_half)
            if key > guarded_best_key:
                guarded_best_key = key
                guarded_best_threshold = thr_val
        if pos_preds > 0:
            balanced_score = round(0.5 * f1 + 0.5 * acc, 10)
            fb_key = (balanced_score, dist_from_half)
            if fb_key > fallback_best_key:
                fallback_best_key = fb_key
                fallback_threshold = thr_val

    chosen = guarded_best_threshold if guarded_best_threshold is not None else fallback_threshold
    return round(chosen, 2), rows


def _safe_roc_auc(y_true: np.ndarray, probs: np.ndarray) -> Optional[float]:
    if len(np.unique(y_true)) < 2:
        return None
    return round(float(roc_auc_score(y_true, probs)), 4)


def _safe_pr_auc(y_true: np.ndarray, probs: np.ndarray) -> Optional[float]:
    if len(np.unique(y_true)) < 2:
        return None
    return round(float(average_precision_score(y_true, probs)), 4)


def _sample_curve_points(x: np.ndarray, y: np.ndarray, max_points: int = 35) -> list[dict[str, float]]:
    if len(x) <= max_points:
        indices = np.arange(len(x))
    else:
        indices = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [
        {"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)}
        for i in indices
    ]


def evaluate_binary_classifier(
    model: Any,
    X_split: pd.DataFrame,
    y_split: pd.Series,
    threshold: float,
    target_mapping: dict[str, Any],
) -> dict[str, Any]:
    probs = model.predict_proba(X_split)[:, 1]
    preds = (probs >= threshold).astype(int)
    y_arr = np.asarray(y_split)

    cm = confusion_matrix(y_arr, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    report_dict = classification_report(
        y_arr,
        preds,
        labels=[0, 1],
        target_names=[str(target_mapping["0"]), str(target_mapping["1"])],
        output_dict=True,
        zero_division=0,
    )

    roc_pts: list[dict[str, float]] = []
    pr_pts: list[dict[str, float]] = []
    if len(np.unique(y_arr)) == 2:
        fpr, tpr, _ = roc_curve(y_arr, probs)
        roc_pts = _sample_curve_points(fpr, tpr)
        prec_curve, rec_curve, _ = precision_recall_curve(y_arr, probs)
        pr_pts = _sample_curve_points(rec_curve, prec_curve)

    return {
        "metrics": {
            "accuracy": round(float(accuracy_score(y_arr, preds)), 4),
            "precision": round(float(precision_score(y_arr, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_arr, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_arr, preds, zero_division=0)), 4),
            "roc_auc": _safe_roc_auc(y_arr, probs),
            "pr_auc": _safe_pr_auc(y_arr, probs),
            "brier_score": round(float(brier_score_loss(y_arr, probs)), 4),
        },
        "confusion_matrix": {
            "labels": [str(target_mapping["0"]), str(target_mapping["1"])],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "classification_report": report_dict,
        "roc_curve": roc_pts,
        "pr_curve": pr_pts,
    }


def _maybe_calibrate_pipeline(
    fitted_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cv: StratifiedKFold,
) -> tuple[Any, bool, float, float]:
    """Fit Platt calibration via training CV; adopt only when Val Brier improves without hurting PR-AUC."""
    if len(np.unique(y_val)) < 2:
        return fitted_pipeline, False, 0.0, 0.0
    uncal_val_probs = fitted_pipeline.predict_proba(X_val)[:, 1]
    uncal_brier = round(float(brier_score_loss(y_val, uncal_val_probs)), 4)
    uncal_pr_auc = float(average_precision_score(y_val, uncal_val_probs))
    try:
        calibrated = CalibratedClassifierCV(
            estimator=clone(fitted_pipeline),
            method="sigmoid",
            cv=cv,
        )
        calibrated.fit(X_train, y_train)
        cal_val_probs = calibrated.predict_proba(X_val)[:, 1]
        cal_brier = round(float(brier_score_loss(y_val, cal_val_probs)), 4)
        cal_pr_auc = float(average_precision_score(y_val, cal_val_probs))
    except Exception:
        return fitted_pipeline, False, uncal_brier, uncal_brier

    if cal_brier <= uncal_brier - 1e-4 and cal_pr_auc >= uncal_pr_auc - 0.005:
        return calibrated, True, uncal_brier, cal_brier
    return fitted_pipeline, False, uncal_brier, uncal_brier


def _extract_feature_importance(
    model: Pipeline,
    model_key: str,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Extract normalized feature importances directly or via validation permutation importance."""
    clf = model.named_steps.get("classifier") if isinstance(model, Pipeline) else None
    pre = model.named_steps.get("preprocessor") if isinstance(model, Pipeline) else None
    var = model.named_steps.get("variance") if isinstance(model, Pipeline) else None

    if pre is not None and clf is not None:
        names = pre.get_feature_names_out()
        if var is not None and hasattr(var, "get_support"):
            support = var.get_support()
            if len(support) == len(names):
                names = names[support]

        scores: Optional[np.ndarray] = None
        if model_key == "logistic_regression" and hasattr(clf, "coef_"):
            scores = np.abs(clf.coef_[0])
        elif hasattr(clf, "feature_importances_"):
            scores = np.asarray(clf.feature_importances_, dtype=float)

        if scores is not None and len(scores) == len(names):
            total = float(np.sum(scores)) or 1.0
            pairs = sorted(
                [
                    {
                        "feature": str(name),
                        "importance": round(float(score), 4),
                        "normalized_importance": round(float(score / total), 4),
                    }
                    for name, score in zip(names, scores)
                ],
                key=lambda x: x["normalized_importance"],
                reverse=True,
            )
            return pairs[:20]

    # Model-agnostic fallback using validation split only (never touches test data)
    if X_val is not None and y_val is not None and len(np.unique(y_val)) == 2:
        X_sub = X_val.iloc[: min(len(X_val), 600)]
        y_sub = y_val.iloc[: min(len(y_val), 600)]
        perm = permutation_importance(
            model,
            X_sub,
            y_sub,
            n_repeats=5,
            scoring="average_precision",
            random_state=random_state,
            n_jobs=1,
        )
        raw_scores = np.maximum(perm.importances_mean, 0.0)
        total = float(np.sum(raw_scores)) or 1.0
        pairs = sorted(
            [
                {
                    "feature": str(col),
                    "importance": round(float(score), 4),
                    "normalized_importance": round(float(score / total), 4),
                }
                for col, score in zip(X_sub.columns, raw_scores)
            ],
            key=lambda x: x["normalized_importance"],
            reverse=True,
        )
        return pairs[:20]

    return []


def _select_feature_engineering_mode(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    prepared: PreparedMLData,
    assessment: DatasetAssessment,
    cv: StratifiedKFold,
    random_state: int,
) -> dict[str, Any]:
    """Compare clean basic features vs freq+interactions inside training CV only; never over-engineer."""
    can_enrich = len(prepared.numeric_features) >= 2 or len(assessment.high_cardinality_categoricals) >= 1
    if not can_enrich:
        return {
            "mode": "clean_basic",
            "add_freq_encoding": False,
            "add_interactions": False,
            "basic_cv_pr_auc": None,
            "enriched_cv_pr_auc": None,
            "reason": "Insufficient numeric pairs or medium/high-cardinality categoricals for enrichment.",
        }

    def _probe_score(add_freq: bool, add_int: bool) -> float:
        fe = TabularFeatureEngineer(
            numeric_features=prepared.numeric_features,
            categorical_features=prepared.categorical_features,
            add_freq_encoding=add_freq,
            add_interactions=add_int,
            max_interactions=3,
            winsorize=True,
        )
        lr_probe = Pipeline([
            ("fe", clone(fe)),
            ("preprocessor", build_column_preprocessor(scale_numeric=True, transform_skew=True)),
            ("variance", VarianceThreshold()),
            ("classifier", LogisticRegression(C=0.5, max_iter=1500, random_state=random_state)),
        ])
        xgb_probe = Pipeline([
            ("fe", clone(fe)),
            ("preprocessor", build_column_preprocessor(scale_numeric=False, transform_skew=False)),
            ("variance", VarianceThreshold()),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=120,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=2.0,
                    eval_metric="logloss",
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ])
        lr_cv = cross_validate(lr_probe, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=1)
        xgb_cv = cross_validate(xgb_probe, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=1)
        return float((np.mean(lr_cv["test_score"]) + np.mean(xgb_cv["test_score"])) / 2.0)

    basic_score = _probe_score(add_freq=False, add_int=False)
    candidates_fe = [
        ("clean_basic", False, False, basic_score),
    ]
    if len(assessment.high_cardinality_categoricals) >= 1 or len(prepared.categorical_features) >= 2:
        freq_score = _probe_score(add_freq=True, add_int=False)
        candidates_fe.append(("frequency_encoded", True, False, freq_score))
    if len(prepared.numeric_features) >= 2:
        enriched_score = _probe_score(add_freq=True, add_int=True)
        candidates_fe.append(("enriched", True, True, enriched_score))

    best_mode, use_freq, use_int, best_score = max(
        candidates_fe,
        key=lambda item: item[3] - (0.0015 if item[0] != "clean_basic" else 0.0),
    )

    return {
        "mode": best_mode,
        "add_freq_encoding": use_freq,
        "add_interactions": use_int,
        "basic_cv_pr_auc": round(basic_score, 4),
        "selected_cv_pr_auc": round(best_score, 4),
        "reason": f"Selected '{best_mode}' preprocessing based on training CV PR-AUC ({best_score:.4f} vs baseline {basic_score:.4f}).",
    }


def _summarize_cv(cv_out: dict[str, np.ndarray], scoring: dict[str, str]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for metric in scoring:
        vals = cv_out[f"test_{metric}"]
        summary[metric] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
        }
    return summary


def _build_candidate_search(
    candidate_key: str,
    prepared: PreparedMLData,
    fe_cfg: dict[str, Any],
    imbalance_ratio: float,
    spw_balanced: float,
    n_train: int,
    training_mode: TrainingMode,
    cv: StratifiedKFold,
    random_state: int,
):
    """Build pipeline and CV search object for a candidate model."""
    is_linear = candidate_key == "logistic_regression"
    fe = TabularFeatureEngineer(
        numeric_features=prepared.numeric_features,
        categorical_features=prepared.categorical_features,
        add_freq_encoding=fe_cfg["add_freq_encoding"],
        add_interactions=fe_cfg["add_interactions"],
        max_interactions=3,
        winsorize=True,
    )
    pre = build_column_preprocessor(
        scale_numeric=is_linear,
        transform_skew=is_linear,
        native_categorical=False,
        max_categories=40,
    )

    cw_options: list[Any] = ["balanced"] if imbalance_ratio >= 4.0 else [None, "balanced"]
    rf_cw_options: list[Any] = ["balanced_subsample"] if imbalance_ratio >= 4.0 else [None, "balanced_subsample"]
    spw_options: list[float] = [spw_balanced] if imbalance_ratio >= 4.0 else [1.0, spw_balanced]

    if candidate_key == "logistic_regression":
        pipe = Pipeline([
            ("fe", fe),
            ("preprocessor", pre),
            ("variance", VarianceThreshold()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=random_state)),
        ])
        c_grid = [0.05, 0.25, 1.0, 4.0] if training_mode == TrainingMode.FAST else [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
        grid = {
            "classifier__C": c_grid,
            "classifier__class_weight": cw_options,
        }
        return GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            scoring="average_precision",
            cv=cv,
            n_jobs=1,
            refit=True,
        )

    if candidate_key == "random_forest":
        pipe = Pipeline([
            ("fe", fe),
            ("preprocessor", pre),
            ("variance", VarianceThreshold()),
            ("classifier", RandomForestClassifier(random_state=random_state, n_jobs=1)),
        ])
        n_iter = 5 if training_mode == TrainingMode.FAST else 14
        grid = {
            "classifier__n_estimators": [150, 250, 350],
            "classifier__max_depth": [5, 8, 12, None],
            "classifier__min_samples_leaf": [2, 4, 8, 14],
            "classifier__max_features": ["sqrt", 0.5, 0.8],
            "classifier__class_weight": rf_cw_options,
        }
        return RandomizedSearchCV(
            estimator=pipe,
            param_distributions=grid,
            n_iter=n_iter,
            scoring="average_precision",
            cv=cv,
            random_state=random_state,
            n_jobs=1,
            refit=True,
        )

    if candidate_key == "extra_trees":
        pipe = Pipeline([
            ("fe", fe),
            ("preprocessor", pre),
            ("variance", VarianceThreshold()),
            ("classifier", ExtraTreesClassifier(random_state=random_state, n_jobs=1)),
        ])
        n_iter = 5 if training_mode == TrainingMode.FAST else 14
        grid = {
            "classifier__n_estimators": [150, 250, 350],
            "classifier__max_depth": [6, 10, 14, None],
            "classifier__min_samples_leaf": [2, 4, 8, 14],
            "classifier__max_features": ["sqrt", 0.5, 0.8],
            "classifier__class_weight": rf_cw_options,
        }
        return RandomizedSearchCV(
            estimator=pipe,
            param_distributions=grid,
            n_iter=n_iter,
            scoring="average_precision",
            cv=cv,
            random_state=random_state,
            n_jobs=1,
            refit=True,
        )

    if candidate_key == "hist_gradient_boosting":
        use_es = n_train >= 200
        pipe = Pipeline([
            ("fe", fe),
            ("preprocessor", pre),
            ("variance", VarianceThreshold()),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    early_stopping=use_es,
                    n_iter_no_change=15,
                    validation_fraction=0.15 if use_es else 0.1,
                    random_state=random_state,
                ),
            ),
        ])
        n_iter = 5 if training_mode == TrainingMode.FAST else 14
        grid = {
            "classifier__max_iter": [150, 250, 350],
            "classifier__learning_rate": [0.03, 0.05, 0.08, 0.1],
            "classifier__max_depth": [3, 4, 6, None],
            "classifier__min_samples_leaf": [10, 20, 35],
            "classifier__l2_regularization": [0.0, 0.5, 2.0, 5.0],
            "classifier__class_weight": cw_options,
        }
        return RandomizedSearchCV(
            estimator=pipe,
            param_distributions=grid,
            n_iter=n_iter,
            scoring="average_precision",
            cv=cv,
            random_state=random_state,
            n_jobs=1,
            refit=True,
        )

    if candidate_key == "lightgbm" and HAS_LIGHTGBM:
        from lightgbm import LGBMClassifier

        pipe = Pipeline([
            ("fe", fe),
            ("preprocessor", pre),
            ("variance", VarianceThreshold()),
            (
                "classifier",
                LGBMClassifier(
                    verbose=-1,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ])
        n_iter = 5 if training_mode == TrainingMode.FAST else 14
        grid = {
            "classifier__n_estimators": [120, 200, 320],
            "classifier__learning_rate": [0.03, 0.05, 0.08],
            "classifier__num_leaves": [15, 31, 47],
            "classifier__max_depth": [3, 5, 7, -1],
            "classifier__min_child_samples": [10, 20, 35],
            "classifier__subsample": [0.8, 1.0],
            "classifier__colsample_bytree": [0.7, 0.9, 1.0],
            "classifier__reg_lambda": [0.5, 2.0, 5.0],
            "classifier__class_weight": cw_options,
        }
        return RandomizedSearchCV(
            estimator=pipe,
            param_distributions=grid,
            n_iter=n_iter,
            scoring="average_precision",
            cv=cv,
            random_state=random_state,
            n_jobs=1,
            refit=True,
        )

    if candidate_key == "catboost" and HAS_CATBOOST:
        from catboost import CatBoostClassifier

        pipe = Pipeline([
            ("fe", fe),
            ("preprocessor", pre),
            ("variance", VarianceThreshold()),
            (
                "classifier",
                CatBoostClassifier(
                    verbose=0,
                    thread_count=1,
                    allow_writing_files=False,
                    random_seed=random_state,
                ),
            ),
        ])
        n_iter = 4 if training_mode == TrainingMode.FAST else 10
        grid = {
            "classifier__iterations": [150, 250],
            "classifier__depth": [3, 4, 6],
            "classifier__learning_rate": [0.03, 0.06, 0.1],
            "classifier__l2_leaf_reg": [1.0, 3.0, 7.0],
            "classifier__scale_pos_weight": spw_options,
        }
        return RandomizedSearchCV(
            estimator=pipe,
            param_distributions=grid,
            n_iter=n_iter,
            scoring="average_precision",
            cv=cv,
            random_state=random_state,
            n_jobs=1,
            refit=True,
        )

    # Default / XGBoost
    pipe = Pipeline([
        ("fe", fe),
        ("preprocessor", pre),
        ("variance", VarianceThreshold()),
        (
            "classifier",
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=1,
            ),
        ),
    ])
    n_iter = 12 if training_mode == TrainingMode.FAST else 24
    grid = {
        **XGB_PARAM_GRID,
        "classifier__scale_pos_weight": spw_options,
    }
    return RandomizedSearchCV(
        estimator=pipe,
        param_distributions=grid,
        n_iter=n_iter,
        scoring="average_precision",
        cv=cv,
        random_state=random_state,
        n_jobs=1,
        refit=True,
    )


def train_and_evaluate_models(
    prepared: PreparedMLData,
    dataset_name: str,
    target_column: str,
    study_design: str,
    training_mode: TrainingMode = TrainingMode.FAST,
    model_preference: ModelPreference = ModelPreference.AUTO,
    custom_threshold: Optional[float] = None,
    random_state: int = 42,
    progress_cb: ProgressCallback = None,
) -> MLTrainingArtifacts:
    def report(pct: int, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, stage)

    total_t0 = time.perf_counter()
    report(10, "splitting_train_val_test")
    X_train, X_temp, y_train, y_temp = train_test_split(
        prepared.X,
        prepared.y,
        test_size=0.30,
        random_state=random_state,
        stratify=prepared.y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=random_state,
        stratify=y_temp,
    )

    cv = StratifiedKFold(
        n_splits=prepared.cv_folds,
        shuffle=True,
        random_state=random_state,
    )
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "accuracy": "accuracy",
    }

    report(18, "assessing_dataset_and_feature_engineering")
    assessment = assess_dataset_for_training(
        X_train=X_train,
        y_train=y_train,
        prepared=prepared,
        training_mode=training_mode,
        model_preference=model_preference,
    )
    fe_cfg = _select_feature_engineering_mode(
        X_train=X_train,
        y_train=y_train,
        prepared=prepared,
        assessment=assessment,
        cv=cv,
        random_state=random_state,
    )

    pos_train = int((y_train == 1).sum())
    neg_train = int((y_train == 0).sum())
    spw_balanced = round(neg_train / max(pos_train, 1), 3)

    candidate_keys = list(assessment.selected_candidates)
    if model_preference == ModelPreference.ENSEMBLE:
        candidate_keys = ["logistic_regression", "hist_gradient_boosting", "xgboost"]

    candidate_records: dict[str, dict[str, Any]] = {}

    def selection_key(key: str) -> tuple[float, float]:
        rec = candidate_records[key]
        return rec["selection_score"], rec["val_eval"]["metrics"]["accuracy"]

    def release_losing_models() -> None:
        """Keep one fitted predictor (the current winner); the rest only need their metrics."""
        keep = model_preference.value
        if keep not in candidate_records:
            keep = max(candidate_records, key=selection_key)
        for key, rec in candidate_records.items():
            rec["base_pipeline"] = clone(rec["base_pipeline"])
            if key != keep:
                rec["predictor"] = None
        release_memory()

    base_count = len(candidate_keys)

    for idx, key in enumerate(candidate_keys):
        pct = 25 + int((idx / max(base_count, 1)) * 50)
        report(pct, f"training_and_tuning_{key}")
        t_start = time.perf_counter()

        search = _build_candidate_search(
            candidate_key=key,
            prepared=prepared,
            fe_cfg=fe_cfg,
            imbalance_ratio=assessment.imbalance_ratio,
            spw_balanced=spw_balanced,
            n_train=len(X_train),
            training_mode=training_mode,
            cv=cv,
            random_state=random_state,
        )
        search.fit(X_train, y_train)
        best_pipe: Pipeline = search.best_estimator_

        cv_raw = cross_validate(
            best_pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )
        cv_summary = _summarize_cv(cv_raw, scoring)

        predictor, calibrated, brier_before, brier_after = _maybe_calibrate_pipeline(
            best_pipe, X_train, y_train, X_val, y_val, cv
        )
        val_probs = predictor.predict_proba(X_val)[:, 1]
        opt_thr, thr_curve = find_best_f1_threshold(y_val, val_probs)
        chosen_thr = round(float(custom_threshold), 2) if custom_threshold is not None else opt_thr

        train_eval = evaluate_binary_classifier(predictor, X_train, y_train, chosen_thr, prepared.target_mapping)
        val_eval = evaluate_binary_classifier(predictor, X_val, y_val, chosen_thr, prepared.target_mapping)
        test_eval = evaluate_binary_classifier(predictor, X_test, y_test, chosen_thr, prepared.target_mapping)

        cv_pr = float(cv_summary["pr_auc"]["mean"])
        cv_roc = float(cv_summary["roc_auc"]["mean"])
        val_pr = float(val_eval["metrics"]["pr_auc"] or 0.0)
        val_roc = float(val_eval["metrics"]["roc_auc"] or 0.5)
        sel_score = round(0.40 * cv_pr + 0.30 * val_pr + 0.15 * cv_roc + 0.15 * val_roc, 4)

        elapsed = round(time.perf_counter() - t_start, 3)
        candidate_records[key] = {
            "model_key": key,
            "model_name": MODEL_DISPLAY_NAMES.get(key, key),
            "base_pipeline": best_pipe,
            "predictor": predictor,
            "calibrated": calibrated,
            "brier_before": brier_before,
            "brier_after": brier_after,
            "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()},
            "cv_summary": cv_summary,
            "threshold": chosen_thr,
            "opt_val_threshold": opt_thr,
            "threshold_curve": thr_curve,
            "train_eval": train_eval,
            "val_eval": val_eval,
            "test_eval": test_eval,
            "selection_score": sel_score,
            "training_time_seconds": elapsed,
            "feature_importances": _extract_feature_importance(
                best_pipe, key, X_val=X_val, y_val=y_val, random_state=random_state
            ),
        }
        del search, best_pipe, predictor
        release_losing_models()

    # Build Soft Voting Ensemble combining top diverse probability-aligned models (avoid nested CV inside CV)
    if len(candidate_records) >= 2 and model_preference in (ModelPreference.AUTO, ModelPreference.ENSEMBLE):
        report(80, "evaluating_soft_voting_ensemble")
        t_ens = time.perf_counter()
        ranked_base = sorted(
            candidate_records.values(),
            key=lambda r: float(r["cv_summary"]["pr_auc"]["mean"]) + float(r["cv_summary"]["roc_auc"]["mean"]),
            reverse=True,
        )[:3]
        ens_estimators = []
        for r in ranked_base:
            member = clone(r["base_pipeline"])
            # Align predicted probability scale across ensemble members when imbalance is not severe
            if assessment.imbalance_ratio < 4.0 and isinstance(member, Pipeline):
                clf = member.named_steps.get("classifier")
                if hasattr(clf, "class_weight") and clf.class_weight is not None:
                    clf.set_params(class_weight=None)
                if hasattr(clf, "scale_pos_weight") and getattr(clf, "scale_pos_weight", 1.0) != 1.0:
                    clf.set_params(scale_pos_weight=1.0)
            ens_estimators.append((r["model_key"], member))
        ens_weights = [
            max(0.1, float(r["cv_summary"]["pr_auc"]["mean"]) + float(r["cv_summary"]["roc_auc"]["mean"]))
            for r in ranked_base
        ]
        voter = VotingClassifier(estimators=ens_estimators, voting="soft", weights=ens_weights)
        cv_raw_ens = cross_validate(voter, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        cv_sum_ens = _summarize_cv(cv_raw_ens, scoring)
        voter.fit(X_train, y_train)

        ens_pred, ens_cal, ens_b0, ens_b1 = _maybe_calibrate_pipeline(
            voter, X_train, y_train, X_val, y_val, cv
        )
        val_probs_ens = ens_pred.predict_proba(X_val)[:, 1]
        opt_thr_ens, thr_curve_ens = find_best_f1_threshold(y_val, val_probs_ens)
        chosen_thr_ens = round(float(custom_threshold), 2) if custom_threshold is not None else opt_thr_ens

        train_eval_ens = evaluate_binary_classifier(ens_pred, X_train, y_train, chosen_thr_ens, prepared.target_mapping)
        val_eval_ens = evaluate_binary_classifier(ens_pred, X_val, y_val, chosen_thr_ens, prepared.target_mapping)
        test_eval_ens = evaluate_binary_classifier(ens_pred, X_test, y_test, chosen_thr_ens, prepared.target_mapping)

        cv_pr_e = float(cv_sum_ens["pr_auc"]["mean"])
        cv_roc_e = float(cv_sum_ens["roc_auc"]["mean"])
        val_pr_e = float(val_eval_ens["metrics"]["pr_auc"] or 0.0)
        val_roc_e = float(val_eval_ens["metrics"]["roc_auc"] or 0.5)
        sel_score_ens = round(0.40 * cv_pr_e + 0.30 * val_pr_e + 0.15 * cv_roc_e + 0.15 * val_roc_e, 4)

        candidate_records["ensemble"] = {
            "model_key": "ensemble",
            "model_name": MODEL_DISPLAY_NAMES["ensemble"],
            "base_pipeline": voter,
            "predictor": ens_pred,
            "calibrated": ens_cal,
            "brier_before": ens_b0,
            "brier_after": ens_b1,
            "best_params": {
                "members": [r["model_key"] for r in ranked_base],
                "weights": [round(w, 4) for w in ens_weights],
            },
            "cv_summary": cv_sum_ens,
            "threshold": chosen_thr_ens,
            "opt_val_threshold": opt_thr_ens,
            "threshold_curve": thr_curve_ens,
            "train_eval": train_eval_ens,
            "val_eval": val_eval_ens,
            "test_eval": test_eval_ens,
            "selection_score": sel_score_ens,
            "training_time_seconds": round(time.perf_counter() - t_ens, 3),
            "feature_importances": _extract_feature_importance(
                ens_pred, "ensemble", X_val=X_val, y_val=y_val, random_state=random_state
            ),
        }

    report(90, "selecting_best_model_and_evaluating_test_set")
    pref_key = model_preference.value
    if pref_key != "auto" and pref_key in candidate_records:
        selected_key = pref_key
    else:
        selected_key = max(candidate_records, key=selection_key)

    winner = candidate_records[selected_key]
    selected_name = winner["model_name"]
    selected_pipeline = winner["predictor"]
    selected_threshold = winner["threshold"]
    selected_eval = winner["test_eval"]
    selected_importances = winner["feature_importances"]
    selected_threshold_curve = winner["threshold_curve"]

    pos_rate_test = float(np.mean(y_test))
    majority_baseline_test = round(max(pos_rate_test, 1.0 - pos_rate_test), 4)

    combined_warnings = list(prepared.warnings)
    for w in assessment.suitability_warnings:
        if w not in combined_warnings:
            combined_warnings.append(w)

    business_insights = build_business_insights(
        X_train=X_train,
        y_train=y_train,
        numeric_features=prepared.numeric_features,
        categorical_features=prepared.categorical_features,
        feature_importances=selected_importances,
        test_eval=selected_eval,
        majority_baseline_test=majority_baseline_test,
        target_column=target_column,
        target_mapping=prepared.target_mapping,
        dataset_name=dataset_name,
    )

    test_probs = selected_pipeline.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= selected_threshold).astype(int)
    ids_test = (
        prepared.record_ids.loc[X_test.index]
        if prepared.record_ids is not None
        else pd.Series([f"Record #{i + 1}" for i in range(len(X_test))], index=X_test.index)
    )
    higher_risk_factors = business_insights["discoveries"]["higher_risk_factors"]
    attention_records, risk_tier_counts = build_attention_records(
        X_split=X_test,
        probabilities=test_probs,
        preds=test_preds,
        record_ids=ids_test,
        threshold=selected_threshold,
        target_mapping=prepared.target_mapping,
        higher_risk_factors=higher_risk_factors,
        display_columns=prepared.feature_columns,
    )

    model_comparison: list[dict[str, Any]] = []
    models_detail_map: dict[str, Any] = {}
    cv_candidates_map: dict[str, Any] = {}
    val_pr_map: dict[str, float] = {}
    selection_scores_map: dict[str, float] = {}
    calibration_map: dict[str, bool] = {}
    opt_thr_map: dict[str, float] = {}

    for key, rec in candidate_records.items():
        map_key = "tuned_xgboost" if key == "xgboost" else key
        cv_acc = rec["cv_summary"]["accuracy"]["mean"]
        cv_roc = rec["cv_summary"]["roc_auc"]["mean"]
        cv_pr = rec["cv_summary"]["pr_auc"]["mean"]
        train_acc = rec["train_eval"]["metrics"]["accuracy"]
        val_acc = rec["val_eval"]["metrics"]["accuracy"]
        val_roc = rec["val_eval"]["metrics"]["roc_auc"]
        val_pr = rec["val_eval"]["metrics"]["pr_auc"]
        test_acc = rec["test_eval"]["metrics"]["accuracy"]
        test_roc = rec["test_eval"]["metrics"]["roc_auc"]

        model_comparison.append({
            "model": rec["model_name"],
            "model_key": key,
            "threshold": rec["threshold"],
            "calibrated": rec["calibrated"],
            "brier_before": rec["brier_before"],
            "brier_after": rec["brier_after"],
            "cv_accuracy": cv_acc,
            "cv_roc_auc": cv_roc,
            "cv_pr_auc": cv_pr,
            "val_accuracy": val_acc,
            "val_roc_auc": val_roc,
            "val_pr_auc": val_pr,
            "train_accuracy": train_acc,
            "generalization_gap_accuracy": round(train_acc - test_acc, 4),
            "val_test_gap_roc_auc": round((val_roc or 0.0) - (test_roc or 0.0), 4),
            "training_time_seconds": rec["training_time_seconds"],
            "selection_score": rec["selection_score"],
            **rec["test_eval"]["metrics"],
        })

        models_detail_map[map_key] = {
            "threshold": rec["threshold"],
            "calibrated": rec["calibrated"],
            "best_params": rec["best_params"],
            "train_metrics": rec["train_eval"]["metrics"],
            "validation_metrics": rec["val_eval"]["metrics"],
            **rec["test_eval"],
            "feature_importances": rec["feature_importances"],
        }
        cv_candidates_map[map_key] = rec["cv_summary"]
        val_pr_map[map_key] = round(float(val_pr or 0.0), 4)
        selection_scores_map[map_key] = rec["selection_score"]
        calibration_map[map_key] = rec["calibrated"]
        opt_thr_map[map_key] = rec["opt_val_threshold"]

    calibration_map["selected_model"] = winner["calibrated"]

    feature_schema = {
        "feature_columns": prepared.feature_columns,
        "numeric_features": prepared.numeric_features,
        "categorical_features": prepared.categorical_features,
        "dropped_columns": prepared.dropped_columns,
        "identifier_column": prepared.identifier_column,
        "higher_risk_columns": [str(f.get("column", "")) for f in higher_risk_factors if f.get("column")],
    }

    training_config = {
        "target_column": target_column,
        "training_mode": training_mode.value,
        "model_preference": model_preference.value,
        "cv_folds": prepared.cv_folds,
        "feature_engineering": fe_cfg["mode"],
        "candidates_evaluated": list(candidate_records.keys()),
        "custom_threshold": custom_threshold,
        "random_state": random_state,
    }

    evaluation_metrics = {
        "selected_model": selected_name,
        "selected_threshold": selected_threshold,
        "calibration_applied": winner["calibrated"],
        "majority_class_baseline_accuracy": majority_baseline_test,
        "test_metrics": selected_eval["metrics"],
        "validation_pr_auc": {
            "logistic_regression": val_pr_map.get("logistic_regression"),
            "xgboost": val_pr_map.get("tuned_xgboost"),
            **val_pr_map,
        },
        "selection_score": selection_scores_map,
    }

    # Backwards-compatible cross_validation summary keys preserved alongside full candidate map
    lr_cv = cv_candidates_map.get("logistic_regression") or next(iter(cv_candidates_map.values()))
    xgb_cv = cv_candidates_map.get("tuned_xgboost") or next(iter(cv_candidates_map.values()))

    result_json = {
        "project": "LiftLab",
        "module": "predictive_ml",
        "dataset": dataset_name,
        "study_design": study_design,
        "task": "Binary Classification",
        "target_column": target_column,
        "target_mapping": prepared.target_mapping,
        "random_state": random_state,
        "training_mode": training_mode.value,
        "total_training_time_seconds": round(time.perf_counter() - total_t0, 3),
        "data": {
            "total_rows": int(len(prepared.X)),
            "total_retained_features": int(len(prepared.feature_columns)),
            "numeric_features": prepared.numeric_features,
            "categorical_features": prepared.categorical_features,
            "dropped_columns": prepared.dropped_columns,
            "training_rows": int(len(X_train)),
            "validation_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "positive_class_percentage": round(float(prepared.y.mean() * 100), 4),
            "majority_class_baseline_accuracy": majority_baseline_test,
        },
        "dataset_assessment": assessment.to_dict(),
        "feature_engineering": fe_cfg,
        "warnings": combined_warnings,
        "leakage_diagnostics": prepared.leakage_diagnostics,
        "confirmed_leakage_columns": prepared.confirmed_leakage_columns,
        "suspicious_leakage_columns": prepared.suspicious_leakage_columns,
        "cross_validation": {
            "cv_folds": prepared.cv_folds,
            "logistic_regression": lr_cv,
            "xgboost_baseline": xgb_cv,
            "xgboost_tuned_cv_pr_auc": xgb_cv["pr_auc"]["mean"],
            "candidates": cv_candidates_map,
        },
        "model_selection": {
            "selected_model": selected_name,
            "selected_model_key": selected_key,
            "selection_criterion": "Composite CV & Validation Multi-Metric Score (40% CV PR-AUC + 30% Val PR-AUC + 15% CV ROC-AUC + 15% Val ROC-AUC)",
            "selection_scores": selection_scores_map,
            "validation_pr_auc": val_pr_map,
            "calibration_applied": calibration_map,
            "best_cv_pr_auc_xgboost": xgb_cv["pr_auc"]["mean"],
            "best_lr_parameters": candidate_records.get("logistic_regression", {}).get("best_params", {}),
            "best_xgb_parameters": candidate_records.get("xgboost", {}).get("best_params", {}),
            "optimal_validation_thresholds": opt_thr_map,
            "selected_threshold": selected_threshold,
            "custom_threshold_applied": custom_threshold is not None,
        },
        "business_insights": business_insights,
        "attention_records": attention_records,
        "risk_tier_counts": risk_tier_counts,
        "model_comparison": model_comparison,
        "models": models_detail_map,
        "selected_model_details": {
            "model": selected_name,
            "threshold": selected_threshold,
            "calibrated": winner["calibrated"],
            **selected_eval,
            "train_metrics": winner["train_eval"]["metrics"],
            "validation_metrics": winner["val_eval"]["metrics"],
            "generalization_gap_accuracy": round(
                winner["train_eval"]["metrics"]["accuracy"] - selected_eval["metrics"]["accuracy"], 4
            ),
            "threshold_curve": selected_threshold_curve[::3],
            "feature_importances": selected_importances,
        },
        "guardrails": {
            "threshold_selected_on_validation": custom_threshold is None,
            "test_set_used_for_threshold_tuning": False,
            "test_set_used_for_hyperparameter_tuning": False,
            "test_set_used_for_feature_engineering": False,
            "test_set_used_for_model_selection": False,
            "preprocessing_fitted_inside_cv_folds": True,
            "causal_effect_claimed": False,
            "dataset_is_observational": study_design == "observational",
        },
    }

    model_bundle = {
        "pipeline": selected_pipeline,
        "model_name": selected_name,
        "model_version": "2.0.0",
        "threshold": selected_threshold,
        "feature_columns": prepared.feature_columns,
        "numeric_features": prepared.numeric_features,
        "categorical_features": prepared.categorical_features,
        "target_mapping": prepared.target_mapping,
    }

    return MLTrainingArtifacts(
        result_json=result_json,
        selected_model_name=selected_name,
        selected_threshold=selected_threshold,
        model_bundle=model_bundle,
        feature_schema=feature_schema,
        target_mapping=prepared.target_mapping,
        training_config=training_config,
        evaluation_metrics=evaluation_metrics,
    )

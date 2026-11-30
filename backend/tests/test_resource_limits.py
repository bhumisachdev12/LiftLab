import numpy as np
import pandas as pd
import pytest

from app.config import get_settings
from app.core.errors import ValidationError
from app.engines.ml.dataset_intelligence import select_candidate_models
from app.engines.ml.preparation import limit_training_rows
from app.engines.ml.predictor import predict_with_saved_model
from app.schemas.job import TrainingMode
from app.schemas.ml import ModelPreference


def _frame(n: int, positives: int) -> pd.DataFrame:
    target = np.array(["no"] * (n - positives) + ["yes"] * positives)
    return pd.DataFrame({"x": range(n), "y": np.random.default_rng(0).permutation(target)})


def test_row_limit_is_stratified_deterministic_and_warns() -> None:
    df = _frame(5000, 1000)
    sampled, warning = limit_training_rows(df, "y", 1000)
    assert len(sampled) == 1000
    assert (sampled["y"] == "yes").mean() == pytest.approx(0.2, abs=0.005)
    assert sampled.index.is_monotonic_increasing
    assert sampled.equals(limit_training_rows(df, "y", 1000)[0])
    assert "1,000 of 5,000" in warning


def test_row_limit_keeps_rare_class_and_is_off_by_default() -> None:
    df = _frame(10000, 60)
    sampled, _ = limit_training_rows(df, "y", 1000)
    assert (sampled["y"] == "yes").sum() == 60
    assert limit_training_rows(df, "y", 0) == (df, None)
    assert get_settings().ml_max_training_rows == 0


def test_lean_mode_trims_auto_portfolio_but_honors_explicit_choice(monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "ml_lean_models", True)

    def pick(pref: ModelPreference) -> list[str]:
        return select_candidate_models(8000, 16, True, TrainingMode.FAST, pref)

    assert "random_forest" not in pick(ModelPreference.AUTO)
    assert "catboost" not in pick(ModelPreference.AUTO)
    assert pick(ModelPreference.RANDOM_FOREST) == ["random_forest"]


def test_prediction_row_limit(monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "ml_max_prediction_rows", 10)
    with pytest.raises(ValidationError) as exc:
        predict_with_saved_model(model_row=None, bundle={}, df_input=_frame(11, 2))
    assert exc.value.code == "TOO_MANY_PREDICTION_ROWS"

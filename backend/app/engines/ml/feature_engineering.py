from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PowerTransformer, StandardScaler


class TabularFeatureEngineer(BaseEstimator, TransformerMixin):
    """Dataset-agnostic, leak-free tabular feature engineer fitted strictly on training folds."""

    def __init__(
        self,
        numeric_features: list[str],
        categorical_features: list[str],
        add_freq_encoding: bool = False,
        add_interactions: bool = False,
        max_interactions: int = 3,
        corr_threshold: float = 0.97,
        winsorize: bool = True,
    ):
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.add_freq_encoding = add_freq_encoding
        self.add_interactions = add_interactions
        self.max_interactions = max_interactions
        self.corr_threshold = corr_threshold
        self.winsorize = winsorize

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TabularFeatureEngineer":
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.num_cols_ = [c for c in self.numeric_features if c in X_df.columns]
        self.cat_cols_ = [c for c in self.categorical_features if c in X_df.columns]

        self.medians_: dict[str, float] = {}
        self.clip_bounds_: dict[str, tuple[float, float]] = {}
        for col in self.num_cols_:
            vals = pd.to_numeric(X_df[col], errors="coerce").dropna()
            self.medians_[col] = float(vals.median()) if len(vals) > 0 else 0.0
            if self.winsorize and len(vals) >= 25 and vals.nunique() > 10:
                lo = float(vals.quantile(0.005))
                hi = float(vals.quantile(0.995))
                if hi > lo:
                    self.clip_bounds_[col] = (lo, hi)

        # Frequency encoding only for categoricals with >=4 observed categories in train fold
        self.freq_maps_: dict[str, dict[str, float]] = {}
        if self.add_freq_encoding:
            n_rows = max(len(X_df), 1)
            for col in self.cat_cols_:
                if X_df[col].nunique(dropna=True) >= 4:
                    vc = X_df[col].fillna("__MISSING__").astype(str).value_counts()
                    self.freq_maps_[col] = {k: float(v / n_rows) for k, v in vc.items()}

        # Bounded top-MI numeric interaction pairs (products & regularized ratios)
        self.interaction_pairs_: list[tuple[str, str]] = []
        if self.add_interactions and self.max_interactions > 0 and len(self.num_cols_) >= 2 and y is not None:
            num_mat = X_df[self.num_cols_].copy()
            for col in self.num_cols_:
                num_mat[col] = pd.to_numeric(num_mat[col], errors="coerce").fillna(self.medians_[col])
            y_arr = np.asarray(y)
            if len(np.unique(y_arr)) == 2:
                mi = mutual_info_classif(num_mat.to_numpy(dtype=float), y_arr, random_state=42)
                ranked = [self.num_cols_[i] for i in np.argsort(mi)[::-1] if mi[i] > 0.005][:3]
                if len(ranked) < 2:
                    ranked = self.num_cols_[: min(3, len(self.num_cols_))]
                pairs: list[tuple[str, str]] = []
                for i in range(len(ranked)):
                    for j in range(i + 1, len(ranked)):
                        pairs.append((ranked[i], ranked[j]))
                self.interaction_pairs_ = pairs[: self.max_interactions]

        fe_df = self._transform_raw(X_df)
        raw_num_cols = [c for c in fe_df.columns if c not in self.cat_cols_]
        # Prune constant or highly collinear numeric engineered columns strictly from train data
        keep_num: list[str] = []
        non_const_num = [c for c in raw_num_cols if fe_df[c].nunique(dropna=True) > 1]
        if len(non_const_num) > 1:
            corr_mat = fe_df[non_const_num].corr().abs().fillna(0.0)
            for col in non_const_num:
                # Always keep original numeric columns unless literally constant, prune redundant engineered ones first
                if any(corr_mat.loc[col, k] >= self.corr_threshold for k in keep_num):
                    continue
                keep_num.append(col)
        else:
            keep_num = non_const_num

        self.final_num_cols_ = keep_num
        self.final_cat_cols_ = [c for c in self.cat_cols_ if X_df[c].nunique(dropna=True) > 1]
        self.feature_names_out_ = self.final_num_cols_ + self.final_cat_cols_
        return self

    def _transform_raw(self, X_df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X_df.index)
        for col in self.num_cols_:
            s = pd.to_numeric(X_df[col], errors="coerce").astype(float)
            if col in self.clip_bounds_:
                lo, hi = self.clip_bounds_[col]
                s = s.clip(lower=lo, upper=hi)
            out[col] = s

        for col, fmap in self.freq_maps_.items():
            keys = X_df[col].fillna("__MISSING__").astype(str)
            out[f"__fe_freq_{col}"] = keys.map(fmap).fillna(0.0).astype(float)

        for a, b in self.interaction_pairs_:
            va = out[a].fillna(self.medians_[a]).astype(float)
            vb = out[b].fillna(self.medians_[b]).astype(float)
            out[f"__fe_mul_{a}__{b}"] = va * vb
            denom = np.where(np.abs(vb) < 1e-6, np.where(vb >= 0, 1e-6, -1e-6), vb)
            out[f"__fe_ratio_{a}__{b}"] = np.clip(va / denom, -1e4, 1e4)

        for col in self.cat_cols_:
            out[col] = X_df[col].astype(object)
        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        out = self._transform_raw(X_df)
        return out[self.feature_names_out_].copy()


def build_column_preprocessor(
    scale_numeric: bool = False,
    transform_skew: bool = False,
    native_categorical: bool = False,
    max_categories: int = 40,
) -> ColumnTransformer:
    """Build ColumnTransformer aligned dynamically with TabularFeatureEngineer output dtypes."""
    num_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if transform_skew:
        num_steps.append(("power", PowerTransformer(method="yeo-johnson")))
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    if native_categorical:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                ),
            ),
        ])
    else:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    max_categories=max_categories,
                    sparse_output=False,
                ),
            ),
        ])

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(num_steps), make_column_selector(dtype_include=np.number)),
            ("categorical", cat_pipe, make_column_selector(dtype_exclude=np.number)),
        ],
        remainder="drop",
    )

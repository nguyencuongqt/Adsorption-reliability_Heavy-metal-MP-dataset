from __future__ import annotations

import hashlib
import itertools
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import pandas as pd
import scipy
import shap
import sklearn
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RepeatedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPOSITORY_ROOT / "configs.json"

RAW_FEATURES = [
    "ph",
    "temp",
    "ce",
    "rpm",
    "sa",
    "fg_complexing",
    "fg_polar",
    "fg_any",
    "ags_aged",
    "ags_virgin",
    "ph_missing",
    "temp_missing",
    "rpm_missing",
    "sa_missing",
    "metal_cd",
    "metal_cr",
    "metal_hg",
    "ret_other",
    "ret_pa",
    "ret_pe",
    "ret_pet",
    "ret_pla",
    "ret_pp",
    "ret_ps",
    "ret_pvc",
]

ENGINEERED_FEATURE_FORMULAS = {
    "temp_log1p": "log1p(max(temp, 0))",
    "ce_log1p": "log1p(max(ce, 0))",
    "rpm_log1p": "log1p(max(rpm, 0))",
    "sa_log1p": "log1p(max(sa, 0))",
    "ce_over_rpm": "ce / rpm",
    "ce_over_sa": "ce / sa",
    "ph_x_temp": "ph * temp",
    "ph_x_ce_log": "ph * ce_log1p",
    "temp_x_ce_log": "temp * ce_log1p",
    "ce_log_x_rpm_log": "ce_log1p * rpm_log1p",
    "cd_x_ph": "metal_cd * ph",
    "cr_x_ph": "metal_cr * ph",
    "hg_x_ph": "metal_hg * ph",
    "cd_x_ce_log": "metal_cd * ce_log1p",
    "cr_x_ce_log": "metal_cr * ce_log1p",
    "hg_x_ce_log": "metal_hg * ce_log1p",
    "cd_x_sa_log": "metal_cd * sa_log1p",
    "cr_x_sa_log": "metal_cr * sa_log1p",
    "hg_x_sa_log": "metal_hg * sa_log1p",
    "aged_x_fg_any": "ags_aged * fg_any",
    "aged_x_fg_complexing": "ags_aged * fg_complexing",
    "ret_pa_x_fg_any": "ret_pa * fg_any",
    "ret_pe_x_fg_any": "ret_pe * fg_any",
    "ret_ps_x_fg_any": "ret_ps * fg_any",
}


def load_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def dataset_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dataset(config: dict[str, Any]) -> pd.DataFrame:
    path = REPOSITORY_ROOT / config["dataset_path"]
    df = pd.read_csv(path)
    required = {
        config["target_column"],
        *config["id_columns"],
        *config["excluded_columns"],
        *RAW_FEATURES,
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df[config["target_column"]].isna().any():
        raise ValueError("Target column contains missing values")
    if not df["aut_id"].notna().all() or not df["exp_id"].notna().all():
        raise ValueError("Grouping identifiers contain missing values")
    return df


def _safe_log1p(series: pd.Series) -> pd.Series:
    return np.log1p(pd.to_numeric(series, errors="coerce").clip(lower=0.0))


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce").replace(0.0, np.nan)
    return numerator / denominator


def engineer_features(
    df: pd.DataFrame,
    null_feature_names: list[str] | None = None,
) -> pd.DataFrame:
    """Create the documented 49-feature matrix before fold-wise preprocessing."""
    x = df[RAW_FEATURES].apply(pd.to_numeric, errors="coerce").copy()

    x["temp_log1p"] = _safe_log1p(x["temp"])
    x["ce_log1p"] = _safe_log1p(x["ce"])
    x["rpm_log1p"] = _safe_log1p(x["rpm"])
    x["sa_log1p"] = _safe_log1p(x["sa"])
    x["ce_over_rpm"] = _safe_ratio(x["ce"], x["rpm"])
    x["ce_over_sa"] = _safe_ratio(x["ce"], x["sa"])
    x["ph_x_temp"] = x["ph"] * x["temp"]
    x["ph_x_ce_log"] = x["ph"] * x["ce_log1p"]
    x["temp_x_ce_log"] = x["temp"] * x["ce_log1p"]
    x["ce_log_x_rpm_log"] = x["ce_log1p"] * x["rpm_log1p"]

    for prefix, metal_column in [
        ("cd", "metal_cd"),
        ("cr", "metal_cr"),
        ("hg", "metal_hg"),
    ]:
        x[f"{prefix}_x_ph"] = x[metal_column] * x["ph"]
        x[f"{prefix}_x_ce_log"] = x[metal_column] * x["ce_log1p"]
        x[f"{prefix}_x_sa_log"] = x[metal_column] * x["sa_log1p"]

    x["aged_x_fg_any"] = x["ags_aged"] * x["fg_any"]
    x["aged_x_fg_complexing"] = x["ags_aged"] * x["fg_complexing"]
    for polymer in ["ret_pa", "ret_pe", "ret_ps"]:
        x[f"{polymer}_x_fg_any"] = x[polymer] * x["fg_any"]

    for feature in null_feature_names or []:
        x[feature] = pd.to_numeric(df[feature], errors="coerce")

    expected_real = len(RAW_FEATURES) + len(ENGINEERED_FEATURE_FORMULAS)
    if len(x.columns) != expected_real + len(null_feature_names or []):
        raise AssertionError("Unexpected engineered feature count")
    return x


def add_null_features(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    rng = np.random.default_rng(int(config["null_features"]["seed"]))
    working = df.copy()
    working["null_random_normal"] = rng.normal(size=len(working))
    working["null_random_uniform"] = rng.uniform(-1.0, 1.0, size=len(working))
    working["null_random_binary"] = rng.integers(0, 2, size=len(working))
    for column in ["ph", "ce"]:
        values = working[column].to_numpy(copy=True)
        rng.shuffle(values)
        working[f"null_perm_{column}"] = values
    study_effect = {
        key: float(rng.normal()) for key in sorted(working["aut_id"].unique())
    }
    experiment_effect = {
        key: float(rng.normal()) for key in sorted(working["exp_id"].unique())
    }
    working["null_study_random_effect"] = working["aut_id"].map(study_effect)
    working["null_exp_random_effect"] = working["exp_id"].map(experiment_effect)
    names = list(config["null_features"]["names"])
    if set(names) != {name for name in working.columns if name.startswith("null_")}:
        raise AssertionError("Configured null features do not match generated features")
    return working, names


@dataclass(frozen=True)
class SplitSpec:
    regime: str
    split_id: str
    train_index: np.ndarray
    test_index: np.ndarray


def build_splits(df: pd.DataFrame, config: dict[str, Any]) -> list[SplitSpec]:
    indices = np.arange(len(df))
    splits: list[SplitSpec] = []
    random_cv = RepeatedKFold(
        n_splits=int(config["random_cv"]["n_splits"]),
        n_repeats=int(config["random_cv"]["n_repeats"]),
        random_state=int(config["random_state"]),
    )
    for number, (train, test) in enumerate(random_cv.split(indices), start=1):
        splits.append(SplitSpec("random_cv", f"random_cv_{number:02d}", train, test))
    for regime, group_column in [("group_exp", "exp_id"), ("group_aut", "aut_id")]:
        cv = GroupKFold(n_splits=int(config["group_cv"]["n_splits"]))
        groups = df[group_column].to_numpy()
        for number, (train, test) in enumerate(
            cv.split(indices, groups=groups),
            start=1,
        ):
            splits.append(SplitSpec(regime, f"{regime}_{number:02d}", train, test))
    return splits


class ClippedLogTargetRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        regressor: BaseEstimator,
        clip_quantile: float = 0.995,
        max_log_prediction: float = 4.0,
    ):
        self.regressor = regressor
        self.clip_quantile = clip_quantile
        self.max_log_prediction = max_log_prediction

    def fit(self, x, y):
        y_array = np.asarray(y, dtype=float).reshape(-1)
        self.target_clip_upper_ = max(
            float(np.quantile(y_array, self.clip_quantile)),
            0.0,
        )
        transformed = np.log1p(
            np.clip(y_array, 0.0, self.target_clip_upper_)
        )
        self.regressor_ = clone(self.regressor)
        self.regressor_.fit(x, transformed)
        return self

    def predict(self, x):
        prediction = np.asarray(self.regressor_.predict(x), dtype=float).reshape(-1)
        prediction = np.nan_to_num(
            prediction,
            nan=0.0,
            posinf=self.max_log_prediction,
            neginf=0.0,
        )
        prediction = np.clip(prediction, 0.0, self.max_log_prediction)
        return np.clip(np.expm1(prediction), 0.0, None)

    @property
    def named_steps(self):
        return self.regressor_.named_steps


@dataclass
class FittedModel:
    name: str
    estimator: ClippedLogTargetRegressor
    feature_names: list[str]

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(x[self.feature_names])

    @property
    def preprocessor(self):
        return self.estimator.named_steps["preprocessor"]

    @property
    def model_step(self):
        return self.estimator.named_steps["model"]

    def transformed_frame(self, x: pd.DataFrame) -> pd.DataFrame:
        transformed = self.preprocessor.transform(x[self.feature_names])
        names = list(self.preprocessor.get_feature_names_out())
        return pd.DataFrame(transformed, columns=names, index=x.index)


def build_estimator(
    model_name: str,
    feature_names: list[str],
    config: dict[str, Any],
    random_state: int,
) -> ClippedLogTargetRegressor:
    model_config = dict(config["models"][model_name])
    if model_name == "elastic_net":
        model = ElasticNet(random_state=random_state, **model_config)
        scale = True
    elif model_name == "lightgbm":
        model = LGBMRegressor(random_state=random_state, **model_config)
        scale = False
    elif model_name == "mlp_regressor":
        model_config["hidden_layer_sizes"] = tuple(
            model_config["hidden_layer_sizes"]
        )
        model = MLPRegressor(random_state=random_state, **model_config)
        scale = True
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    preprocessor = ColumnTransformer(
        [("num", Pipeline(numeric_steps), feature_names)],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    pipeline = Pipeline(
        [("preprocessor", preprocessor), ("model", model)]
    )
    target_config = config["target_transform"]
    return ClippedLogTargetRegressor(
        pipeline,
        clip_quantile=float(target_config["clip_quantile"]),
        max_log_prediction=float(target_config["max_log_prediction"]),
    )


def fit_model(
    model_name: str,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    config: dict[str, Any],
    random_state: int,
) -> FittedModel:
    estimator = build_estimator(
        model_name,
        list(x_train.columns),
        config,
        random_state,
    )
    estimator.fit(x_train, y_train)
    return FittedModel(model_name, estimator, list(x_train.columns))


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics.groupby(["regime", "model"], as_index=False)
        .agg(
            n_splits=("split_id", "nunique"),
            r2_mean=("r2", "mean"),
            r2_sd=("r2", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_sd=("rmse", "std"),
            mae_mean=("mae", "mean"),
            mae_sd=("mae", "std"),
        )
        .sort_values(["regime", "rmse_mean"])
        .reset_index(drop=True)
    )


def generalization_gaps(summary: pd.DataFrame) -> pd.DataFrame:
    baseline = summary.loc[
        summary["regime"] == "random_cv",
        ["model", "r2_mean", "rmse_mean", "mae_mean"],
    ].rename(
        columns={
            "r2_mean": "random_r2",
            "rmse_mean": "random_rmse",
            "mae_mean": "random_mae",
        }
    )
    gaps = summary.merge(baseline, on="model", how="left")
    gaps = gaps.loc[gaps["regime"] != "random_cv"].copy()
    gaps["delta_r2_vs_random"] = gaps["r2_mean"] - gaps["random_r2"]
    gaps["delta_rmse_vs_random"] = gaps["rmse_mean"] - gaps["random_rmse"]
    gaps["delta_mae_vs_random"] = gaps["mae_mean"] - gaps["random_mae"]
    return gaps[
        [
            "regime",
            "model",
            "delta_r2_vs_random",
            "delta_rmse_vs_random",
            "delta_mae_vs_random",
        ]
    ]


def _feature_group(feature: str) -> str:
    feature = feature.removeprefix("num__")
    if feature.startswith("null_"):
        return "null_feature"
    if feature.startswith(("ph", "temp", "ce", "rpm")):
        return "solution_chemistry"
    if feature.startswith("sa") or "_sa_" in feature:
        return "surface_area_porosity"
    if feature.startswith(("metal_", "cd_", "cr_", "hg_")):
        return "metal_identity"
    if feature.startswith("fg_") or "_fg_" in feature:
        return "surface_functionality"
    if feature.startswith("ret_"):
        return "polymer_identity"
    if feature.startswith(("ags_", "aged_")):
        return "aging_state"
    return "other"


def _null_type(feature: str) -> str:
    feature = feature.removeprefix("num__")
    if not feature.startswith("null_"):
        return "real"
    if "perm_" in feature:
        return "permuted_real"
    if "study" in feature or "exp" in feature:
        return "group_aware_random"
    return "random_noise"


def _normalize_importance(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    output["importance"] = np.clip(
        pd.to_numeric(output["importance"], errors="coerce").fillna(0.0),
        0.0,
        None,
    )
    total = float(output["importance"].sum())
    output["importance_share"] = (
        0.0 if total <= 0 else output["importance"] / total
    )
    output["feature"] = output["feature"].str.removeprefix("num__")
    output["mechanism_group"] = output["feature"].map(_feature_group)
    output["null_type"] = output["feature"].map(_null_type)
    output["feature_type"] = np.where(
        output["null_type"] == "real",
        "real",
        "null",
    )
    return output


def coefficient_importance(fitted: FittedModel) -> pd.DataFrame:
    names = list(fitted.preprocessor.get_feature_names_out())
    values = np.abs(np.asarray(fitted.model_step.coef_, dtype=float))
    return _normalize_importance(
        pd.DataFrame({"feature": names, "importance": values})
    )


def permutation_importance_table(
    fitted: FittedModel,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    random_state: int,
) -> pd.DataFrame:
    result = permutation_importance(
        fitted.estimator,
        x_test[fitted.feature_names],
        y_test,
        n_repeats=5,
        random_state=random_state,
        scoring="neg_root_mean_squared_error",
    )
    return _normalize_importance(
        pd.DataFrame(
            {
                "feature": fitted.feature_names,
                "importance": result.importances_mean,
            }
        )
    )


def gain_importance(fitted: FittedModel) -> pd.DataFrame:
    names = list(fitted.preprocessor.get_feature_names_out())
    values = np.asarray(fitted.model_step.feature_importances_, dtype=float)
    return _normalize_importance(
        pd.DataFrame({"feature": names, "importance": values})
    )


def shap_importance(
    fitted: FittedModel,
    x_test: pd.DataFrame,
) -> pd.DataFrame:
    transformed = fitted.transformed_frame(x_test)
    if len(transformed) > 100:
        transformed = transformed.sample(n=100, random_state=0)
    explainer = shap.TreeExplainer(fitted.model_step)
    values = explainer.shap_values(transformed)
    if isinstance(values, list):
        values = values[0]
    importance = np.abs(np.asarray(values, dtype=float)).mean(axis=0)
    return _normalize_importance(
        pd.DataFrame(
            {"feature": transformed.columns, "importance": importance}
        )
    )


def _rank_stability(frame: pd.DataFrame) -> float:
    pivot = (
        frame.loc[frame["feature_type"] == "real"]
        .pivot_table(
            index="feature",
            columns="split_id",
            values="importance_share",
            fill_value=0.0,
        )
    )
    correlations = []
    for left, right in itertools.combinations(pivot.columns, 2):
        correlation = pivot[left].rank().corr(
            pivot[right].rank(),
            method="spearman",
        )
        if pd.notna(correlation):
            correlations.append(float(correlation))
    return float(np.mean(correlations)) if correlations else np.nan


def importance_summaries(
    importances: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feature_summary = (
        importances.groupby(
            [
                "method",
                "regime",
                "feature",
                "feature_type",
                "null_type",
                "mechanism_group",
            ],
            as_index=False,
        )
        .agg(
            mean_importance=("importance", "mean"),
            mean_importance_share=("importance_share", "mean"),
        )
    )
    mechanism_summary = (
        importances.groupby(
            ["method", "regime", "mechanism_group"],
            as_index=False,
        )
        .agg(mean_importance_share=("importance_share", "mean"))
    )
    reliability_rows = []
    for (method, regime), frame in importances.groupby(["method", "regime"]):
        split_rows = []
        for split_id, split in frame.groupby("split_id"):
            ordered = split.sort_values("importance", ascending=False)
            null_mask = ordered["feature_type"] == "null"
            split_rows.append(
                {
                    "split_id": split_id,
                    "null_share": float(
                        ordered.loc[null_mask, "importance_share"].sum()
                    ),
                    "top10_null_fraction": float(
                        (
                            ordered.head(10)["feature_type"] == "null"
                        ).mean()
                    ),
                }
            )
        split_frame = pd.DataFrame(split_rows)
        reliability_rows.append(
            {
                "method": method,
                "regime": regime,
                "mean_null_share": split_frame["null_share"].mean(),
                "mean_top10_null_fraction": split_frame[
                    "top10_null_fraction"
                ].mean(),
                "rank_stability": _rank_stability(frame),
            }
        )
    return (
        feature_summary,
        mechanism_summary,
        pd.DataFrame(reliability_rows),
    )


def _save(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")


def _runtime_manifest(config: dict[str, Any], question: str) -> dict[str, Any]:
    dataset_path = REPOSITORY_ROOT / config["dataset_path"]
    return {
        "question": question,
        "dataset_path": config["dataset_path"],
        "dataset_sha256": dataset_hash(dataset_path),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "scipy": scipy.__version__,
        "shap": shap.__version__,
        "random_state": config["random_state"],
        "raw_feature_count": len(RAW_FEATURES),
        "engineered_real_feature_count": len(RAW_FEATURES)
        + len(ENGINEERED_FEATURE_FORMULAS),
    }


def run_rq1() -> dict[str, str]:
    config = load_config()
    df = load_dataset(config)
    x = engineer_features(df)
    y = df[config["target_column"]].to_numpy(dtype=float)
    splits = build_splits(df, config)
    metric_rows = []
    prediction_rows = []
    model_names = ["elastic_net", "lightgbm", "mlp_regressor"]
    for split_number, split in enumerate(splits, start=1):
        for offset, model_name in enumerate(model_names):
            fitted = fit_model(
                model_name,
                x.iloc[split.train_index],
                y[split.train_index],
                config,
                random_state=int(config["random_state"])
                + split_number
                + offset,
            )
            prediction = fitted.predict(x.iloc[split.test_index])
            metric_rows.append(
                {
                    "regime": split.regime,
                    "split_id": split.split_id,
                    "model": model_name,
                    **regression_metrics(y[split.test_index], prediction),
                    "n_train": len(split.train_index),
                    "n_test": len(split.test_index),
                }
            )
            prediction_rows.append(
                pd.DataFrame(
                    {
                        "regime": split.regime,
                        "split_id": split.split_id,
                        "model": model_name,
                        "row_index": split.test_index,
                        "aut_id": df.iloc[split.test_index][
                            "aut_id"
                        ].to_numpy(),
                        "exp_id": df.iloc[split.test_index][
                            "exp_id"
                        ].to_numpy(),
                        "y_true": y[split.test_index],
                        "y_pred": prediction,
                    }
                )
            )
    metrics = pd.DataFrame(metric_rows)
    summary = summarize_metrics(metrics)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    tables = REPOSITORY_ROOT / "results" / "tables"
    _save(metrics, tables / "rq1_fold_metrics.csv")
    _save(summary, tables / "rq1_performance_summary.csv")
    _save(generalization_gaps(summary), tables / "rq1_generalization_gaps.csv")
    _save(predictions, tables / "rq1_out_of_fold_predictions.csv")
    manifest = _runtime_manifest(config, "RQ1")
    manifest.update(
        {
            "n_rows": len(df),
            "n_studies": int(df["aut_id"].nunique()),
            "n_experiments": int(df["exp_id"].nunique()),
            "n_outer_results": len(metrics),
        }
    )
    log_path = REPOSITORY_ROOT / "results" / "logs" / "rq1_manifest.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "metrics": str(tables / "rq1_fold_metrics.csv"),
        "summary": str(tables / "rq1_performance_summary.csv"),
    }


def run_rq2() -> dict[str, str]:
    config = load_config()
    source = load_dataset(config)
    df, null_names = add_null_features(source, config)
    x = engineer_features(df, null_names)
    y = df[config["target_column"]].to_numpy(dtype=float)
    splits = build_splits(df, config)
    rows = []
    regime_counts: dict[str, int] = {}
    for split_number, split in enumerate(splits, start=1):
        if regime_counts.get(split.regime, 0) >= 5:
            continue
        regime_counts[split.regime] = regime_counts.get(split.regime, 0) + 1
        x_train = x.iloc[split.train_index]
        x_test = x.iloc[split.test_index]
        y_train = y[split.train_index]
        y_test = y[split.test_index]
        for offset, model_name in enumerate(["elastic_net", "lightgbm"]):
            fitted = fit_model(
                model_name,
                x_train,
                y_train,
                config,
                random_state=int(config["random_state"])
                + 1000
                + split_number
                + offset,
            )
            if model_name == "elastic_net":
                methods = [
                    ("elastic_net_coef", coefficient_importance(fitted)),
                    (
                        "elastic_net_permutation",
                        permutation_importance_table(
                            fitted,
                            x_test,
                            y_test,
                            int(config["random_state"]) + split_number,
                        ),
                    ),
                ]
            else:
                methods = [
                    (
                        "lightgbm_permutation",
                        permutation_importance_table(
                            fitted,
                            x_test,
                            y_test,
                            int(config["random_state"]) + split_number,
                        ),
                    ),
                    ("lightgbm_gain", gain_importance(fitted)),
                    ("lightgbm_shap", shap_importance(fitted, x_test)),
                ]
            for method, frame in methods:
                rows.append(
                    frame.assign(
                        method=method,
                        regime=split.regime,
                        split_id=split.split_id,
                        model=model_name,
                    )
                )
    importances = pd.concat(rows, ignore_index=True)
    feature_summary, mechanism_summary, reliability = importance_summaries(
        importances
    )
    tables = REPOSITORY_ROOT / "results" / "tables"
    _save(importances, tables / "rq2_importance_by_split.csv")
    _save(feature_summary, tables / "rq2_feature_importance_summary.csv")
    _save(mechanism_summary, tables / "rq2_mechanism_summary.csv")
    _save(reliability, tables / "rq2_method_reliability.csv")
    feature_dictionary = pd.DataFrame(
        [
            {
                "feature": feature,
                "kind": "raw",
                "formula": feature,
                "mechanism_group": _feature_group(feature),
            }
            for feature in RAW_FEATURES
        ]
        + [
            {
                "feature": feature,
                "kind": "engineered",
                "formula": formula,
                "mechanism_group": _feature_group(feature),
            }
            for feature, formula in ENGINEERED_FEATURE_FORMULAS.items()
        ]
        + [
            {
                "feature": feature,
                "kind": "null",
                "formula": _null_type(feature),
                "mechanism_group": "null_feature",
            }
            for feature in null_names
        ]
    )
    _save(feature_dictionary, tables / "feature_dictionary.csv")
    manifest = _runtime_manifest(config, "RQ2")
    manifest.update(
        {
            "n_rows": len(df),
            "null_feature_count": len(null_names),
            "total_model_feature_count": len(x.columns),
            "methods": sorted(importances["method"].unique()),
        }
    )
    log_path = REPOSITORY_ROOT / "results" / "logs" / "rq2_manifest.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "importance": str(tables / "rq2_importance_by_split.csv"),
        "reliability": str(tables / "rq2_method_reliability.csv"),
    }


def run_all() -> dict[str, dict[str, str]]:
    return {"rq1": run_rq1(), "rq2": run_rq2()}


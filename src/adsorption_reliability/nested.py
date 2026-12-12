from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import wilcoxon
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, ParameterGrid
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .analysis import (
    REPOSITORY_ROOT,
    ClippedLogTargetRegressor,
    build_splits,
    dataset_hash,
    engineer_features,
    generalization_gaps,
    load_config,
    load_dataset,
    regression_metrics,
    summarize_metrics,
)


def _rmse_scorer(estimator, x, y) -> float:
    return -float(np.sqrt(mean_squared_error(y, estimator.predict(x))))


def _nested_estimator(
    model_name: str,
    feature_names: list[str],
    random_state: int,
    config: dict[str, Any],
):
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if model_name in {"elastic_net", "mlp_regressor"}:
        numeric_steps.append(("scaler", StandardScaler()))
    preprocessor = ColumnTransformer(
        [("num", Pipeline(numeric_steps), feature_names)],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    if model_name == "elastic_net":
        model = ElasticNet(max_iter=100000, random_state=random_state)
        grid = {
            "regressor__model__alpha": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0],
            "regressor__model__l1_ratio": [0.1, 0.25, 0.5, 0.75, 1.0],
        }
    elif model_name == "lightgbm":
        model = LGBMRegressor(
            objective="regression",
            verbosity=-1,
            n_jobs=1,
            random_state=random_state,
            subsample_freq=1,
        )
        grid = {
            "regressor__model__n_estimators": [200],
            "regressor__model__learning_rate": [0.03, 0.08],
            "regressor__model__num_leaves": [15, 31],
            "regressor__model__min_child_samples": [10, 30],
            "regressor__model__subsample": [0.8],
            "regressor__model__colsample_bytree": [0.8],
            "regressor__model__reg_lambda": [0.0, 1.0],
        }
    elif model_name == "mlp_regressor":
        model = MLPRegressor(
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            max_iter=1500,
            random_state=random_state,
        )
        grid = {
            "regressor__model__hidden_layer_sizes": [(32,), (64,), (64, 32)],
            "regressor__model__activation": ["relu"],
            "regressor__model__solver": ["adam"],
            "regressor__model__alpha": [0.0001, 0.01],
            "regressor__model__learning_rate_init": [0.001, 0.01],
        }
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    target = config["target_transform"]
    return (
        ClippedLogTargetRegressor(
            pipeline,
            clip_quantile=float(target["clip_quantile"]),
            max_log_prediction=float(target["max_log_prediction"]),
        ),
        grid,
    )


def _inner_cv(regime: str, groups, random_state: int):
    if regime == "random_cv":
        return KFold(5, shuffle=True, random_state=random_state), None
    if groups is None:
        raise ValueError(f"Groups required for {regime}")
    return GroupKFold(n_splits=min(5, len(np.unique(groups)))), groups


def _paired_comparison(
    tuned: pd.DataFrame,
    fixed: pd.DataFrame,
) -> pd.DataFrame:
    paired = tuned.merge(
        fixed[["regime", "split_id", "model", "rmse", "r2"]],
        on=["regime", "split_id", "model"],
        suffixes=("_tuned", "_fixed"),
        validate="one_to_one",
    )
    paired["rmse_change_tuned_minus_fixed"] = (
        paired["rmse_tuned"] - paired["rmse_fixed"]
    )
    paired["r2_change_tuned_minus_fixed"] = (
        paired["r2_tuned"] - paired["r2_fixed"]
    )
    rows = []
    for (model, regime), frame in paired.groupby(["model", "regime"]):
        changes = frame["rmse_change_tuned_minus_fixed"].to_numpy()
        try:
            p_value = float(wilcoxon(changes).pvalue)
        except ValueError:
            p_value = np.nan
        rows.append(
            {
                "model": model,
                "regime": regime,
                "n_outer_folds": len(frame),
                "mean_rmse_change_tuned_minus_fixed": changes.mean(),
                "median_rmse_change_tuned_minus_fixed": np.median(changes),
                "paired_wilcoxon_p": p_value,
            }
        )
    return pd.DataFrame(rows)


def run_nested_tuning(
    force_models: set[str] | None = None,
) -> dict[str, str]:
    config = load_config()
    df = load_dataset(config)
    x = engineer_features(df)
    y = df[config["target_column"]].to_numpy(dtype=float)
    splits = build_splits(df, config)
    output = REPOSITORY_ROOT / "results" / "nested_tuning"
    output.mkdir(parents=True, exist_ok=True)
    fold_path = output / "nested_fold_metrics.csv"
    parameter_path = output / "nested_best_parameters.csv"

    metric_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    completed: set[tuple[str, str, str]] = set()
    if fold_path.exists():
        existing = pd.read_csv(fold_path)
        if force_models:
            existing = existing[~existing["model"].isin(force_models)]
        metric_rows = existing.to_dict(orient="records")
        completed = set(
            zip(existing["regime"], existing["split_id"], existing["model"])
        )
    if parameter_path.exists():
        existing_parameters = pd.read_csv(parameter_path)
        if force_models:
            existing_parameters = existing_parameters[
                ~existing_parameters["model"].isin(force_models)
            ]
        parameter_rows = existing_parameters.to_dict(orient="records")

    for split_number, split in enumerate(splits, start=1):
        x_train = x.iloc[split.train_index]
        x_test = x.iloc[split.test_index]
        y_train = y[split.train_index]
        y_test = y[split.test_index]
        if split.regime == "group_exp":
            inner_groups = df.iloc[split.train_index]["exp_id"].to_numpy()
        elif split.regime == "group_aut":
            inner_groups = df.iloc[split.train_index]["aut_id"].to_numpy()
        else:
            inner_groups = None

        for offset, model_name in enumerate(
            ["elastic_net", "lightgbm", "mlp_regressor"]
        ):
            key = (split.regime, split.split_id, model_name)
            if key in completed:
                continue
            seed = int(config["random_state"]) + 10000 + split_number * 10 + offset
            estimator, grid = _nested_estimator(
                model_name,
                list(x.columns),
                seed,
                config,
            )
            cv, fit_groups = _inner_cv(split.regime, inner_groups, seed)
            search = GridSearchCV(
                estimator,
                grid,
                scoring=_rmse_scorer,
                cv=cv,
                n_jobs=-1,
                refit=True,
                error_score="raise",
            )
            search.fit(x_train, y_train, groups=fit_groups)
            prediction = search.best_estimator_.predict(x_test)
            metric_rows.append(
                {
                    "regime": split.regime,
                    "split_id": split.split_id,
                    "model": model_name,
                    **regression_metrics(y_test, prediction),
                    "n_train": len(split.train_index),
                    "n_test": len(split.test_index),
                    "inner_best_rmse": -float(search.best_score_),
                    "n_candidates": len(list(ParameterGrid(grid))),
                }
            )
            parameter_rows.append(
                {
                    "regime": split.regime,
                    "split_id": split.split_id,
                    "model": model_name,
                    "best_parameters_json": json.dumps(
                        search.best_params_,
                        sort_keys=True,
                    ),
                }
            )
            pd.DataFrame(metric_rows).to_csv(
                fold_path,
                index=False,
                lineterminator="\n",
            )
            pd.DataFrame(parameter_rows).to_csv(
                parameter_path,
                index=False,
                lineterminator="\n",
            )
            print(
                f"{split.split_id} {model_name}: "
                f"RMSE={metric_rows[-1]['rmse']:.4f}",
                flush=True,
            )

    metrics = pd.DataFrame(metric_rows)
    summary = summarize_metrics(metrics)
    fixed = pd.read_csv(
        REPOSITORY_ROOT / "results" / "tables" / "rq1_fold_metrics.csv"
    )
    comparison = _paired_comparison(metrics, fixed)
    summary.to_csv(
        output / "nested_summary.csv",
        index=False,
        lineterminator="\n",
    )
    generalization_gaps(summary).to_csv(
        output / "nested_generalization_gaps.csv",
        index=False,
        lineterminator="\n",
    )
    comparison.to_csv(
        output / "nested_vs_fixed.csv",
        index=False,
        lineterminator="\n",
    )
    manifest = {
        "dataset_sha256": dataset_hash(
            REPOSITORY_ROOT / config["dataset_path"]
        ),
        "raw_feature_count": 25,
        "engineered_real_feature_count": len(x.columns),
        "outer_split_count": len(splits),
        "outer_result_count": len(metrics),
        "inner_validation": {
            "random_cv": "5-fold shuffled KFold",
            "group_exp": "5-fold GroupKFold by experiment",
            "group_aut": "5-fold GroupKFold by study",
        },
        "selection_metric": "RMSE on original qe scale",
    }
    (output / "nested_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return {
        "summary": str(output / "nested_summary.csv"),
        "comparison": str(output / "nested_vs_fixed.csv"),
    }

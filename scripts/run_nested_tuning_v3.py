"""Nested-tuning check repeated on the corrected data set (v3).

Same outer splits, seeds, grids and inner validation as run_nested_tuning.py, but
(i) the dataset is data/modeling_dataset_v3.csv and (ii) the fixed-hyperparameter
reference is refitted on the same data and splits here, so tuned and fixed models are
compared on identical folds. Writes results/nested_tuning_v3/ (the original
results/nested_tuning/ is left untouched).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
from sklearn.model_selection import GridSearchCV, ParameterGrid  # noqa: E402

from adsorption_reliability import analysis as A  # noqa: E402
from adsorption_reliability import nested as N  # noqa: E402

DATASET = "data/modeling_dataset_v3.csv"
OUT = ROOT / "results" / "nested_tuning_v3"
OUT.mkdir(parents=True, exist_ok=True)

config = A.load_config()
config["dataset_path"] = DATASET
df = A.load_dataset(config)
x = A.engineer_features(df)
y = df[config["target_column"]].to_numpy(dtype=float)
splits = A.build_splits(df, config)
models = ["elastic_net", "lightgbm", "mlp_regressor"]
t0 = time.time()

fixed_rows, tuned_rows, par_rows = [], [], []
for k, split in enumerate(splits, start=1):
    xtr, xte = x.iloc[split.train_index], x.iloc[split.test_index]
    ytr, yte = y[split.train_index], y[split.test_index]
    if split.regime == "group_exp":
        groups = df.iloc[split.train_index]["exp_id"].to_numpy()
    elif split.regime == "group_aut":
        groups = df.iloc[split.train_index]["aut_id"].to_numpy()
    else:
        groups = None
    for off, m in enumerate(models):
        base = {"regime": split.regime, "split_id": split.split_id, "model": m,
                "n_train": len(split.train_index), "n_test": len(split.test_index)}
        # fixed hyperparameters: same seed rule as analysis.run_rq1
        fitted = A.fit_model(m, xtr, ytr, config, random_state=int(config["random_state"]) + k + off)
        fixed_rows.append({**base, **A.regression_metrics(yte, fitted.predict(xte))})
        # nested tuning: same seed rule as nested.run_nested_tuning
        seed = int(config["random_state"]) + 10000 + k * 10 + off
        est, grid = N._nested_estimator(m, list(x.columns), seed, config)
        cv, fit_groups = N._inner_cv(split.regime, groups, seed)
        s = GridSearchCV(est, grid, scoring=N._rmse_scorer, cv=cv, n_jobs=-1, refit=True, error_score="raise")
        s.fit(xtr, ytr, groups=fit_groups)
        tuned_rows.append({**base, **A.regression_metrics(yte, s.best_estimator_.predict(xte)),
                           "inner_best_rmse": -float(s.best_score_), "n_candidates": len(list(ParameterGrid(grid)))})
        par_rows.append({**{k2: base[k2] for k2 in ("regime", "split_id", "model")},
                         "best_parameters_json": json.dumps(s.best_params_, sort_keys=True)})
        print(f"{split.split_id} {m}: fixed {fixed_rows[-1]['rmse']:.4f} tuned {tuned_rows[-1]['rmse']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(fixed_rows).to_csv(OUT / "fixed_fold_metrics.csv", index=False, lineterminator="\n")
    pd.DataFrame(tuned_rows).to_csv(OUT / "nested_fold_metrics.csv", index=False, lineterminator="\n")
    pd.DataFrame(par_rows).to_csv(OUT / "nested_best_parameters.csv", index=False, lineterminator="\n")

fixed, tuned = pd.DataFrame(fixed_rows), pd.DataFrame(tuned_rows)
summ_t, summ_f = A.summarize_metrics(tuned), A.summarize_metrics(fixed)
summ_t.to_csv(OUT / "nested_summary.csv", index=False, lineterminator="\n")
summ_f.to_csv(OUT / "fixed_summary.csv", index=False, lineterminator="\n")
A.generalization_gaps(summ_t).to_csv(OUT / "nested_generalization_gaps.csv", index=False, lineterminator="\n")
A.generalization_gaps(summ_f).to_csv(OUT / "fixed_generalization_gaps.csv", index=False, lineterminator="\n")
N._paired_comparison(tuned, fixed).to_csv(OUT / "nested_vs_fixed.csv", index=False, lineterminator="\n")
(OUT / "nested_manifest.json").write_text(json.dumps({
    "dataset_path": DATASET, "dataset_sha256": A.dataset_hash(ROOT / DATASET),
    "outer_split_count": len(splits), "outer_result_count": len(tuned), "runtime_s": round(time.time() - t0, 1),
    "fixed_reference": "refitted on the same data and outer splits (seed rule of analysis.run_rq1)",
}, indent=2), encoding="utf-8")
print("done", round(time.time() - t0), "s")

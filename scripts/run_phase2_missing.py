"""Phase-2 re-analysis: missing data, imputation sensitivity, and methods tables.

Writes to results/phase2/. Reuses the published pipeline building blocks without modifying them.

Part M  missingness audit (study-level structure, association with qe)
Part P  prediction under alternative missing-data strategies (repeated grouped CV)
Part N  null-feature audit under alternative strategies + SHAP null share stratified by pH reporting
Part T  methods tables (hyperparameters, engineered-feature formulas)

Usage:
  python scripts/run_phase2_missing.py --part M T P N [--quick]
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (SRC, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

warnings.filterwarnings("ignore")

import lightgbm  # noqa: E402
import shap  # noqa: E402
import sklearn  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.experimental import enable_iterative_imputer  # noqa: E402,F401
from sklearn.impute import IterativeImputer, SimpleImputer  # noqa: E402
from sklearn.linear_model import ElasticNet  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from adsorption_reliability.analysis import (  # noqa: E402
    ENGINEERED_FEATURE_FORMULAS,
    RAW_FEATURES,
    ClippedLogTargetRegressor,
    FittedModel,
    _normalize_importance,
    add_null_features,
    build_splits,
    coefficient_importance,
    engineer_features,
    load_config,
    load_dataset,
    permutation_importance_table,
)
from run_phase1_reanalysis import (  # noqa: E402
    baseline_predict,
    labels,
    lgbm_importance,
    metrics,
    repeated_splits,
    shap_full,
)

OUT = ROOT / "results" / "phase2"
INDICATORS = ["ph_missing", "temp_missing", "rpm_missing", "sa_missing"]
PH_FEATURES = ["ph", "ph_missing", "ph_x_temp", "ph_x_ce_log", "cd_x_ph", "cr_x_ph", "hg_x_ph"]
SA_FEATURES = ["sa", "sa_missing", "sa_log1p", "ce_over_sa", "cd_x_sa_log", "cr_x_sa_log", "hg_x_sa_log"]

# name: (imputer, dropped features, row subset, models allowed)
STRATEGIES = {
    "S1_median_ind": ("median", [], None, None),
    "S2_median_noind": ("median", INDICATORS, None, None),
    "S3_mice_ind": ("mice", [], None, None),
    "S4_mice_noind": ("mice", INDICATORS, None, None),
    "S5_native_ind": ("native", [], None, ["lightgbm"]),
    "S6_native_noind": ("native", INDICATORS, None, ["lightgbm"]),
    "S7_drop_ph": ("median", PH_FEATURES, None, None),
    "S8_drop_sa": ("median", SA_FEATURES, None, None),
    "S9_drop_ph_sa": ("median", PH_FEATURES + SA_FEATURES, None, None),
    "S10_ph_reported_subset": ("median", ["ph_missing"], "ph_reported", None),
    "S11_complete_case": ("median", ["ph_missing", "sa_missing"], "complete_case", None),
}


def _save(frame: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / name, index=False, lineterminator="\n")


def build_estimator(model_name: str, features: list[str], config: dict, rs: int, imputer: str):
    params = dict(config["models"][model_name])
    if model_name == "elastic_net":
        model, scale = ElasticNet(random_state=rs, **params), True
    elif model_name == "lightgbm":
        model, scale = LGBMRegressor(random_state=rs, **params), False
    else:
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
        model, scale = MLPRegressor(random_state=rs, **params), True
    steps = []
    if imputer == "median":
        steps.append(("imputer", SimpleImputer(strategy="median")))
    elif imputer == "mice":
        steps.append(("imputer", IterativeImputer(max_iter=10, random_state=rs, skip_complete=True, keep_empty_features=True)))
    elif imputer == "native":
        if model_name != "lightgbm":
            raise ValueError("native NaN handling only for LightGBM")
    if scale:
        steps.append(("scaler", StandardScaler()))
    inner = Pipeline(steps) if steps else "passthrough"
    pre = ColumnTransformer([("num", inner, features)], remainder="drop", verbose_feature_names_out=True)
    pipe = Pipeline([("preprocessor", pre), ("model", model)])
    tt = config["target_transform"]
    return ClippedLogTargetRegressor(pipe, clip_quantile=float(tt["clip_quantile"]),
                                     max_log_prediction=float(tt["max_log_prediction"]))


def fit(model_name, x_train, y_train, config, rs, imputer) -> FittedModel:
    est = build_estimator(model_name, list(x_train.columns), config, rs, imputer)
    est.fit(x_train, y_train)
    return FittedModel(model_name, est, list(x_train.columns))


def subset_mask(df: pd.DataFrame, subset) -> np.ndarray:
    if subset is None:
        return np.ones(len(df), dtype=bool)
    if subset == "ph_reported":
        return df["ph"].notna().to_numpy()
    if subset == "complete_case":
        return (df["ph"].notna() & df["sa"].notna()).to_numpy()
    raise ValueError(subset)


# --------------------------------------------------------------------------
def part_m(df: pd.DataFrame) -> None:
    rows = []
    g = df.groupby("aut_id")
    for col in ["ph", "sa", "temp", "rpm"]:
        frac = g[col].apply(lambda s: s.isna().mean())
        miss = df[col].isna()
        u = mannwhitneyu(np.log1p(df.loc[miss, "qe"]), np.log1p(df.loc[~miss, "qe"])) if 0 < miss.sum() < len(df) else None
        # share of indicator variance explained by study membership (eta^2 of the 0/1 indicator on aut_id)
        ind = miss.astype(float)
        between = (g.size() * (ind.groupby(df["aut_id"]).mean() - ind.mean()) ** 2).sum()
        total = ((ind - ind.mean()) ** 2).sum()
        rows.append({
            "variable": col, "row_missing_pct": 100 * miss.mean(),
            "studies_all_missing": int((frac == 1).sum()), "studies_partial": int(((frac > 0) & (frac < 1)).sum()),
            "studies_complete": int((frac == 0).sum()),
            "eta2_indicator_by_study": float(between / total) if total > 0 else np.nan,
            "median_qe_missing": float(df.loc[miss, "qe"].median()) if miss.any() else np.nan,
            "median_qe_observed": float(df.loc[~miss, "qe"].median()),
            "mannwhitney_p_log_qe": float(u.pvalue) if u is not None else np.nan,
        })
    _save(pd.DataFrame(rows), "M_missingness_summary.csv")
    per_study = pd.DataFrame({c: g[c].apply(lambda s: s.isna().mean()) for c in ["ph", "sa", "temp", "rpm"]})
    per_study["n_rows"] = g.size()
    lab = labels(df)
    per_study["metals"] = lab.groupby(df["aut_id"])["metal"].apply(lambda s: ";".join(sorted(s.unique())))
    _save(per_study.reset_index(), "M_missingness_by_study.csv")
    # metal composition of pH-reporting vs non-reporting studies
    comp = (lab.assign(ph_reported=df["ph"].notna()).groupby(["ph_reported", "metal"]).size()
            .rename("n_rows").reset_index())
    _save(comp, "M_metal_by_ph_reporting.csv")
    print("[M] done", flush=True)


def part_t(config: dict) -> None:
    rows = []
    for model, params in config["models"].items():
        for k, v in params.items():
            rows.append({"model": model, "hyperparameter": k, "value": json.dumps(v)})
    rows += [{"model": "all", "hyperparameter": "target_transform", "value": "log1p(clip(qe, 0, q99.5 of training fold))"},
             {"model": "all", "hyperparameter": "prediction_cap", "value": "expm1(4.0) = 53.6 mg/g"},
             {"model": "elastic_net/mlp", "hyperparameter": "scaling", "value": "StandardScaler fit on training fold"},
             {"model": "all", "hyperparameter": "imputation", "value": "median of training fold"}]
    _save(pd.DataFrame(rows), "T_hyperparameters.csv")
    feats = [{"feature": f, "kind": "raw", "definition": f} for f in RAW_FEATURES]
    feats += [{"feature": f, "kind": "engineered", "definition": d} for f, d in ENGINEERED_FEATURE_FORMULAS.items()]
    _save(pd.DataFrame(feats), "T_feature_definitions.csv")
    print("[T] done", flush=True)


def part_p(config: dict, df: pd.DataFrame, n_repeats: int, strategies: list[str]) -> None:
    x_all = engineer_features(df)
    y_all = df[config["target_column"]].to_numpy(dtype=float)
    lab_all = labels(df)
    rows, oof_rows = [], []
    for sname in strategies:
        imputer, drop, subset, allowed = STRATEGIES[sname]
        mask = subset_mask(df, subset)
        d = df.loc[mask].reset_index(drop=True)
        x = x_all.loc[mask].drop(columns=[c for c in drop if c in x_all.columns]).reset_index(drop=True)
        y, lab = y_all[mask], lab_all.loc[mask].reset_index(drop=True)
        models = allowed or ["elastic_net", "lightgbm", "mlp_regressor"]
        n_studies = d["aut_id"].nunique()
        t0 = time.time()
        for regime in ["random_cv", "group_exp", "group_aut"]:
            if regime == "group_aut" and n_studies < 5:
                continue
            for r, k, tr, te in repeated_splits(d, regime, n_repeats, int(config["random_state"])):
                preds = {}
                for off, m in enumerate(models):
                    fitted = fit(m, x.iloc[tr], y[tr], config, int(config["random_state"]) + 100 * r + 10 * k + off, imputer)
                    preds[m] = fitted.predict(x.iloc[te])
                preds["baseline_metal_polymer"] = baseline_predict(lab.iloc[tr], lab.iloc[te], y[tr], "metal_polymer_logmean")
                for name, p in preds.items():
                    rows.append({"strategy": sname, "regime": regime, "repeat": r, "fold": k, "model": name,
                                 "n_rows": len(d), "n_studies": n_studies, **metrics(y[te], p)})
                    oof_rows.append(pd.DataFrame({"strategy": sname, "regime": regime, "repeat": r, "model": name,
                                                  "y_true": y[te], "y_pred": p}))
        print(f"[P] {sname} done in {time.time() - t0:.0f}s", flush=True)
    folds = pd.DataFrame(rows)
    _save(folds, "P_fold_metrics.csv")
    oof = pd.concat(oof_rows, ignore_index=True)
    pooled = (oof.groupby(["strategy", "regime", "repeat", "model"])
              .apply(lambda g: pd.Series(metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy())), include_groups=False)
              .reset_index())
    summ = pooled.groupby(["strategy", "regime", "model"], as_index=False).agg(
        **{f"pooled_{c}_{s}": (c, s) for c in ["r2", "rmse", "r2_log", "rmse_log"] for s in ["mean", "std"]})
    base = summ.loc[summ["model"] == "baseline_metal_polymer", ["strategy", "regime", "pooled_rmse_log_mean"]]
    summ = summ.merge(base.rename(columns={"pooled_rmse_log_mean": "b"}), on=["strategy", "regime"])
    summ["skill_log_vs_baseline"] = 1 - summ["pooled_rmse_log_mean"] / summ["b"]
    summ = summ.drop(columns="b")
    _save(summ, "P_pooled_summary.csv")


def part_n(config: dict, source: pd.DataFrame, null_seeds: list[int], strategies: list[str]) -> None:
    long_rows, strat_rows = [], []
    for sname in strategies:
        imputer, drop, subset, allowed = STRATEGIES[sname]
        if subset is not None:
            print(f"[N] {sname} skipped (row-subset strategies are evaluated in Part P only)", flush=True)
            continue
        t0 = time.time()
        for seed in null_seeds:
            cfg = copy.deepcopy(config)
            cfg["null_features"]["seed"] = int(seed)
            df, null_names = add_null_features(source, cfg)
            x = engineer_features(df, null_names).drop(columns=drop, errors="ignore")
            y = df[config["target_column"]].to_numpy(dtype=float)
            ph_rep = df["ph"].notna().to_numpy()
            counts: dict[str, int] = {}
            for number, split in enumerate(build_splits(df, config), start=1):
                if counts.get(split.regime, 0) >= 5:
                    continue
                counts[split.regime] = counts.get(split.regime, 0) + 1
                tr, te = split.train_index, split.test_index
                xtr, xte, ytr, yte = x.iloc[tr], x.iloc[te], y[tr], y[te]
                rs = int(config["random_state"]) + 1000 + number
                prs = int(config["random_state"]) + number
                for off, m in enumerate(allowed or ["elastic_net", "lightgbm"]):
                    fitted = fit(m, xtr, ytr, config, rs + off, imputer)
                    if m == "elastic_net":
                        methods = [("EN_coefficient", coefficient_importance(fitted)),
                                   ("EN_permutation", permutation_importance_table(fitted, xte, yte, prs))]
                    else:
                        methods = [("LGBM_split", lgbm_importance(fitted, "split")),
                                   ("LGBM_gain", lgbm_importance(fitted, "gain")),
                                   ("LGBM_permutation", permutation_importance_table(fitted, xte, yte, prs)),
                                   ("LGBM_SHAP", shap_full(fitted, xte))]
                        # SHAP null share stratified by whether the test row's study reported pH
                        tf = fitted.transformed_frame(xte)
                        sv = np.abs(np.asarray(shap.TreeExplainer(fitted.model_step).shap_values(tf), dtype=float))
                        names = [c.removeprefix("num__") for c in tf.columns]
                        is_null = np.array([n.startswith("null_") for n in names])
                        is_grp = np.array([n in ("null_study_random_effect", "null_exp_random_effect") for n in names])
                        for stratum, rmask in [("ph_reported", ph_rep[te]), ("ph_not_reported", ~ph_rep[te])]:
                            if rmask.sum() < 5:
                                continue
                            imp = sv[rmask].mean(axis=0)
                            strat_rows.append({"strategy": sname, "null_seed": seed, "regime": split.regime,
                                               "split_id": split.split_id, "stratum": stratum, "n_rows": int(rmask.sum()),
                                               "null_share": float(imp[is_null].sum() / imp.sum()),
                                               "group_null_share": float(imp[is_grp].sum() / imp.sum())})
                    for name, frame in methods:
                        long_rows.append(frame.assign(strategy=sname, method=name, regime=split.regime,
                                                      split_id=split.split_id, null_seed=seed))
        print(f"[N] {sname} done in {time.time() - t0:.0f}s", flush=True)
    imp = pd.concat(long_rows, ignore_index=True)
    _save(imp, "N_importance_by_split_long.csv")
    keys = ["strategy", "method", "regime", "null_seed", "split_id"]

    def rec(g):
        o = g.sort_values("importance_share", ascending=False)
        isn = o["feature_type"] == "null"
        thr = float(o.loc[isn, "importance_share"].max())
        return pd.Series({
            "null_share": float(o.loc[isn, "importance_share"].sum()),
            "group_null_share": float(o.loc[o["null_type"] == "group_aware_random", "importance_share"].sum()),
            "noise_null_share": float(o.loc[o["null_type"].isin(["random_noise", "permuted_real"]), "importance_share"].sum()),
            "top10_null_fraction": float(isn.head(10).mean()),
            "indicator_share": float(o.loc[o["feature"].isin(INDICATORS), "importance_share"].sum()),
            "n_real_above_max_null": int((o.loc[~isn, "importance_share"] > thr).sum()),
        })

    split_rel = imp.groupby(keys).apply(rec, include_groups=False).reset_index()
    _save(split_rel, "N_split_reliability.csv")
    _save(split_rel.groupby(["strategy", "method", "regime"], as_index=False).mean(numeric_only=True)
          .drop(columns="null_seed"), "N_reliability_summary.csv")
    real = imp.loc[imp["feature_type"] == "real"]
    grp = real.groupby(keys + ["mechanism_group"], as_index=False)["importance_share"].sum()
    grp["share_of_real"] = grp["importance_share"] / grp.groupby(keys)["importance_share"].transform("sum")
    _save(grp.groupby(["strategy", "method", "regime", "mechanism_group"], as_index=False)["share_of_real"].mean(),
          "N_mechanism_group_sum_shares.csv")
    if strat_rows:
        s = pd.DataFrame(strat_rows)
        _save(s, "N_shap_null_by_ph_stratum_split.csv")
        _save(s.groupby(["strategy", "regime", "stratum"], as_index=False)
              .agg(null_share=("null_share", "mean"), group_null_share=("group_null_share", "mean"),
                   n_rows=("n_rows", "mean")), "N_shap_null_by_ph_stratum.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=["M", "T", "P", "N"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--strategies", nargs="+", default=None)
    ap.add_argument("--dataset", default=None, help="dataset path relative to the repository root")
    ap.add_argument("--out", default=None, help="output directory relative to the repository root")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = ROOT / args.out
    config = load_config()
    if args.dataset:
        config["dataset_path"] = args.dataset
    df = load_dataset(config)
    n_rep = 1 if args.quick else 10
    seeds = [31415] if args.quick else [31415, 1, 2, 3, 4]
    p_strats = args.strategies or list(STRATEGIES)
    n_strats = args.strategies or ["S1_median_ind", "S2_median_noind", "S3_mice_ind", "S5_native_ind", "S6_native_noind", "S7_drop_ph"]
    t0 = time.time()
    if "M" in args.part:
        part_m(df)
    if "T" in args.part:
        part_t(config)
    if "P" in args.part:
        part_p(config, df, n_rep, p_strats)
    if "N" in args.part:
        part_n(config, df, seeds, n_strats)
    man = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
           "scikit_learn": sklearn.__version__, "lightgbm": lightgbm.__version__, "shap": shap.__version__,
           "parts": args.part, "quick": args.quick, "cv_repeats": n_rep, "null_seeds": seeds,
           "runtime_s": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"manifest_{'_'.join(args.part)}.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()

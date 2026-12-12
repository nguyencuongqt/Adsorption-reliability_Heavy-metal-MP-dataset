"""Phase-3 re-analysis: more model paradigms and explainers (real data, v2 by default).

Does NOT modify the published pipeline. Writes everything to results/phase3/.

Part C (interpretation, same 15 splits as the published RQ2, several null-feature seeds):
  * Models: LightGBM (reference), Random Forest, CatBoost, GPBoost with a study random effect
    (mixed-effects boosting: the study fingerprint is modelled explicitly, not by the trees).
  * Explainers: native importance (LGBM split/gain, RF impurity, CatBoost PredictionValuesChange,
    GPBoost gain), SHAP, held-out permutation, and a Boruta-style shadow-feature test (RF).
  * Null controls: the 7 published nulls plus two collinear proxies (noisy copies of log ce and pH),
    which are reported separately from the independent nulls.

Part D (prediction): repeated group partitions for the same models plus GPBoost with nested
study/experiment random effects; pooled OOF metrics, log scale, skill vs the simple baselines.

Preprocessing is the published one (median imputation + missingness indicators, log1p target
clipped at the 99.5% quantile, predictions capped at expm1(4)).

Usage:
  python scripts/run_phase3_models.py --part C
  python scripts/run_phase3_models.py --part D
  python scripts/run_phase3_models.py --quick
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import catboost  # noqa: E402
import gpboost as gpb  # noqa: E402
import lightgbm  # noqa: E402
import shap  # noqa: E402
import sklearn  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.metrics import mean_squared_error  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from adsorption_reliability.analysis import (  # noqa: E402
    _normalize_importance,
    add_null_features,
    build_splits,
    engineer_features,
    fit_model,
    load_config,
    load_dataset,
)
from run_phase1_reanalysis import (  # noqa: E402
    baseline_predict,
    labels,
    lgbm_importance,
    metrics,
    repeated_splits,
    shap_full,
)

OUT = ROOT / "results" / "phase3"
PROXIES = ["null_proxy_ce", "null_proxy_ph"]
RF_PARAMS = {"n_estimators": 300, "max_features": 0.5, "min_samples_leaf": 3, "n_jobs": -1}
CB_PARAMS = {"iterations": 500, "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 3.0, "verbose": 0,
             "thread_count": -1, "allow_writing_files": False}


def _save(frame: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / name, index=False, lineterminator="\n")


def gp_params(config: dict, seed: int) -> dict:
    lg = config["models"]["lightgbm"]
    return {"learning_rate": lg["learning_rate"], "num_leaves": lg["num_leaves"],
            # GPBoost does not allow row bagging; column subsampling is kept as in LightGBM
            "min_data_in_leaf": lg["min_child_samples"], "feature_fraction": lg["colsample_bytree"],
            "lambda_l2": lg["reg_lambda"], "verbose": -1, "seed": seed, "num_threads": 4}


# --------------------------------------------------------------------------
# Generic fitted model (median imputation fitted on train, clipped log target)
# --------------------------------------------------------------------------
class Fitted:
    def __init__(self, kind: str, model, cols: list[str], medians: pd.Series, gp_model=None):
        self.kind, self.model, self.cols, self.medians, self.gp_model = kind, model, cols, medians, gp_model

    def matrix(self, x: pd.DataFrame) -> pd.DataFrame:
        return x[self.cols].fillna(self.medians).fillna(0.0)

    def predict_log(self, x: pd.DataFrame, groups: np.ndarray | None = None) -> np.ndarray:
        xm = self.matrix(x).to_numpy(dtype=float)
        if self.kind.startswith("gpboost"):
            p = self.model.predict(data=xm, group_data_pred=groups, predict_var=False,
                                   pred_latent=False)["response_mean"]
        else:
            p = self.model.predict(xm)
        p = np.nan_to_num(np.asarray(p, dtype=float), nan=0.0, posinf=4.0, neginf=0.0)
        return np.clip(p, 0.0, 4.0)

    def predict(self, x: pd.DataFrame, groups: np.ndarray | None = None) -> np.ndarray:
        return np.expm1(self.predict_log(x, groups))


def log_target(y: np.ndarray, q: float) -> np.ndarray:
    return np.log1p(np.clip(y, 0.0, max(float(np.quantile(y, q)), 0.0)))


def fit_other(kind: str, xtr: pd.DataFrame, ytr: np.ndarray, config: dict, seed: int,
              groups_tr: np.ndarray | None = None) -> Fitted:
    cols = list(xtr.columns)
    med = xtr.median(numeric_only=True)
    xm = xtr[cols].fillna(med).fillna(0.0).to_numpy(dtype=float)
    yt = log_target(ytr, float(config["target_transform"]["clip_quantile"]))
    if kind == "random_forest":
        m = RandomForestRegressor(random_state=seed, **RF_PARAMS).fit(xm, yt)
        return Fitted(kind, m, cols, med)
    if kind == "catboost":
        m = catboost.CatBoostRegressor(random_seed=seed, **CB_PARAMS).fit(xm, yt)
        return Fitted(kind, m, cols, med)
    if kind.startswith("gpboost"):
        # Number of boosting rounds chosen by an inner study-grouped CV with early stopping
        # (GPBoost overfits badly with a fixed 300 rounds because the residual variance is tiny).
        study = groups_tr if np.ndim(groups_tr) == 1 else groups_tr[:, 0]
        params = gp_params(config, seed)
        max_rounds = int(config["models"]["lightgbm"]["n_estimators"])
        folds = list(GroupKFold(n_splits=4).split(xm, groups=study))
        cvres = gpb.cv(params=params, train_set=gpb.Dataset(xm, yt),
                       gp_model=gpb.GPModel(group_data=groups_tr, likelihood="gaussian"),
                       num_boost_round=max_rounds, folds=folds, early_stopping_rounds=20,
                       metric="mse", use_gp_model_for_validation=True, verbose_eval=False)
        n_rounds = max(int(len(next(iter(cvres.values())))), 1)
        gp = gpb.GPModel(group_data=groups_tr, likelihood="gaussian")
        booster = gpb.train(params=params, train_set=gpb.Dataset(xm, yt), gp_model=gp, num_boost_round=n_rounds)
        out = Fitted(kind, booster, cols, med, gp_model=gp)
        out.n_rounds = n_rounds
        return out
    raise ValueError(kind)


# --------------------------------------------------------------------------
# Importance helpers
# --------------------------------------------------------------------------
def tag(frame: pd.DataFrame) -> pd.DataFrame:
    out = _normalize_importance(frame)
    proxy = out["feature"].isin(PROXIES)
    out.loc[proxy, "null_type"] = "collinear_proxy"
    out.loc[proxy, "feature_type"] = "proxy"
    out.loc[proxy, "mechanism_group"] = "proxy"
    return out


def native_importance(f: Fitted) -> pd.DataFrame:
    if f.kind == "random_forest":
        v = f.model.feature_importances_
    elif f.kind == "catboost":
        v = f.model.get_feature_importance()  # PredictionValuesChange
    else:
        v = f.model.feature_importance(importance_type="gain")
    return tag(pd.DataFrame({"feature": f.cols, "importance": np.asarray(v, dtype=float)}))


def shap_importance(f: Fitted, x: pd.DataFrame) -> pd.DataFrame:
    xm = f.matrix(x)
    if f.kind == "random_forest":
        v = shap.TreeExplainer(f.model).shap_values(xm.to_numpy(dtype=float), check_additivity=False)
    elif f.kind == "catboost":
        v = f.model.get_feature_importance(catboost.Pool(xm.to_numpy(dtype=float)), type="ShapValues")[:, :-1]
    else:  # tree (fixed-effect) part of GPBoost
        v = f.model.predict(data=xm.to_numpy(dtype=float), pred_contrib=True, ignore_gp_model=True)[:, :-1]
    return tag(pd.DataFrame({"feature": f.cols, "importance": np.abs(np.asarray(v, dtype=float)).mean(axis=0)}))


def permutation(f: Fitted, x: pd.DataFrame, y: np.ndarray, rng: np.random.Generator,
                groups: np.ndarray | None = None, repeats: int = 5) -> pd.DataFrame:
    """Held-out permutation importance: RMSE increase on the qe scale (as published)."""
    def rmse(xx):
        return float(np.sqrt(mean_squared_error(y, f.predict(xx, groups))))
    base = rmse(x)
    vals = []
    for c in f.cols:
        d = []
        for _ in range(repeats):
            xs = x.copy()
            xs[c] = x[c].to_numpy()[rng.permutation(len(x))]
            d.append(rmse(xs) - base)
        vals.append(float(np.mean(d)))
    return tag(pd.DataFrame({"feature": f.cols, "importance": vals}))


def boruta_rf(xtr: pd.DataFrame, ytr: np.ndarray, config: dict, seed: int, n_iter: int) -> pd.DataFrame:
    """Boruta-style shadow test: each feature vs the best of all column-wise permuted shadows."""
    rng = np.random.default_rng(seed)
    med = xtr.median(numeric_only=True)
    xm = xtr.fillna(med).fillna(0.0).to_numpy(dtype=float)
    yt = log_target(ytr, float(config["target_transform"]["clip_quantile"]))
    hits = np.zeros(xm.shape[1], dtype=int)
    for it in range(n_iter):
        shadow = np.column_stack([rng.permutation(col) for col in xm.T])
        rf = RandomForestRegressor(n_estimators=100, max_features=0.5, min_samples_leaf=3, n_jobs=-1,
                                   random_state=seed + it).fit(np.hstack([xm, shadow]), yt)
        imp = rf.feature_importances_
        hits += imp[: xm.shape[1]] > imp[xm.shape[1]:].max()
    pvals = [binomtest(int(h), n_iter, 0.5, alternative="greater").pvalue for h in hits]
    out = tag(pd.DataFrame({"feature": list(xtr.columns), "importance": hits.astype(float)}))
    out["hits"] = hits
    out["confirmed"] = np.asarray(pvals) < 0.05
    return out


# --------------------------------------------------------------------------
# Part C
# --------------------------------------------------------------------------
def add_proxies(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 777)
    out = df.copy()
    ce = np.log1p(pd.to_numeric(out["ce"], errors="coerce").clip(lower=0))
    out["null_proxy_ce"] = ce + rng.normal(scale=0.5 * float(np.nanstd(ce)), size=len(out))
    ph = pd.to_numeric(out["ph"], errors="coerce")
    out["null_proxy_ph"] = ph + rng.normal(scale=0.5 * float(np.nanstd(ph)), size=len(out))
    return out


def run_part_c(config: dict, source: pd.DataFrame, null_seeds: list[int], boruta_iter: int, out_rows_cb=None) -> None:
    long_rows, boruta_rows, re_rows, timing = [], [], [], {}
    aut_codes = {a: i for i, a in enumerate(sorted(source["aut_id"].unique()))}
    for seed in null_seeds:
        cfg = copy.deepcopy(config)
        cfg["null_features"]["seed"] = int(seed)
        df, null_names = add_null_features(source, cfg)
        df = add_proxies(df, seed)
        x = engineer_features(df, null_names + PROXIES)
        y = df[config["target_column"]].to_numpy(dtype=float)
        g_all = df["aut_id"].map(aut_codes).to_numpy()
        counts: dict[str, int] = {}
        for number, split in enumerate(build_splits(df, config), start=1):
            if counts.get(split.regime, 0) >= 5:
                continue
            counts[split.regime] = counts.get(split.regime, 0) + 1
            tr, te = split.train_index, split.test_index
            xtr, xte, ytr, yte = x.iloc[tr], x.iloc[te], y[tr], y[te]
            rs = int(config["random_state"]) + 1000 + number
            rng = np.random.default_rng(seed * 1000 + number)
            methods = []

            t = time.time()
            lg = fit_model("lightgbm", xtr, ytr, config, random_state=rs + 1)
            methods += [("LGBM_split", tag(lgbm_importance(lg, "split")[["feature", "importance"]])),
                        ("LGBM_gain", tag(lgbm_importance(lg, "gain")[["feature", "importance"]])),
                        ("LGBM_SHAP", tag(shap_full(lg, xte)[["feature", "importance"]]))]
            timing["lightgbm"] = timing.get("lightgbm", 0) + time.time() - t

            for kind, prefix in [("random_forest", "RF"), ("catboost", "CB"), ("gpboost_aut", "GPB")]:
                t = time.time()
                f = fit_other(kind, xtr, ytr, config, rs + 3, groups_tr=g_all[tr])
                gte = g_all[te] if kind.startswith("gpboost") else None
                methods += [(f"{prefix}_native", native_importance(f)),
                            (f"{prefix}_SHAP", shap_importance(f, xte)),
                            (f"{prefix}_permutation", permutation(f, xte, yte, rng, groups=gte))]
                if kind.startswith("gpboost"):
                    cov = f.gp_model.get_cov_pars()
                    err, re_var = float(cov.iloc[0, 0]), float(cov.iloc[0, 1])
                    re_rows.append({"regime": split.regime, "split_id": split.split_id, "null_seed": seed,
                                    "n_rounds": f.n_rounds,
                                    "error_var": err, "study_re_var": re_var, "icc_study": re_var / (re_var + err)})
                timing[kind] = timing.get(kind, 0) + time.time() - t

            if boruta_iter > 0:
                t = time.time()
                b = boruta_rf(xtr, ytr, config, rs + 5, boruta_iter)
                boruta_rows.append(b.assign(regime=split.regime, split_id=split.split_id, null_seed=seed))
                methods.append(("RF_Boruta_hits", b[["feature", "importance", "importance_share", "mechanism_group",
                                                     "null_type", "feature_type"]]))
                timing["boruta"] = timing.get("boruta", 0) + time.time() - t

            for name, frame in methods:
                long_rows.append(frame.assign(method=name, regime=split.regime, split_id=split.split_id,
                                              null_seed=seed))
            print(f"[C] seed {seed} {split.split_id} done", flush=True)
        imp_partial = pd.concat(long_rows, ignore_index=True)
        _save(imp_partial, "C_importance_by_split_long.csv")  # checkpoint after each seed
    print("[C] timing (s):", {k: round(v) for k, v in timing.items()}, flush=True)

    imp = pd.concat(long_rows, ignore_index=True)
    _save(imp, "C_importance_by_split_long.csv")
    if re_rows:
        re = pd.DataFrame(re_rows)
        _save(re, "C_gpboost_random_effect_by_split.csv")
        _save(re.groupby("regime", as_index=False).mean(numeric_only=True).drop(columns="null_seed"),
              "C_gpboost_random_effect_summary.csv")
    if boruta_rows:
        bor = pd.concat(boruta_rows, ignore_index=True)
        _save(bor, "C_boruta_by_split.csv")
        bsum = (bor.groupby(["regime", "null_seed", "split_id"])
                .apply(lambda g: pd.Series({
                    "n_real_confirmed": int(g.loc[g["feature_type"] == "real", "confirmed"].sum()),
                    "n_null_confirmed": int(g.loc[g["feature_type"] == "null", "confirmed"].sum()),
                    "null_study_confirmed": bool(g.loc[g["feature"] == "null_study_random_effect", "confirmed"].any()),
                    "null_exp_confirmed": bool(g.loc[g["feature"] == "null_exp_random_effect", "confirmed"].any()),
                    "n_pure_noise_confirmed": int(g.loc[g["null_type"].isin(["random_noise", "permuted_real"]),
                                                        "confirmed"].sum()),
                    "proxies_confirmed": int(g.loc[g["feature_type"] == "proxy", "confirmed"].sum())}),
                    include_groups=False).reset_index())
        _save(bsum, "C_boruta_split_summary.csv")
        _save(bsum.groupby("regime", as_index=False).mean(numeric_only=True).drop(columns="null_seed"),
              "C_boruta_summary.csv")
        rate = (bor.groupby(["regime", "feature", "feature_type", "null_type"], as_index=False)
                .agg(confirm_rate=("confirmed", "mean"), mean_hits=("hits", "mean")))
        _save(rate.sort_values(["regime", "confirm_rate"], ascending=[True, False]), "C_boruta_confirm_rate.csv")
    summarise_c(imp)


def summarise_c(imp: pd.DataFrame) -> None:
    keys = ["method", "regime", "null_seed", "split_id"]

    def rec(g: pd.DataFrame) -> pd.Series:
        o = g.sort_values("importance_share", ascending=False)
        is_null = o["feature_type"] == "null"
        thr = float(o.loc[is_null, "importance_share"].max())
        return pd.Series({
            "null_share": float(o.loc[is_null, "importance_share"].sum()),
            "null_share_random_noise": float(o.loc[o["null_type"] == "random_noise", "importance_share"].sum()),
            "null_share_permuted_real": float(o.loc[o["null_type"] == "permuted_real", "importance_share"].sum()),
            "null_share_group_aware": float(o.loc[o["null_type"] == "group_aware_random", "importance_share"].sum()),
            "study_null_share": float(o.loc[o["feature"] == "null_study_random_effect", "importance_share"].sum()),
            "proxy_share": float(o.loc[o["feature_type"] == "proxy", "importance_share"].sum()),
            "top10_null_fraction": float(is_null.head(10).mean()),
            "n_real_above_max_null": int((o.loc[o["feature_type"] == "real", "importance_share"] > thr).sum()),
            "ce_log1p_over_proxy": float(o.loc[o["feature"] == "ce_log1p", "importance_share"].sum()
                                         / max(o.loc[o["feature"] == "null_proxy_ce", "importance_share"].sum(), 1e-12)),
        })

    split_rel = imp.groupby(keys).apply(rec, include_groups=False).reset_index()
    _save(split_rel, "C_split_reliability.csv")
    stab = []
    for (m, r, s), g in imp.loc[imp["feature_type"] == "real"].groupby(["method", "regime", "null_seed"]):
        pv = g.pivot_table(index="feature", columns="split_id", values="importance_share", fill_value=0.0)
        cors = [pv[a].corr(pv[b], method="spearman") for a, b in itertools.combinations(pv.columns, 2)]
        stab.append({"method": m, "regime": r, "null_seed": s, "rank_stability": float(np.nanmean(cors))})
    stab = pd.DataFrame(stab)
    agg = {c: (c, "mean") for c in split_rel.columns if c not in keys}
    summ = (split_rel.groupby(["method", "regime"], as_index=False).agg(**agg)
            .merge(stab.groupby(["method", "regime"], as_index=False)["rank_stability"].mean(), on=["method", "regime"]))
    _save(summ, "C_method_reliability_summary.csv")
    _save(summ.groupby("method", as_index=False).mean(numeric_only=True), "C_method_reliability_avg_regimes.csv")
    per_null = (imp.loc[imp["feature_type"] != "real"]
                .groupby(["method", "regime", "feature", "null_type"], as_index=False)
                .agg(share_mean=("importance_share", "mean")))
    _save(per_null, "C_null_share_by_control.csv")
    real = imp.loc[imp["feature_type"] == "real"]
    grp = real.groupby(keys + ["mechanism_group"], as_index=False)["importance_share"].sum()
    grp["share_of_real"] = grp["importance_share"] / grp.groupby(keys)["importance_share"].transform("sum")
    _save(grp.groupby(["method", "mechanism_group"], as_index=False)["share_of_real"].mean()
          .sort_values(["method", "share_of_real"], ascending=[True, False]), "C_mechanism_group_avg_regimes.csv")


# --------------------------------------------------------------------------
# Part D
# --------------------------------------------------------------------------
def run_part_d(config: dict, df: pd.DataFrame, n_repeats: int) -> None:
    x = engineer_features(df)
    y = df[config["target_column"]].to_numpy(dtype=float)
    lab = labels(df)
    aut = df["aut_id"].map({a: i for i, a in enumerate(sorted(df["aut_id"].unique()))}).to_numpy()
    exp = df["exp_id"].map({a: i for i, a in enumerate(sorted(df["exp_id"].unique()))}).to_numpy()
    nested = np.column_stack([aut, exp])
    baselines = ["train_mean", "metal_logmean", "metal_polymer_logmean"]
    fold_rows, oof_rows = [], []
    for regime in ["random_cv", "group_exp", "group_aut"]:
        t0 = time.time()
        for r, k, tr, te in repeated_splits(df, regime, n_repeats, int(config["random_state"])):
            seed = int(config["random_state"]) + 100 * r + 10 * k
            preds = {"lightgbm": fit_model("lightgbm", x.iloc[tr], y[tr], config, random_state=seed + 1).predict(x.iloc[te])}
            for kind in ["random_forest", "catboost"]:
                preds[kind] = fit_other(kind, x.iloc[tr], y[tr], config, seed + 3).predict(x.iloc[te])
            f = fit_other("gpboost_aut", x.iloc[tr], y[tr], config, seed + 5, groups_tr=aut[tr])
            preds["gpboost_aut"] = f.predict(x.iloc[te], aut[te])
            f = fit_other("gpboost_aut_exp", x.iloc[tr], y[tr], config, seed + 7, groups_tr=nested[tr])
            preds["gpboost_aut_exp"] = f.predict(x.iloc[te], nested[te])
            for b in baselines:
                preds[b] = baseline_predict(lab.iloc[tr], lab.iloc[te], y[tr], b)
            for name, p in preds.items():
                fold_rows.append({"regime": regime, "repeat": r, "fold": k, "model": name, **metrics(y[te], p)})
                oof_rows.append(pd.DataFrame({"regime": regime, "repeat": r, "fold": k, "model": name, "row": te,
                                              "aut_id": df["aut_id"].iloc[te].to_numpy(),
                                              "y_true": y[te], "y_pred": p}))
        print(f"[D] {regime} done in {time.time() - t0:.0f}s", flush=True)
    folds = pd.DataFrame(fold_rows)
    oof = pd.concat(oof_rows, ignore_index=True)
    _save(folds, "D_fold_metrics.csv")
    _save(oof, "D_oof_predictions.csv")
    pooled = (oof.groupby(["regime", "repeat", "model"])
              .apply(lambda g: pd.Series(metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy())), include_groups=False)
              .reset_index())
    _save(pooled, "D_pooled_by_repeat.csv")
    ps = pooled.groupby(["regime", "model"], as_index=False).agg(
        **{f"pooled_{c}_{s}": (c, s) for c in ["r2", "rmse", "r2_log", "rmse_log"] for s in ["mean", "std"]})
    for scale in ["rmse", "rmse_log"]:
        best = ps.loc[ps["model"].isin(baselines)].groupby("regime")[f"pooled_{scale}_mean"].min().rename("b")
        ps = ps.merge(best, on="regime")
        ps[f"skill_{scale}_vs_best_baseline"] = 1 - ps[f"pooled_{scale}_mean"] / ps["b"]
        ps = ps.drop(columns="b")
    _save(ps, "D_pooled_summary.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--part", choices=["C", "D", "CD"], default="CD")
    ap.add_argument("--dataset", default="data/modeling_dataset_v3.csv")
    ap.add_argument("--out", default="results/phase3_v3")
    args = ap.parse_args()
    global OUT
    OUT = ROOT / args.out
    config = load_config()
    config["dataset_path"] = args.dataset
    source = load_dataset(config)
    if args.quick:
        null_seeds, boruta_iter, n_repeats = [31415], 4, 1
    else:
        null_seeds, boruta_iter, n_repeats = [31415, 1, 2, 3, 4], 20, 10
    t0 = time.time()
    if "C" in args.part:
        run_part_c(config, source, null_seeds, boruta_iter)
    if "D" in args.part:
        run_part_d(config, source, n_repeats)
    manifest = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__, "lightgbm": lightgbm.__version__, "shap": shap.__version__,
                "catboost": catboost.__version__, "gpboost": gpb.__version__, "rf_params": RF_PARAMS,
                "catboost_params": CB_PARAMS, "null_seeds": null_seeds, "boruta_iter": boruta_iter,
                "cv_repeats": n_repeats, "quick": args.quick, "part": args.part, "dataset": args.dataset,
                "runtime_s": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"manifest_{args.part}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

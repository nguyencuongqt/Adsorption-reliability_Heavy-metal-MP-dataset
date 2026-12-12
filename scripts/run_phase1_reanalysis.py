"""Phase-1 re-analysis after the EAAI rejection.

Does NOT modify the published pipeline (src/adsorption_reliability/analysis.py);
it reuses its building blocks and writes everything to results/phase1/.

Part A (RQ2, interpretation):
  * LightGBM split-count AND true gain importance reported as separate methods
    (the published "lightgbm_gain" used LGBMRegressor.feature_importances_,
    whose default importance_type is "split").
  * SHAP on the full validation fold (no 100-row subsample).
  * Grouped (mechanism-group) permutation importance for EN and LGBM.
  * Mechanism-group importance as the SUM of feature shares (not the mean).
  * Null share decomposed by null type and by individual null control.
  * Many null-feature realizations (seeds) -> null-calibrated selection rule.

Part B (RQ1, prediction):
  * Repeated randomized group partitions (EGCV, SGCV) and repeated RRCV.
  * Per-fold and pooled out-of-fold metrics on the qe and log1p(qe) scales.
  * Simple baselines and skill scores; study-bootstrap CIs for SGCV pooled metrics.

Usage:
  python scripts/run_phase1_reanalysis.py            # full run
  python scripts/run_phase1_reanalysis.py --quick    # smoke test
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
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import lightgbm  # noqa: E402
import shap  # noqa: E402
import sklearn  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold  # noqa: E402

from adsorption_reliability.analysis import (  # noqa: E402
    _feature_group,
    _normalize_importance,
    add_null_features,
    build_splits,
    coefficient_importance,
    engineer_features,
    fit_model,
    load_config,
    load_dataset,
    permutation_importance_table,
)

OUT = ROOT / "results" / "phase1"
METALS = {"metal_cd": "Cd", "metal_cr": "Cr", "metal_hg": "Hg"}
POLYMERS = ["ret_other", "ret_pa", "ret_pe", "ret_pet", "ret_pla", "ret_pp", "ret_ps", "ret_pvc"]


def _save(frame: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / name, index=False, lineterminator="\n")


# --------------------------------------------------------------------------
# Part A - interpretation
# --------------------------------------------------------------------------
def lgbm_importance(fitted, kind: str) -> pd.DataFrame:
    names = list(fitted.preprocessor.get_feature_names_out())
    values = fitted.model_step.booster_.feature_importance(importance_type=kind)
    return _normalize_importance(pd.DataFrame({"feature": names, "importance": np.asarray(values, dtype=float)}))


def shap_full(fitted, x_test: pd.DataFrame) -> pd.DataFrame:
    transformed = fitted.transformed_frame(x_test)
    values = shap.TreeExplainer(fitted.model_step).shap_values(transformed)
    if isinstance(values, list):
        values = values[0]
    importance = np.abs(np.asarray(values, dtype=float)).mean(axis=0)
    return _normalize_importance(pd.DataFrame({"feature": transformed.columns, "importance": importance}))


def grouped_permutation(fitted, x_test: pd.DataFrame, y_test: np.ndarray, rng: np.random.Generator,
                        n_repeats: int = 5) -> pd.DataFrame:
    """Permute all columns of a mechanism group jointly (same row permutation).

    Importance = increase in RMSE (qe scale). Null controls form their own group.
    Returned at group level (feature == group name)."""
    cols = list(fitted.feature_names)
    groups: dict[str, list[str]] = {}
    for c in cols:
        groups.setdefault(_feature_group(c), []).append(c)
    base = float(np.sqrt(mean_squared_error(y_test, fitted.predict(x_test))))
    rows = []
    for group, members in groups.items():
        deltas = []
        for _ in range(n_repeats):
            perm = rng.permutation(len(x_test))
            shuffled = x_test.copy()
            shuffled[members] = x_test[members].to_numpy()[perm]
            deltas.append(float(np.sqrt(mean_squared_error(y_test, fitted.predict(shuffled)))) - base)
        rows.append({"mechanism_group": group, "importance": max(float(np.mean(deltas)), 0.0),
                     "n_features": len(members)})
    frame = pd.DataFrame(rows)
    total = frame["importance"].sum()
    frame["importance_share"] = frame["importance"] / total if total > 0 else 0.0
    return frame


def run_part_a(config: dict, source: pd.DataFrame, null_seeds: list[int], perm_repeats: int) -> None:
    long_rows, group_perm_rows = [], []
    for seed in null_seeds:
        cfg = copy.deepcopy(config)
        cfg["null_features"]["seed"] = int(seed)
        df, null_names = add_null_features(source, cfg)
        x = engineer_features(df, null_names)
        y = df[config["target_column"]].to_numpy(dtype=float)
        splits = build_splits(df, config)
        counts: dict[str, int] = {}
        for number, split in enumerate(splits, start=1):
            if counts.get(split.regime, 0) >= 5:  # same 15 splits as the published RQ2
                continue
            counts[split.regime] = counts.get(split.regime, 0) + 1
            xtr, xte = x.iloc[split.train_index], x.iloc[split.test_index]
            ytr, yte = y[split.train_index], y[split.test_index]
            rs = int(config["random_state"]) + 1000 + number
            rng = np.random.default_rng(seed * 1000 + number)
            for offset, model in enumerate(["elastic_net", "lightgbm"]):
                fitted = fit_model(model, xtr, ytr, config, random_state=rs + offset)
                prs = int(config["random_state"]) + number
                if model == "elastic_net":
                    methods = [("EN_coefficient", coefficient_importance(fitted)),
                               ("EN_permutation", permutation_importance_table(fitted, xte, yte, prs))]
                else:
                    methods = [("LGBM_split", lgbm_importance(fitted, "split")),
                               ("LGBM_gain", lgbm_importance(fitted, "gain")),
                               ("LGBM_permutation", permutation_importance_table(fitted, xte, yte, prs)),
                               ("LGBM_SHAP", shap_full(fitted, xte))]
                for name, frame in methods:
                    long_rows.append(frame.assign(method=name, regime=split.regime, split_id=split.split_id,
                                                  null_seed=seed))
                gp = grouped_permutation(fitted, xte, yte, rng, n_repeats=perm_repeats)
                group_perm_rows.append(gp.assign(method=f"{'EN' if model == 'elastic_net' else 'LGBM'}_grouped_permutation",
                                                 regime=split.regime, split_id=split.split_id, null_seed=seed))
        print(f"[A] null seed {seed} done", flush=True)

    imp = pd.concat(long_rows, ignore_index=True)
    gperm = pd.concat(group_perm_rows, ignore_index=True)
    _save(imp, "A_importance_by_split_long.csv")
    _save(gperm, "A_grouped_permutation_by_split.csv")

    keys = ["method", "regime", "null_seed", "split_id"]

    # Per-split reliability diagnostics
    def split_record(g: pd.DataFrame) -> pd.Series:
        ordered = g.sort_values("importance_share", ascending=False)
        is_null = ordered["feature_type"] == "null"
        null_vals = ordered.loc[is_null, "importance_share"]
        real_vals = ordered.loc[~is_null, "importance_share"]
        thr = float(null_vals.max()) if len(null_vals) else 0.0
        rec = {
            "null_share": float(null_vals.sum()),
            "top10_null_fraction": float(is_null.head(10).mean()),
            "n_real_above_max_null": int((real_vals > thr).sum()),
            "null_share_random_noise": float(ordered.loc[ordered["null_type"] == "random_noise", "importance_share"].sum()),
            "null_share_permuted_real": float(ordered.loc[ordered["null_type"] == "permuted_real", "importance_share"].sum()),
            "null_share_group_aware": float(ordered.loc[ordered["null_type"] == "group_aware_random", "importance_share"].sum()),
        }
        return pd.Series(rec)

    split_rel = imp.groupby(keys).apply(split_record, include_groups=False).reset_index()
    _save(split_rel, "A_split_reliability.csv")

    # Rank stability on REAL features across the 5 splits (per seed), then averaged over seeds
    stab_rows = []
    for (method, regime, seed), g in imp.loc[imp["feature_type"] == "real"].groupby(["method", "regime", "null_seed"]):
        pivot = g.pivot_table(index="feature", columns="split_id", values="importance_share", fill_value=0.0)
        cors = [pivot[a].corr(pivot[b], method="spearman") for a, b in itertools.combinations(pivot.columns, 2)]
        stab_rows.append({"method": method, "regime": regime, "null_seed": seed,
                          "rank_stability": float(np.nanmean(cors)) if cors else np.nan})
    stab = pd.DataFrame(stab_rows)

    summary = (split_rel.groupby(["method", "regime"], as_index=False)
               .agg(null_share_mean=("null_share", "mean"), null_share_sd=("null_share", "std"),
                    top10_null_fraction=("top10_null_fraction", "mean"),
                    null_share_random_noise=("null_share_random_noise", "mean"),
                    null_share_permuted_real=("null_share_permuted_real", "mean"),
                    null_share_group_aware=("null_share_group_aware", "mean"),
                    n_real_above_max_null=("n_real_above_max_null", "mean"))
               .merge(stab.groupby(["method", "regime"], as_index=False)
                      .agg(rank_stability=("rank_stability", "mean"), rank_stability_sd=("rank_stability", "std")),
                      on=["method", "regime"]))
    n_null = int((imp["feature_type"] == "null").groupby([imp[k] for k in keys]).sum().iloc[0])
    n_all = int(imp.groupby(keys).size().iloc[0])
    summary["uniform_null_share_expectation"] = n_null / n_all
    _save(summary, "A_method_reliability_summary.csv")
    _save(summary.groupby("method", as_index=False).mean(numeric_only=True), "A_method_reliability_avg_regimes.csv")

    # Per-null-control share
    per_null = (imp.loc[imp["feature_type"] == "null"]
                .groupby(["method", "regime", "feature", "null_type"], as_index=False)
                .agg(share_mean=("importance_share", "mean"), share_sd=("importance_share", "std")))
    _save(per_null, "A_null_share_by_control.csv")

    # Mechanism-group shares: SUM within group, then mean over splits/seeds (null excluded and renormalised too)
    real = imp.loc[imp["feature_type"] == "real"]
    grp = real.groupby(keys + ["mechanism_group"], as_index=False)["importance_share"].sum()
    grp["share_of_real"] = grp["importance_share"] / grp.groupby(keys)["importance_share"].transform("sum")
    mech = (grp.groupby(["method", "regime", "mechanism_group"], as_index=False)
            .agg(group_sum_share=("importance_share", "mean"), share_of_real=("share_of_real", "mean"),
                 share_of_real_sd=("share_of_real", "std")))
    counts_feat = real.drop_duplicates(["feature"]).groupby("mechanism_group").size().rename("n_features").reset_index()
    mech = mech.merge(counts_feat, on="mechanism_group", how="left")
    _save(mech, "A_mechanism_group_sum_shares.csv")
    leader = (mech.groupby(["method", "mechanism_group"], as_index=False)["share_of_real"].mean()
              .sort_values(["method", "share_of_real"], ascending=[True, False]))
    _save(leader, "A_mechanism_group_avg_regimes.csv")

    gp_sum = (gperm.groupby(["method", "regime", "mechanism_group"], as_index=False)
              .agg(share_mean=("importance_share", "mean"), share_sd=("importance_share", "std"),
                   rmse_increase=("importance", "mean")))
    _save(gp_sum, "A_grouped_permutation_summary.csv")

    # Null-calibrated selection: real feature counted as selected in a split if share > max null share
    max_null = (imp.loc[imp["feature_type"] == "null"].groupby(keys)["importance_share"].max().rename("max_null"))
    sel = real.merge(max_null.reset_index(), on=keys)
    sel["selected"] = sel["importance_share"] > sel["max_null"]
    sel_rate = (sel.groupby(["method", "regime", "feature", "mechanism_group"], as_index=False)
                .agg(selection_rate=("selected", "mean"), mean_share=("importance_share", "mean")))
    _save(sel_rate.sort_values(["method", "regime", "selection_rate"], ascending=[True, True, False]),
          "A_null_calibrated_selection.csv")


# --------------------------------------------------------------------------
# Part B - prediction
# --------------------------------------------------------------------------
def labels(df: pd.DataFrame) -> pd.DataFrame:
    metal = df[list(METALS)].idxmax(axis=1).map(METALS)
    polymer = df[POLYMERS].idxmax(axis=1).str.replace("ret_", "", regex=False)
    return pd.DataFrame({"metal": metal, "polymer": polymer}, index=df.index)


def baseline_predict(train: pd.DataFrame, test: pd.DataFrame, y_train: np.ndarray, kind: str) -> np.ndarray:
    if kind == "train_mean":
        return np.full(len(test), float(np.mean(y_train)))
    ly = pd.Series(np.log1p(y_train), index=train.index)
    glob = float(ly.mean())
    if kind == "metal_logmean":
        m = ly.groupby(train["metal"]).mean()
        return np.expm1(test["metal"].map(m).fillna(glob).to_numpy())
    if kind == "metal_polymer_logmean":
        key_tr = train["metal"] + "|" + train["polymer"]
        key_te = test["metal"] + "|" + test["polymer"]
        mp = ly.groupby(key_tr).mean()
        m = ly.groupby(train["metal"]).mean()
        fallback = test["metal"].map(m).fillna(glob)
        return np.expm1(key_te.map(mp).fillna(fallback).to_numpy())
    raise ValueError(kind)


def metrics(y, p) -> dict:
    ly, lp = np.log1p(y), np.log1p(np.clip(p, 0, None))
    return {"r2": r2_score(y, p), "rmse": float(np.sqrt(mean_squared_error(y, p))), "mae": mean_absolute_error(y, p),
            "r2_log": r2_score(ly, lp), "rmse_log": float(np.sqrt(mean_squared_error(ly, lp)))}


def repeated_splits(df: pd.DataFrame, regime: str, n_repeats: int, seed: int):
    idx = np.arange(len(df))
    for r in range(n_repeats):
        if regime == "random_cv":
            cv = KFold(n_splits=5, shuffle=True, random_state=seed + r)
            gen = cv.split(idx)
        else:
            groups = df["exp_id" if regime == "group_exp" else "aut_id"].to_numpy()
            cv = GroupKFold(n_splits=5, shuffle=True, random_state=seed + r)
            gen = cv.split(idx, groups=groups)
        for k, (tr, te) in enumerate(gen):
            yield r, k, tr, te


def run_part_b(config: dict, df: pd.DataFrame, n_repeats: int, n_boot: int) -> None:
    x = engineer_features(df)
    y = df[config["target_column"]].to_numpy(dtype=float)
    lab = labels(df)
    models = ["elastic_net", "lightgbm", "mlp_regressor"]
    baselines = ["train_mean", "metal_logmean", "metal_polymer_logmean"]
    fold_rows, oof_rows, fold_comp = [], [], []
    for regime in ["random_cv", "group_exp", "group_aut"]:
        t0 = time.time()
        for r, k, tr, te in repeated_splits(df, regime, n_repeats, int(config["random_state"])):
            fold_comp.append({"regime": regime, "repeat": r, "fold": k, "n_test": len(te),
                              "n_test_studies": int(df["aut_id"].iloc[te].nunique()),
                              "test_studies": ";".join(sorted(df["aut_id"].iloc[te].unique())),
                              "test_qe_var": float(np.var(y[te]))})
            preds = {}
            for off, m in enumerate(models):
                fitted = fit_model(m, x.iloc[tr], y[tr], config,
                                   random_state=int(config["random_state"]) + 100 * r + 10 * k + off)
                preds[m] = fitted.predict(x.iloc[te])
            for b in baselines:
                preds[b] = baseline_predict(lab.iloc[tr], lab.iloc[te], y[tr], b)
            for name, p in preds.items():
                fold_rows.append({"regime": regime, "repeat": r, "fold": k, "model": name, **metrics(y[te], p)})
                oof_rows.append(pd.DataFrame({"regime": regime, "repeat": r, "fold": k, "model": name, "row": te,
                                              "aut_id": df["aut_id"].iloc[te].to_numpy(),
                                              "metal": lab["metal"].iloc[te].to_numpy(),
                                              "y_true": y[te], "y_pred": p}))
        print(f"[B] {regime} done in {time.time() - t0:.0f}s", flush=True)

    folds = pd.DataFrame(fold_rows)
    oof = pd.concat(oof_rows, ignore_index=True)
    _save(folds, "B_fold_metrics.csv")
    _save(oof, "B_oof_predictions.csv")
    _save(pd.DataFrame(fold_comp), "B_fold_composition.csv")

    fold_sum = (folds.groupby(["regime", "model"], as_index=False)
                .agg(**{f"{c}_{s}": (c, s) for c in ["r2", "rmse", "mae", "r2_log", "rmse_log"]
                        for s in ["mean", "median", "std"]}))
    _save(fold_sum, "B_fold_metric_summary.csv")

    # Pooled OOF per repeat (each repeat covers every row once), then mean/sd over repeats
    pooled = (oof.groupby(["regime", "repeat", "model"])
              .apply(lambda g: pd.Series(metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy())), include_groups=False)
              .reset_index())
    _save(pooled, "B_pooled_by_repeat.csv")
    pooled_sum = pooled.groupby(["regime", "model"], as_index=False).agg(
        **{f"pooled_{c}_{s}": (c, s) for c in ["r2", "rmse", "mae", "r2_log", "rmse_log"] for s in ["mean", "std"]})
    # Skill vs the strongest simple baseline (lowest pooled RMSE) within regime
    for scale in ["rmse", "rmse_log"]:
        best = (pooled_sum.loc[pooled_sum["model"].isin(baselines)]
                .groupby("regime")[f"pooled_{scale}_mean"].min().rename("b"))
        pooled_sum = pooled_sum.merge(best, on="regime")
        pooled_sum[f"skill_{scale}_vs_best_baseline"] = 1 - pooled_sum[f"pooled_{scale}_mean"] / pooled_sum["b"]
        pooled_sum = pooled_sum.drop(columns="b")
    _save(pooled_sum, "B_pooled_summary.csv")

    by_metal = (oof.groupby(["regime", "repeat", "model", "metal"])
                .apply(lambda g: pd.Series(metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy())), include_groups=False)
                .reset_index().groupby(["regime", "model", "metal"], as_index=False).mean(numeric_only=True)
                .drop(columns="repeat"))
    _save(by_metal, "B_pooled_by_metal.csv")

    # Per-study error (SGCV) and study-bootstrap CI of pooled metrics (repeat 0)
    sg = oof.loc[oof["regime"] == "group_aut"]
    per_study = (sg.groupby(["model", "aut_id"])
                 .apply(lambda g: pd.Series({"n": len(g), "rmse": float(np.sqrt(mean_squared_error(g["y_true"], g["y_pred"]))),
                                             "rmse_log": float(np.sqrt(mean_squared_error(np.log1p(g["y_true"]), np.log1p(g["y_pred"])))),
                                             "y_mean": g["y_true"].mean()}), include_groups=False)
                 .reset_index())
    _save(per_study, "B_sgcv_per_study_error.csv")
    rng = np.random.default_rng(2026)
    base = sg.loc[sg["repeat"] == 0]
    studies = base["aut_id"].unique()
    boot = []
    by_study = {s: g for s, g in base.groupby("aut_id")}
    for b in range(n_boot):
        pick = rng.choice(studies, size=len(studies), replace=True)
        sample = pd.concat([by_study[s] for s in pick])
        for m, g in sample.groupby("model"):
            boot.append({"boot": b, "model": m, **metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy())})
    boot = pd.DataFrame(boot)
    ci = boot.groupby("model").agg(**{f"{c}_{q}": (c, (lambda s, qq=qq: s.quantile(qq)))
                                     for c in ["r2", "rmse", "r2_log", "rmse_log"] for q, qq in [("lo", 0.025), ("hi", 0.975)]}).reset_index()
    _save(ci, "B_sgcv_study_bootstrap_ci.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--part", choices=["A", "B", "AB"], default="AB")
    ap.add_argument("--dataset", default=None, help="dataset path relative to the repository root")
    ap.add_argument("--out", default=None, help="output directory relative to the repository root")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = ROOT / args.out
    config = load_config()
    if args.dataset:
        config["dataset_path"] = args.dataset
    source = load_dataset(config)
    if args.quick:
        null_seeds, perm_repeats, n_repeats, n_boot = [31415], 2, 1, 50
    else:
        null_seeds = [31415] + list(range(1, 20))
        perm_repeats, n_repeats, n_boot = 5, 20, 1000
    t0 = time.time()
    if "A" in args.part:
        run_part_a(config, source, null_seeds, perm_repeats)
    if "B" in args.part:
        run_part_b(config, source, n_repeats, n_boot)
    manifest = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__, "lightgbm": lightgbm.__version__, "shap": shap.__version__,
                "null_seeds": null_seeds, "grouped_perm_repeats": perm_repeats, "cv_repeats": n_repeats,
                "bootstrap": n_boot, "quick": args.quick, "part": args.part, "dataset": config["dataset_path"],
                "runtime_s": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"manifest_{args.part}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

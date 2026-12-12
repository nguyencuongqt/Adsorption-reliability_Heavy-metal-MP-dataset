"""Boruta with row-permuted vs hierarchical group-permuted shadows on the REAL data (v2).

Group-permuted shadow of a feature = its study means permuted across studies + its within-study
deviations permuted within each study (see run_phase3_simulation.make_shadow). Within-study shadow
= study means kept in place, deviations permuted within each study: a feature beats it only through
information beyond its study-level part. Three-level shadow (group3) = study means across studies +
experiment deviations among experiments of the same study + row deviations within experiments. Run on the full
dataset (the selection use case) for several null-feature seeds. Each feature is also classified
by how much of its variance lies within studies, to separate study-level from within-study features.

Usage:  python scripts/run_phase3_group_shadow_real.py [--quick]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scipy.stats import binomtest  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402

from adsorption_reliability.analysis import (  # noqa: E402
    RAW_FEATURES,
    add_null_features,
    engineer_features,
    load_config,
    load_dataset,
)
import run_phase3_models as P3  # noqa: E402
from run_phase3_simulation import make_shadow  # noqa: E402

OUT = ROOT / "results" / "phase3_group_shadow_real"


def within_fraction(x: pd.DataFrame, groups: np.ndarray) -> pd.Series:
    xm = x.fillna(x.median()).fillna(0.0)
    total = xm.var(ddof=0)
    within = (xm - xm.groupby(groups).transform("mean")).var(ddof=0)
    return (within / total.replace(0, np.nan)).fillna(0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--raw-only", action="store_true", help="25 raw features only (no engineered features)")
    ap.add_argument("--dataset", default="data/modeling_dataset_v3.csv", help="relative to the repository root")
    ap.add_argument("--out", default=None, help="output directory relative to the repository root")
    ap.add_argument("--n-seeds", type=int, default=5, help="number of null-feature seeds (first five as in the main run)")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = ROOT / args.out
    if args.raw_only:
        OUT = OUT.with_name(OUT.name + "_raw")
    config = load_config()
    config["dataset_path"] = args.dataset
    source = load_dataset(config)
    seeds, n_iter = ([31415], 6) if args.quick else ([31415] + list(range(1, args.n_seeds)), 20)
    rows, t0 = [], time.time()
    for seed in seeds:
        cfg = copy.deepcopy(config)
        cfg["null_features"]["seed"] = seed
        df, nulls = add_null_features(source, cfg)
        df = P3.add_proxies(df, seed)
        x = engineer_features(df, nulls + P3.PROXIES)
        if args.raw_only:
            x = x[RAW_FEATURES + nulls + P3.PROXIES]
        y = P3.log_target(df["qe"].to_numpy(float), float(config["target_transform"]["clip_quantile"]))
        groups = df["aut_id"].to_numpy()
        xm = x.fillna(x.median()).fillna(0.0).to_numpy(float)
        wf = within_fraction(x, groups)
        tags = P3.tag(pd.DataFrame({"feature": list(x.columns), "importance": 1.0}))
        exps = df["exp_id"].astype(str).to_numpy()
        for kind in ["row", "group", "within", "group3"]:
            rng = np.random.default_rng(seed + {"row": 0, "group": 1, "within": 2, "group3": 3}[kind])
            hits = np.zeros(xm.shape[1], dtype=int)
            hits_own = np.zeros(xm.shape[1], dtype=int)
            for it in range(n_iter):
                sh = make_shadow(xm, groups, rng, kind, subgroups=exps)
                rf = RandomForestRegressor(n_estimators=100, max_features=0.5, min_samples_leaf=3, n_jobs=args.jobs,
                                           random_state=seed + it).fit(np.hstack([xm, sh]), y)
                imp = rf.feature_importances_
                hits += imp[: xm.shape[1]] > imp[xm.shape[1]:].max()  # Boruta rule: best shadow of all
                hits_own += imp[: xm.shape[1]] > imp[xm.shape[1]:]  # feature vs its OWN shadow
            p = [binomtest(int(h), n_iter, 0.5, alternative="greater").pvalue for h in hits]
            p_own = [binomtest(int(h), n_iter, 0.5, alternative="greater").pvalue for h in hits_own]
            rows.append(pd.DataFrame({"null_seed": seed, "shadow": kind, "feature": list(x.columns), "hits": hits,
                                      "confirmed": np.asarray(p) < 0.05, "hits_own": hits_own,
                                      "confirmed_own": np.asarray(p_own) < 0.05,
                                      "within_study_var_fraction": wf.to_numpy(),
                                      "feature_type": tags["feature_type"].to_numpy(),
                                      "null_type": tags["null_type"].to_numpy(),
                                      "mechanism_group": tags["mechanism_group"].to_numpy()}))
            print(f"seed {seed} {kind} done ({time.time() - t0:.0f}s)", flush=True)
    res = pd.concat(rows, ignore_index=True)
    res["level"] = np.where(res["within_study_var_fraction"] < 0.05, "study_level", "varies_within_study")
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "G_boruta_by_seed.csv", index=False)
    rate = (res.groupby(["shadow", "feature", "feature_type", "null_type", "mechanism_group", "level"], as_index=False)
            .agg(confirm_rate=("confirmed", "mean"), mean_hits=("hits", "mean"),
                 confirm_rate_own=("confirmed_own", "mean"), mean_hits_own=("hits_own", "mean"),
                 within_study_var_fraction=("within_study_var_fraction", "mean")))
    rate.to_csv(OUT / "G_confirm_rate_by_feature.csv", index=False)
    summ = (res.groupby(["shadow", "null_seed", "feature_type", "level"])
            .agg(conf=("confirmed", "sum"), conf_own=("confirmed_own", "sum"), n=("confirmed", "size"))
            .reset_index().groupby(["shadow", "feature_type", "level"], as_index=False)
            .agg(mean_confirmed=("conf", "mean"), mean_confirmed_own=("conf_own", "mean"), n_features=("n", "first")))
    summ.to_csv(OUT / "G_confirm_summary.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps({"seeds": seeds, "boruta_iter": n_iter, "quick": args.quick,
                                                  "dataset": config["dataset_path"],
                                                  "runtime_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
    print(summ.to_string())


if __name__ == "__main__":
    main()

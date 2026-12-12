"""Validation of shadow-feature rules on the ground-truth simulation.

Re-creates the training data of each replicate of run_phase3_simulation.py (same seeds, so the same
23/60/120-study data sets) and runs Boruta-style selection with four shadow types and two decision rules:

  shadows:  row     - each column permuted over rows (standard Boruta)
            group   - study means permuted across studies + within-study deviations permuted within studies
            group3  - study means across studies + experiment deviations among experiments of the same
                      study + row deviations within experiments (respects study -> experiment -> row)
            within  - study means kept in place, within-study deviations permuted within studies
  rules:    max     - feature must beat the best shadow of all features (Boruta)
            own     - feature must beat its own shadow

A feature is confirmed if it wins in more iterations than expected by chance (one-sided binomial, p < 0.05).
Truth: drivers = ce, pH, metal, sa, aged; non-drivers = polymer identity, temp, rpm; plus missingness
indicators, nulls (5 pure-noise/permuted, study random effect, experiment random effect) and 2 proxies.

Usage:
  python scripts/run_phase3_shadow_validation.py --quick
  python scripts/run_phase3_shadow_validation.py --n-studies 23 --reps 10
  python scripts/run_phase3_shadow_validation.py --n-studies 60 120 --reps 5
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
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scipy.stats import binomtest  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402

from adsorption_reliability.analysis import add_null_features, load_config  # noqa: E402
import run_phase3_models as P3  # noqa: E402
from run_phase3_simulation import features, label, make_shadow, simulate  # noqa: E402

OUT = ROOT / "results" / "phase3_shadow_validation"
KINDS = ["row", "group", "group3", "within"]
STUDY_NULL, EXP_NULL = "null_study_random_effect", "null_exp_random_effect"


def fine_label(feature: str) -> str:
    if feature == STUDY_NULL:
        return "null_study"
    if feature == EXP_NULL:
        return "null_experiment"
    lab = label(feature)
    return "null_noise" if lab == "null" else lab


def replicate_seed(n_studies: int, sigma_s: float, missing: bool, rep: int) -> int:
    seed = 10_000 + 1000 * rep + int(100 * sigma_s) + (7 if missing else 0)  # as in run_phase3_simulation
    return seed + (100_000 * n_studies if n_studies != 23 else 0)


def one(config: dict, n_studies: int, sigma_s: float, missing: bool, rep: int, n_iter: int) -> pd.DataFrame:
    t0 = time.time()
    seed = replicate_seed(n_studies, sigma_s, missing, rep)
    rng = np.random.default_rng(seed)
    df = simulate(rng, n_studies, sigma_s, missing, "S").reset_index(drop=True)  # first draw = training data
    cfg = copy.deepcopy(config)
    cfg["null_features"]["seed"] = seed
    df, null_names = add_null_features(df, cfg)
    df = P3.add_proxies(df, seed)
    x = features(df, null_names + P3.PROXIES)
    y = np.log1p(df["qe"].to_numpy(float))
    studies, exps = df["aut_id"].to_numpy(), df["exp_id"].to_numpy()
    xm = x.fillna(x.median()).fillna(0.0).to_numpy(float)
    k = xm.shape[1]
    rows = []
    for kind in KINDS:
        r = np.random.default_rng(seed + 7 + KINDS.index(kind))
        hits_max, hits_own = np.zeros(k, int), np.zeros(k, int)
        for it in range(n_iter):
            sh = make_shadow(xm, studies, r, kind, subgroups=exps)
            rf = RandomForestRegressor(n_estimators=100, max_features=0.5, min_samples_leaf=3, n_jobs=1,
                                       random_state=seed + it).fit(np.hstack([xm, sh]), y)
            imp = rf.feature_importances_
            hits_max += imp[:k] > imp[k:].max()
            hits_own += imp[:k] > imp[k:]
        for rule, hits in (("max", hits_max), ("own", hits_own)):
            p = np.array([binomtest(int(h), n_iter, 0.5, alternative="greater").pvalue for h in hits])
            rows.append(pd.DataFrame({"n_studies": n_studies, "sigma_s": sigma_s, "missing": missing, "rep": rep,
                                      "shadow": kind, "rule": rule, "feature": list(x.columns), "hits": hits,
                                      "confirmed": p < 0.05,
                                      "label": [fine_label(c) for c in x.columns]}))
    out = pd.concat(rows, ignore_index=True)
    out["runtime_s"] = round(time.time() - t0, 1)
    return out


def summarise(res: pd.DataFrame, outd: Path) -> None:
    keys = ["n_studies", "sigma_s", "missing", "shadow", "rule"]
    res.to_csv(outd / "V_confirm_by_feature_rep.csv", index=False)
    by_label = (res.groupby(keys + ["rep", "label"])["confirmed"].mean().reset_index()
                .groupby(keys + ["label"], as_index=False)["confirmed"].mean()
                .rename(columns={"confirmed": "confirm_rate"}))
    by_label.to_csv(outd / "V_confirm_rate_by_label.csv", index=False)
    by_feat = (res.groupby(keys + ["feature", "label"], as_index=False)["confirmed"].mean()
               .rename(columns={"confirmed": "confirm_rate"}))
    by_feat.to_csv(outd / "V_confirm_rate_by_feature.csv", index=False)
    # error summary per replicate: any false positive among nulls; driver concepts recovered
    concept = {"ce_log1p": "ce", "ph": "ph", "metal_cd": "metal", "metal_cr": "metal", "metal_hg": "metal",
               "sa": "sa", "ags_aged": "aged"}
    res = res.assign(concept=res["feature"].map(concept))
    g = res.groupby(keys + ["rep"])
    err = pd.DataFrame({
        "any_null_confirmed": g.apply(lambda d: bool(d.loc[d["label"].str.startswith("null"), "confirmed"].any())),
        "n_null_confirmed": g.apply(lambda d: int(d.loc[d["label"].str.startswith("null"), "confirmed"].sum())),
        "n_nondriver_confirmed": g.apply(lambda d: int(d.loc[d["label"] == "nondriver", "confirmed"].sum())),
        "driver_concepts_recovered": g.apply(lambda d: d.dropna(subset=["concept"]).groupby("concept")["confirmed"]
                                             .any().sum()),
        "ph_recovered": g.apply(lambda d: bool(d.loc[d["feature"] == "ph", "confirmed"].any())),
        "metal_recovered": g.apply(lambda d: bool(d.loc[d["concept"] == "metal", "confirmed"].any())),
    }).reset_index()
    err.to_csv(outd / "V_errors_by_rep.csv", index=False)
    err.groupby(keys, as_index=False).mean(numeric_only=True).drop(columns="rep") \
        .to_csv(outd / "V_errors_summary.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--iter", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--n-studies", type=int, nargs="+", default=[23])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    config = load_config()
    if args.quick:
        tasks, n_iter = [(23, 1.0, True, 0), (23, 0.0, False, 0)], 6
        outd = OUT.with_name(OUT.name + "_quick")
    else:
        tasks = [(n, s, m, r) for n in args.n_studies for s in args.sigmas for m in (False, True)
                 for r in range(args.reps)]
        n_iter = args.iter
        outd = OUT if not args.tag else OUT.with_name(OUT.name + "_" + args.tag)
    t0 = time.time()
    res = Parallel(n_jobs=args.jobs, verbose=5)(delayed(one)(config, n, s, m, r, n_iter) for n, s, m, r in tasks)
    outd.mkdir(parents=True, exist_ok=True)
    summarise(pd.concat(res, ignore_index=True), outd)
    (outd / "manifest.json").write_text(json.dumps({"tasks": len(tasks), "n_studies": sorted({t[0] for t in tasks}),
                                                   "boruta_iter": n_iter, "shadows": KINDS, "rules": ["max", "own"],
                                                   "runtime_s": round(time.time() - t0, 1)}, indent=2),
                                       encoding="utf-8")
    s = pd.read_csv(outd / "V_errors_summary.csv")
    print(s.to_string())


if __name__ == "__main__":
    main()

"""Phase-3 ground-truth simulation.

Synthetic literature-compiled adsorption data with the structure of the real compilation
(23 studies, nested experiments, ~7 isotherm points per experiment, study-level pH/sa/temp/rpm,
study-level missingness) and a KNOWN data-generating process:

    q = qmax * K*ce / (1 + K*ce) * exp(eps)
    log qmax = m_metal + 0.30*sgn_metal*(pH - 6) + 0.40*log(sa) + 0.30*aged + u_study + v_exp
    sgn = +1 for Cd, Hg and -1 for Cr;  eps ~ N(0, 0.10);  v_exp ~ N(0, 0.20);  u_study ~ N(0, sigma_s)

True drivers: ce, pH, metal, sa, aged.  Real-looking NON-drivers: polymer identity, temp, rpm.
Grid: sigma_s in {0, 0.5, 1.0} x missingness in {none, study-level (pH 50% of studies, Cr-enriched;
sa 40% of studies)}.  Each replicate also simulates 30 NEW studies from the same process, which
gives the true study-transfer error to compare with each CV regime's estimate. Prediction models
use the real features only (nulls are an audit device); LightGBM with nulls is kept for contrast.

Explainers (inside 5 SGCV and 5 RRCV folds): LGBM split / gain / SHAP / permutation, GPBoost
(study random effect) SHAP / permutation.  Selection on the full data: Boruta with row-permuted
shadows (standard) and with hierarchical group-permuted shadows (proposed: study means permuted
across studies + within-study deviations permuted within studies).

Usage:
  python scripts/run_phase3_simulation.py --quick
  python scripts/run_phase3_simulation.py            # 6 scenarios x 10 replicates
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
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

import gpboost as gpb  # noqa: E402
import shap  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold  # noqa: E402

from adsorption_reliability.analysis import (  # noqa: E402
    add_null_features,
    fit_model,
    load_config,
    permutation_importance_table,
)
import run_phase3_models as P3  # noqa: E402
from run_phase1_reanalysis import lgbm_importance, shap_full  # noqa: E402

OUT = ROOT / "results" / "phase3_simulation"
METALS = ["cd", "cr", "hg"]
POLYMERS = ["ret_other", "ret_pa", "ret_pe", "ret_pet", "ret_pla", "ret_pp", "ret_ps", "ret_pvc"]
M_METAL = {"cd": np.log(0.5), "cr": np.log(0.3), "hg": np.log(0.8)}
K_METAL = {"cd": 0.3, "cr": 0.2, "hg": 0.4}
SGN = {"cd": 1.0, "cr": -1.0, "hg": 1.0}
DRIVER_CONCEPTS = {"ce": ["ce_log1p"], "ph": ["ph"], "metal": ["metal_cd", "metal_cr", "metal_hg"],
                   "sa": ["sa"], "aged": ["ags_aged"]}
NONDRIVERS = POLYMERS + ["temp", "rpm"]
INDICATORS = ["ph_missing", "sa_missing"]


# --------------------------------------------------------------------------
# Data generation
# --------------------------------------------------------------------------
def simulate(rng: np.random.Generator, n_studies: int, sigma_s: float, missing: bool, prefix: str) -> pd.DataFrame:
    rows = []
    for s in range(n_studies):
        metal = rng.choice(METALS, p=[0.5, 0.3, 0.2])
        polys = rng.choice(POLYMERS, size=rng.integers(1, 3), replace=False)
        ph = float(np.round(rng.uniform(4.0, 8.0), 1))
        temp = float(rng.choice([20.0, 25.0, 25.0, 30.0]))
        rpm = float(rng.choice([120.0, 150.0, 180.0]))
        u = rng.normal(0, sigma_s) if sigma_s > 0 else 0.0
        sa_by_poly = {pp: float(np.exp(rng.normal(-0.5, 1.0))) for pp in polys}
        n_exp = 1 + rng.poisson(5)
        for e in range(n_exp):
            poly = rng.choice(polys)
            aged = int(rng.random() < 0.4)
            sa = sa_by_poly[poly] * (1.5 if aged else 1.0)
            v = rng.normal(0, 0.2)
            ce = np.sort(np.exp(rng.uniform(np.log(0.05), np.log(60.0), size=rng.integers(4, 11))))
            logqmax = M_METAL[metal] + 0.30 * SGN[metal] * (ph - 6.0) + 0.40 * np.log(sa) + 0.30 * aged + u + v
            k = K_METAL[metal]
            q = np.exp(logqmax) * k * ce / (1 + k * ce) * np.exp(rng.normal(0, 0.10, size=len(ce)))
            for c, qq in zip(ce, q):
                rows.append({"aut_id": f"{prefix}{s:02d}", "exp_id": f"{prefix}{s:02d}_E{e:02d}", "metal": metal,
                             "polymer": poly, "ce": c, "qe": qq, "ph": ph, "sa": sa, "temp": temp, "rpm": rpm,
                             "ags_aged": aged})
    df = pd.DataFrame(rows)
    if missing:
        studies = df.drop_duplicates("aut_id")[["aut_id", "metal"]]
        w = np.where(studies["metal"] == "cr", 3.0, 1.0)
        n_ph = int(round(0.5 * len(studies)))
        ph_miss = rng.choice(studies["aut_id"], size=n_ph, replace=False, p=w / w.sum())
        sa_miss = rng.choice(studies["aut_id"], size=int(round(0.4 * len(studies))), replace=False)
        df.loc[df["aut_id"].isin(ph_miss), "ph"] = np.nan
        df.loc[df["aut_id"].isin(sa_miss), "sa"] = np.nan
    return df


def features(df: pd.DataFrame, extra: list[str]) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    x["ce_log1p"] = np.log1p(df["ce"])
    for c in ["ph", "sa", "temp", "rpm", "ags_aged"]:
        x[c] = df[c].astype(float)
    x["ph_missing"] = df["ph"].isna().astype(float)
    x["sa_missing"] = df["sa"].isna().astype(float)
    for m in METALS:
        x[f"metal_{m}"] = (df["metal"] == m).astype(float)
    for pp in POLYMERS:
        x[pp] = (df["polymer"] == pp).astype(float)
    for c in extra:
        x[c] = df[c].astype(float)
    return x


def label(feature: str) -> str:
    for concept, cols in DRIVER_CONCEPTS.items():
        if feature in cols:
            return "driver"
    if feature in NONDRIVERS:
        return "nondriver"
    if feature in INDICATORS:
        return "indicator"
    if feature in P3.PROXIES:
        return "proxy"
    return "null"


# --------------------------------------------------------------------------
# Evaluation of one importance vector
# --------------------------------------------------------------------------
def score(frame: pd.DataFrame) -> dict:
    f = frame.set_index("feature")["importance_share"]
    lab = f.index.map(label)
    nulls = f[lab == "null"]
    thr = float(nulls.max())
    group_nulls = f[[c for c in f.index if c in ("null_study_random_effect", "null_exp_random_effect")]]
    recall = np.mean([float(f[cols].max() > thr) for cols in DRIVER_CONCEPTS.values()])
    top = f.sort_values(ascending=False).head(10)
    return {"null_share": float(nulls.sum()), "group_null_share": float(group_nulls.sum()),
            "pure_noise_share": float(nulls.sum() - group_nulls.sum()),
            "driver_share": float(f[lab == "driver"].sum()), "nondriver_share": float(f[lab == "nondriver"].sum()),
            "indicator_share": float(f[lab == "indicator"].sum()), "proxy_share": float(f[lab == "proxy"].sum()),
            "driver_recall_above_max_null": recall,
            "n_nondriver_above_max_null": int((f[lab == "nondriver"] > thr).sum()),
            "top10_null_fraction": float((top.index.map(label) == "null").mean()),
            "top10_driver_fraction": float((top.index.map(label) == "driver").mean())}


# --------------------------------------------------------------------------
# Boruta: standard row-shadows vs hierarchical group-permuted shadows
# --------------------------------------------------------------------------
def _permute_within(v: np.ndarray, inv: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute the entries of v within each group (inv = group code per entry)."""
    src = np.lexsort((rng.random(len(v)), inv))  # members of each group in random order
    dst = np.argsort(inv, kind="stable")  # members of each group in original order
    out = np.empty_like(v)
    out[dst] = v[src]
    return out


def make_shadow_3level(xm: np.ndarray, studies: np.ndarray, exps: np.ndarray,
                       rng: np.random.Generator) -> np.ndarray:
    """Three-level shadow: study means permuted across studies, experiment deviations from the study
    mean permuted among experiments of the same study, row deviations permuted within experiments."""
    _, s_inv = np.unique(studies, return_inverse=True)
    nested = np.char.add(np.char.add(s_inv.astype(str), "|"), np.asarray(exps).astype(str))  # force nesting
    e_codes, e_inv = np.unique(nested, return_inverse=True)
    e_study = np.zeros(len(e_codes), dtype=int)
    e_study[e_inv] = s_inv  # experiments are nested in studies
    ns, ne = np.bincount(s_inv), np.bincount(e_inv)
    out = np.empty_like(xm)
    for j in range(xm.shape[1]):
        col = xm[:, j]
        m_s = np.bincount(s_inv, weights=col) / ns
        m_e = np.bincount(e_inv, weights=col) / ne
        d_e = m_e - m_s[e_study]
        d_r = col - m_e[e_inv]
        new_ms = m_s[rng.permutation(len(m_s))]
        new_de = _permute_within(d_e, e_study, rng)
        out[:, j] = new_ms[s_inv] + new_de[e_inv] + _permute_within(d_r, e_inv, rng)
    return out


def make_shadow(xm: np.ndarray, groups: np.ndarray, rng: np.random.Generator, kind: str,
                subgroups: np.ndarray | None = None) -> np.ndarray:
    if kind == "row":
        return np.column_stack([rng.permutation(col) for col in xm.T])
    if kind == "group3":
        return make_shadow_3level(xm, groups, subgroups, rng)
    codes, inv = np.unique(groups, return_inverse=True)
    out = np.empty_like(xm)
    for j in range(xm.shape[1]):
        col = xm[:, j]
        means = np.bincount(inv, weights=col) / np.bincount(inv)
        dev = col - means[inv]
        # "group": study-level part permuted across studies; "within": study means kept in place
        new_means = means if kind == "within" else means[rng.permutation(len(codes))]
        dev_shuf = dev.copy()
        for g in range(len(codes)):  # within-study part permuted within each study
            idx = np.flatnonzero(inv == g)
            dev_shuf[idx] = dev[rng.permutation(idx)]
        out[:, j] = new_means[inv] + dev_shuf
    return out


def boruta(x: pd.DataFrame, y_log: np.ndarray, groups: np.ndarray, kind: str, seed: int, n_iter: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    xm = x.fillna(x.median()).fillna(0.0).to_numpy(float)
    hits = np.zeros(xm.shape[1], dtype=int)
    for it in range(n_iter):
        sh = make_shadow(xm, groups, rng, kind)
        rf = RandomForestRegressor(n_estimators=100, max_features=0.5, min_samples_leaf=3, n_jobs=1,
                                   random_state=seed + it).fit(np.hstack([xm, sh]), y_log)
        imp = rf.feature_importances_
        hits += imp[: xm.shape[1]] > imp[xm.shape[1]:].max()
    p = np.array([binomtest(int(h), n_iter, 0.5, alternative="greater").pvalue for h in hits])
    return pd.DataFrame({"feature": list(x.columns), "hits": hits, "confirmed": p < 0.05,
                         "label": [label(c) for c in x.columns]})


# --------------------------------------------------------------------------
# One replicate
# --------------------------------------------------------------------------
PRED_MODELS = ["lightgbm", "gpboost_aut", "metal_mean", "lightgbm_with_nulls"]
N_NEW_STUDIES = 30


def r2log(y, p):
    return float(r2_score(np.log1p(y), np.log1p(np.clip(p, 0, None))))


def logm(y, p) -> dict:
    ly, lp = np.log1p(y), np.log1p(np.clip(p, 0, None))
    return {"r2_log": float(r2_score(ly, lp)), "rmse_log": float(np.sqrt(np.mean((ly - lp) ** 2)))}


def one_replicate(config: dict, sigma_s: float, missing: bool, rep: int, boruta_iter: int,
                  n_studies: int = 23) -> dict:
    t0 = time.time()
    if not getattr(P3, "_single_thread", False):  # one GPBoost thread per parallel worker
        base_params = P3.gp_params
        P3.gp_params = lambda cfg, s: {**base_params(cfg, s), "num_threads": 1}
        P3._single_thread = True
    seed = 10_000 + 1000 * rep + int(100 * sigma_s) + (7 if missing else 0)
    if n_studies != 23:  # the 23-study runs keep their original seeds
        seed += 100_000 * n_studies
    rng = np.random.default_rng(seed)
    scen = {"n_studies": n_studies, "sigma_s": sigma_s, "missing": missing, "rep": rep}
    df = simulate(rng, n_studies, sigma_s, missing, "S").reset_index(drop=True)
    ext = simulate(rng, N_NEW_STUDIES, sigma_s, missing, "N").reset_index(drop=True)
    cfg = copy.deepcopy(config)
    cfg["null_features"]["seed"] = seed
    df, null_names = add_null_features(df, cfg)
    df = P3.add_proxies(df, seed)
    x = features(df, null_names + P3.PROXIES)
    y = df["qe"].to_numpy(float)
    aut = df["aut_id"].astype("category").cat.codes.to_numpy()
    imp_rows, pred_rows, extra = [], [], {}

    cvs = {"random_cv": KFold(5, shuffle=True, random_state=seed).split(x),
           "group_exp": GroupKFold(5, shuffle=True, random_state=seed).split(x, groups=df["exp_id"]),
           "group_aut": GroupKFold(5, shuffle=True, random_state=seed).split(x, groups=aut)}
    real_cols = [c for c in x.columns if label(c) not in ("null", "proxy")]
    for regime, gen in cvs.items():
        oof = {m: np.zeros(len(y)) for m in PRED_MODELS}
        for k, (tr, te) in enumerate(gen):
            xtr, xte = x.iloc[tr], x.iloc[te]
            # prediction models use real features only (nulls are an audit device, as in the real analysis)
            oof["lightgbm"][te] = fit_model("lightgbm", xtr[real_cols], y[tr], config,
                                            random_state=seed + k).predict(xte[real_cols])
            oof["gpboost_aut"][te] = P3.fit_other("gpboost_aut", xtr[real_cols], y[tr], config, seed + k,
                                                  groups_tr=aut[tr]).predict(xte[real_cols], aut[te])
            lm = pd.Series(np.log1p(y[tr])).groupby(df["metal"].iloc[tr].to_numpy()).mean()
            oof["metal_mean"][te] = np.expm1(df["metal"].iloc[te].map(lm).fillna(np.log1p(y[tr]).mean()).to_numpy())
            lg = fit_model("lightgbm", xtr, y[tr], config, random_state=seed + k)
            oof["lightgbm_with_nulls"][te] = lg.predict(xte)
            if regime == "group_exp":
                continue  # explanations only for RRCV and SGCV
            gp = P3.fit_other("gpboost_aut", xtr, y[tr], config, seed + k, groups_tr=aut[tr])
            r = np.random.default_rng(seed + 50 + k)
            methods = {"LGBM_split": lgbm_importance(lg, "split"), "LGBM_gain": lgbm_importance(lg, "gain"),
                       "LGBM_SHAP": shap_full(lg, xte),
                       "LGBM_permutation": permutation_importance_table(lg, xte, y[te], seed + k),
                       "GPB_SHAP": P3.shap_importance(gp, xte),
                       "GPB_permutation": P3.permutation(gp, xte, y[te], r, groups=aut[te])}
            for name, fr in methods.items():
                fr = fr[["feature", "importance"]].copy()
                fr["feature"] = fr["feature"].str.removeprefix("num__")
                tot = fr["importance"].clip(lower=0).sum()
                fr["importance_share"] = fr["importance"].clip(lower=0) / tot if tot > 0 else 0.0
                imp_rows.append({**scen, "regime": regime, "fold": k, "method": name, **score(fr)})
        for m, p in oof.items():
            pred_rows.append({**scen, "regime": regime, "model": m, **logm(y, p)})

    # True transfer error: train on all 23 studies, predict 10 NEW studies
    xe = features(ext.assign(**{c: np.nan for c in null_names + P3.PROXIES}), null_names + P3.PROXIES)
    # nulls for new studies drawn from the same null distributions (independent of y)
    rr = np.random.default_rng(seed + 999)
    xe["null_random_normal"] = rr.normal(size=len(xe)); xe["null_random_uniform"] = rr.uniform(-1, 1, len(xe))
    xe["null_random_binary"] = rr.integers(0, 2, len(xe))
    xe["null_perm_ph"] = rr.permutation(ext["ph"].to_numpy()); xe["null_perm_ce"] = rr.permutation(ext["ce"].to_numpy())
    se = {a: rr.normal() for a in ext["aut_id"].unique()}; ee = {a: rr.normal() for a in ext["exp_id"].unique()}
    xe["null_study_random_effect"] = ext["aut_id"].map(se).to_numpy(); xe["null_exp_random_effect"] = ext["exp_id"].map(ee).to_numpy()
    ce = np.log1p(ext["ce"]); xe["null_proxy_ce"] = ce + rr.normal(scale=0.5 * float(np.nanstd(ce)), size=len(xe))
    xe["null_proxy_ph"] = ext["ph"] + rr.normal(scale=0.5 * float(np.nanstd(ext["ph"])) if ext["ph"].notna().any() else 0, size=len(xe))
    ye = ext["qe"].to_numpy(float)
    lgn = fit_model("lightgbm", x, y, config, random_state=seed)
    lg = fit_model("lightgbm", x[real_cols], y, config, random_state=seed)
    gp = P3.fit_other("gpboost_aut", x[real_cols], y, config, seed, groups_tr=aut)
    lm = pd.Series(np.log1p(y)).groupby(df["metal"].to_numpy()).mean()
    new_g = aut.max() + 1 + ext["aut_id"].astype("category").cat.codes.to_numpy()
    for m, p in {"lightgbm": lg.predict(xe[real_cols]),
                 "lightgbm_with_nulls": lgn.predict(xe[x.columns]),
                 "gpboost_aut": gp.predict(xe[real_cols], new_g),
                 "metal_mean": np.expm1(ext["metal"].map(lm).fillna(np.log1p(y).mean()).to_numpy())}.items():
        pred_rows.append({**scen, "regime": "true_new_studies", "model": m, **logm(ye, p)})
    cov = gp.gp_model.get_cov_pars()
    extra["icc_study_gpboost"] = float(cov.iloc[0, 1] / (cov.iloc[0, 0] + cov.iloc[0, 1]))
    extra["gpboost_rounds_full"] = gp.n_rounds

    bor_rows = []
    if boruta_iter > 0:
        for kind in ["row", "group"]:
            b = boruta(x, np.log1p(y), aut, kind, seed + 7, boruta_iter)
            bor_rows.append(b.assign(**scen, shadow=kind))
    return {"imp": imp_rows, "pred": pred_rows, "boruta": bor_rows,
            "meta": {**scen, **extra, "n_rows": len(df), "n_exp": df["exp_id"].nunique(),
                     "ph_missing_rows": float(df["ph"].isna().mean()), "runtime_s": round(time.time() - t0, 1)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--n-studies", type=int, nargs="+", default=[23])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--missing", choices=["both", "yes", "no"], default="both")
    ap.add_argument("--out", default=None, help="output directory relative to the repository root")
    args = ap.parse_args()
    config = load_config()
    config["models"]["lightgbm"]["n_jobs"] = 1

    miss = {"both": [False, True], "yes": [True], "no": [False]}[args.missing]
    grid = [(n, s, m) for n in args.n_studies for s in args.sigmas for m in miss]
    if args.quick:
        tasks, b_iter, OUTD = [(23, 0.0, False, 0), (23, 1.0, True, 0)], 10, OUT.with_name("phase3_simulation_quick")
    else:
        tasks, b_iter, OUTD = [(n, s, m, r) for n, s, m in grid for r in range(args.reps)], 20, OUT
    if args.out:
        OUTD = ROOT / args.out
    t0 = time.time()
    res = Parallel(n_jobs=args.jobs, verbose=5)(delayed(one_replicate)(config, s, m, r, b_iter, n)
                                                for n, s, m, r in tasks)
    OUTD.mkdir(parents=True, exist_ok=True)
    imp = pd.DataFrame([row for r in res for row in r["imp"]])
    pred = pd.DataFrame([row for r in res for row in r["pred"]])
    meta = pd.DataFrame([r["meta"] for r in res])
    imp.to_csv(OUTD / "S_importance_scores_by_fold.csv", index=False)
    pred.to_csv(OUTD / "S_prediction_r2log.csv", index=False)
    meta.to_csv(OUTD / "S_replicate_meta.csv", index=False)
    keys = ["n_studies", "sigma_s", "missing"]
    imp.groupby(keys + ["regime", "method"], as_index=False).mean(numeric_only=True).drop(columns=["rep", "fold"]) \
        .to_csv(OUTD / "S_importance_summary.csv", index=False)
    for metric in ["r2_log", "rmse_log"]:
        pv = pred.pivot_table(index=keys + ["rep", "model"], columns="regime", values=metric).reset_index()
        for reg in ["random_cv", "group_exp", "group_aut"]:
            pv[f"bias_{reg}"] = pv[reg] - pv["true_new_studies"]
        pv.to_csv(OUTD / f"S_cv_vs_truth_{metric}_by_rep.csv", index=False)
        pv.groupby(keys + ["model"], as_index=False).mean(numeric_only=True).drop(columns="rep") \
            .to_csv(OUTD / f"S_cv_vs_truth_{metric}_summary.csv", index=False)
    bor = [b for r in res for b in r["boruta"]]
    if bor:
        bor = pd.concat(bor, ignore_index=True)
        bor.to_csv(OUTD / "S_boruta_by_rep.csv", index=False)
        bs = (bor.groupby(keys + ["shadow", "rep", "label"])["confirmed"].mean().reset_index()
              .groupby(keys + ["shadow", "label"], as_index=False)["confirmed"].mean())
        bs.to_csv(OUTD / "S_boruta_confirm_rate_by_label.csv", index=False)
        (bor.loc[bor["feature"].isin(["null_study_random_effect", "null_exp_random_effect"] + P3.PROXIES)]
         .groupby(keys + ["shadow", "feature"], as_index=False)["confirmed"].mean()
         .to_csv(OUTD / "S_boruta_confirm_rate_key_features.csv", index=False))
    manifest = {"python": platform.python_version(), "gpboost": gpb.__version__, "shap": shap.__version__,
                "grid": grid, "reps": 1 if args.quick else args.reps, "boruta_iter": b_iter, "quick": args.quick,
                "runtime_s": round(time.time() - t0, 1)}
    (OUTD / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

"""Uncertainty summaries for the v3 results (pre-review items P-6 and P-15).

1. Null share per importance vector (method x regime x split x null seed) -> mean and SD per method,
   SD pooled over the three regimes (writes results/phase3_v3/C_null_share_sd.csv).
2. Study-bootstrap 95% CIs (1000 replicates, whole studies resampled) of SGCV log-scale skill against the
   metal x polymer look-up baseline, and of skill differences between models
   (writes results/phase3_v3/D_sgcv_skill_bootstrap.csv).
"""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results" / "phase3_v3"

# ---- 1. null-share variability
L = pd.read_csv(R / "C_importance_by_split_long.csv")
L["is_null"] = L.feature.str.startswith("null") & ~L.feature.str.contains("proxy")
v = L.groupby(["method", "regime", "split_id", "null_seed"]).apply(
    lambda g: g.loc[g.is_null, "importance_share"].sum(), include_groups=False).rename("null_share").reset_index()
reg = v.groupby(["method", "regime"]).null_share.agg(["mean", "std", "count"]).reset_index()
out = reg.groupby("method").agg(null_share_mean=("mean", "mean"), null_share_sd_within_regime=("std", "mean"),
                                n_vectors_per_regime=("count", "mean")).reset_index()
out["null_share_sd_all"] = v.groupby("method").null_share.std().values
out.to_csv(R / "C_null_share_sd.csv", index=False, lineterminator="\n")
print(out.round(3).to_string(index=False))

# ---- 2. study bootstrap of SGCV skill
o = pd.read_csv(R / "D_oof_predictions.csv")
o = o[o.regime == "group_aut"].copy()
o["se"] = (np.log1p(o.y_true) - np.log1p(np.clip(o.y_pred, 0, None))) ** 2
models = ["lightgbm", "random_forest", "catboost", "gpboost_aut", "gpboost_aut_exp"]
base = "metal_polymer_logmean"
# sum of squared errors and counts per (model, repeat, study)
agg = o.groupby(["model", "repeat", "aut_id"]).se.agg(["sum", "count"])
studies = np.array(sorted(o.aut_id.unique()))
repeats = sorted(o.repeat.unique())


def skill_table(w):  # w: weight (multiplicity) per study
    res = {}
    for m in models + [base]:
        a = agg.loc[m]
        rm = []
        for r in repeats:
            s = a.loc[r].reindex(studies)
            rm.append(np.sqrt((s["sum"].values * w).sum() / (s["count"].values * w).sum()))
        res[m] = np.mean(rm)
    return {m: 1 - res[m] / res[base] for m in models}


point = skill_table(np.ones(len(studies)))
rng = np.random.default_rng(2026)
boot = []
for _ in range(1000):
    w = np.bincount(rng.integers(0, len(studies), len(studies)), minlength=len(studies)).astype(float)
    boot.append(skill_table(w))
B = pd.DataFrame(boot)
rows = [{"quantity": f"skill {m}", "point": point[m], "lo": B[m].quantile(0.025), "hi": B[m].quantile(0.975),
         "p_le_0": (B[m] <= 0).mean()} for m in models]
for a, b in [("gpboost_aut_exp", "lightgbm"), ("gpboost_aut_exp", "catboost"), ("gpboost_aut", "lightgbm")]:
    d = B[a] - B[b]
    rows.append({"quantity": f"skill {a} - {b}", "point": point[a] - point[b], "lo": d.quantile(0.025),
                 "hi": d.quantile(0.975), "p_le_0": (d <= 0).mean()})
res = pd.DataFrame(rows)
res.to_csv(R / "D_sgcv_skill_bootstrap.csv", index=False, lineterminator="\n")
print(res.round(3).to_string(index=False))

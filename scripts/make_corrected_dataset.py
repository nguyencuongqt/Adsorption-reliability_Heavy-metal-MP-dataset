"""Apply source-verified pH / surface-area corrections to the modelling dataset.

Evidence for every change: the authors' source-verified correction table (De_xuat_sua_pH_sa.csv, not part of this release)
Input : data/modeling_dataset.csv          (unchanged)
Output: data/modeling_dataset_v2.csv
        data/modeling_dataset_v2_changelog.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "modeling_dataset.csv"
DST = ROOT / "data" / "modeling_dataset_v2.csv"
LOG = ROOT / "data" / "modeling_dataset_v2_changelog.csv"

# (selector, column, new value, reason)
CORRECTIONS = [
    (lambda d: d.exp_id == "AUT15_EXP05", "sa", 0.263,
     "Zhao 2022 Table 1 (aged PBT 0.263 m2/g); dataset had Excel fill-series 1.263..9.263"),
    (lambda d: d.aut_id == "AUT04", "ph", np.nan,
     "Mao 2020: adsorption in ultrapure water, pH not reported; 4.0 unsupported"),
    (lambda d: d.aut_id == "AUT06", "ph", np.nan,
     "Gao 2021: adsorption in natural seawater, pH not reported; 7.0 unsupported"),
    (lambda d: d.aut_id == "AUT08", "ph", 6.0, "Yu 2021 p.2: isotherms 'at pH 6'"),
    (lambda d: d.aut_id == "AUT13", "ph", 6.0, "Tang 2022 p.2: 'solution pH value was adjusted to 6.0'"),
    (lambda d: (d.aut_id == "AUT10") & (d.ret_pp == 1), "sa", 1.74, "Li 2022 (Pb/Cd) p.3: PP SSA 1.74 m2/g"),
    (lambda d: (d.aut_id == "AUT19") & (d.ret_pla == 1) & (d.ags_aged == 0), "sa", 0.531,
     "Zhang 2024 Table 1: pristine PLA 0.531 m2/g"),
]


def main() -> None:
    df = pd.read_csv(SRC)
    out = df.copy()
    log = []
    for select, col, value, reason in CORRECTIONS:
        mask = select(out)
        if not mask.any():
            raise RuntimeError(f"selector matched no rows: {reason}")
        old = out.loc[mask, col].unique()
        out.loc[mask, col] = value
        out.loc[mask, f"{col}_missing"] = int(pd.isna(value))
        log.append({"rows": int(mask.sum()), "exp_ids": ";".join(sorted(out.loc[mask, "exp_id"].unique())),
                    "column": col, "old_values": ";".join(map(str, old)), "new_value": value, "reason": reason})
    # integrity: only the intended cells may differ
    changed = ~((df == out) | (df.isna() & out.isna()))
    allowed = {"ph", "sa", "ph_missing", "sa_missing"}
    assert set(changed.columns[changed.any()]) <= allowed, changed.columns[changed.any()]
    assert (out[["ph_missing"]].values.ravel() == out["ph"].isna().astype(int).values).all()
    assert (out["sa_missing"].values == out["sa"].isna().astype(int).values).all()
    out.to_csv(DST, index=False, lineterminator="\n")
    pd.DataFrame(log).to_csv(LOG, index=False, lineterminator="\n")
    print(pd.DataFrame(log)[["rows", "column", "old_values", "new_value"]].to_string())
    print("cells changed:", int(changed.values.sum()))
    by = out.groupby("aut_id").agg(ph_miss=("ph", lambda s: s.isna().mean()), sa_miss=("sa", lambda s: s.isna().mean()))
    print("studies with pH all-missing:", int((by.ph_miss == 1).sum()), "| partial:", int(((by.ph_miss > 0) & (by.ph_miss < 1)).sum()))
    print("rows missing pH:", int(out.ph.isna().sum()), "/", len(out), "| Cr rows with pH:",
          int(((out.metal_cr == 1) & out.ph.notna()).sum()))


if __name__ == "__main__":
    main()

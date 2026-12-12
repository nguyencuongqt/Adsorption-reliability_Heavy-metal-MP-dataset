"""Apply a second round of source-verified corrections (data v3).

Evidence: manuscript_package/Improved manuscript after rejection/EMS_draft/audit/data_v3_corrections_proposal.md
(sections A, B and C, approved by the authors). Source texts were re-extracted from the full PDFs.
Input : data/modeling_dataset_v2.csv      (unchanged)
Output: data/modeling_dataset_v3.csv
        data/modeling_dataset_v3_changelog.csv   (changes relative to v2; flag = exact | approximate)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "modeling_dataset_v2.csv"
DST = ROOT / "data" / "modeling_dataset_v3.csv"
LOG = ROOT / "data" / "modeling_dataset_v3_changelog.csv"

# (id, selector, column, new value, flag, reason)
CORRECTIONS = [
    ("A1", lambda d: d.aut_id == "AUT14", "rpm", 150.0, "exact",
     "Wang 2022 (STOTEN 845, 157109) Sect. 2.3: isotherm vials 'shaken at 150 rpm and 25 C for 48 h'; v2 had 140"),
    ("A2", lambda d: (d.exp_id == "AUT11_EXP03") & d.temp.isna(), "temp", 5.0, "exact",
     "Li 2022c: isotherms at 278-308 K; the other rows of AUT11_EXP03 are 5 C (single blank cell)"),
    ("A3", lambda d: d.exp_id == "AUT15_EXP04", "exp_id", "AUT15_EXP03", "exact",
     "Zhao 2022 Fig. 6a: one 318 K Cd(II) isotherm of 10 points was split into EXP03 (4) and EXP04 (6)"),
    ("B1", lambda d: d.aut_id == "AUT19", "temp", 10.0, "exact",
     "Zhang 2024 Sect. 2.4: isotherm conditions 'consistent with the adsorption kinetic experiments' "
     "(10 C, 120 r/min)"),
    ("C1", lambda d: d.aut_id == "AUT14", "ph", 6.0, "approximate",
     "Wang 2022: isotherm solution pH 'about 6.0'; 'the pH value (6.0) of the adsorption solution'"),
]
# log-only entries: value already coded in v2, flagged for consistency with the approximate rule
LOG_ONLY = [
    ("C2", lambda d: d.aut_id == "AUT01", "temp", "approximate",
     "Li 2019: 'room temperature'; coded 25 C in v1/v2 (unchanged)"),
]


def main() -> None:
    df = pd.read_csv(SRC)
    out = df.copy()
    log = []
    for cid, select, col, value, flag, reason in CORRECTIONS:
        mask = select(out)
        if not mask.any():
            raise RuntimeError(f"{cid}: selector matched no rows")
        old = out.loc[mask, col].unique()
        exps = ";".join(sorted(out.loc[mask, "exp_id"].unique()))
        if col == "exp_id":
            keep = out.loc[out.exp_id == value, "fold_exp_id"].iloc[0]
            out.loc[mask, "fold_exp_id"] = keep
        out.loc[mask, col] = value
        if f"{col}_missing" in out:
            out.loc[mask, f"{col}_missing"] = int(pd.isna(value))
        log.append({"id": cid, "rows": int(mask.sum()), "exp_ids": exps, "column": col,
                    "old_values": ";".join(map(str, old)), "new_value": value, "flag": flag, "reason": reason})
    for cid, select, col, flag, reason in LOG_ONLY:
        mask = select(out)
        v = out.loc[mask, col].unique()
        log.append({"id": cid, "rows": int(mask.sum()), "exp_ids": ";".join(sorted(out.loc[mask, "exp_id"].unique())),
                    "column": col, "old_values": ";".join(map(str, v)), "new_value": ";".join(map(str, v)),
                    "flag": flag, "reason": reason})

    # integrity: only intended columns differ; missing indicators agree with values
    changed = ~((df == out) | (df.isna() & out.isna()))
    allowed = {"ph", "temp", "rpm", "exp_id", "fold_exp_id", "ph_missing", "temp_missing", "rpm_missing"}
    assert set(changed.columns[changed.any()]) <= allowed, changed.columns[changed.any()]
    for c in ["ph", "temp", "rpm", "sa"]:
        assert (out[f"{c}_missing"].values == out[c].isna().astype(int).values).all(), c
    # experiment-level covariates must be constant within each experiment
    for c in ["ph", "temp", "rpm", "sa", "ags_aged", "metal_cd", "metal_cr", "metal_hg"]:
        nun = out.groupby("exp_id")[c].nunique(dropna=False)
        assert (nun == 1).all(), (c, nun[nun > 1].index.tolist())
    assert len(out) == len(df)

    out.to_csv(DST, index=False, lineterminator="\n")
    pd.DataFrame(log).to_csv(LOG, index=False, lineterminator="\n")
    print(pd.DataFrame(log)[["id", "rows", "column", "old_values", "new_value", "flag"]].to_string())
    print("cells changed:", int(changed.values.sum()))
    by = out.groupby("aut_id").ph.apply(lambda s: s.isna().mean())
    print("rows:", len(out), "| experiments:", out.exp_id.nunique(), "| studies:", out.aut_id.nunique())
    print("pH missing: %.1f%% | studies none/all reported: %d/%d" % (
        100 * out.ph.isna().mean(), int((by == 1).sum()), int((by == 0).sum())))
    print("temp missing: %.1f%% | rpm missing: %.1f%% | SA missing: %.1f%%" % (
        100 * out.temp.isna().mean(), 100 * out.rpm.isna().mean(), 100 * out.sa.isna().mean()))
    print("Cr rows with pH:", int(((out.metal_cr == 1) & out.ph.notna()).sum()))


if __name__ == "__main__":
    main()

"""Re-run every analysis reported in the article, in order, with the settings used for the published results.

Usage (from the repository root):  python scripts/reproduce_all.py [--only STEP ...]
Total runtime on an 8-core laptop is roughly 8-10 hours; each step can also be run on its own (see README).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS = "data/modeling_dataset_v3.csv"
STEPS = {
    "phase1": [["scripts/run_phase1_reanalysis.py", "--part", "A", "--dataset", DS, "--out", "results/phase1_v3"],
               ["scripts/run_phase1_reanalysis.py", "--part", "B", "--dataset", DS, "--out", "results/phase1_v3"]],
    "phase2": [["scripts/run_phase2_missing.py", "--part", "M", "T", "P", "--dataset", DS, "--out", "results/phase2_v3"],
               ["scripts/run_phase2_missing.py", "--part", "N", "--dataset", DS, "--out", "results/phase2_v3"]],
    "phase3": [["scripts/run_phase3_models.py", "--part", "C", "--dataset", DS, "--out", "results/phase3_v3"],
               ["scripts/run_phase3_models.py", "--part", "D", "--dataset", DS, "--out", "results/phase3_v3"],
               ["scripts/uncertainty_v3.py"]],
    "shadows_real": [["scripts/run_phase3_group_shadow_real.py", "--dataset", DS, "--n-seeds", "20",
                      "--out", "results/phase3_group_shadow_real_v3_s20"]],
    "simulation": [["scripts/run_phase3_simulation.py", "--out", "results/phase3_simulation"],
                   ["scripts/run_phase3_simulation.py", "--n-studies", "60", "120", "--sigmas", "0.5", "1.0",
                    "--missing", "yes", "--out", "results/phase3_simulation_nstudies"]],
    "shadow_validation": [["scripts/run_phase3_shadow_validation.py"],
                          ["scripts/run_phase3_shadow_validation.py", "--n-studies", "60", "120", "--reps", "5",
                           "--tag", "nstudies"]],
    "nested_tuning": [["scripts/run_nested_tuning_v3.py"]],
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(STEPS), default=list(STEPS))
    args = ap.parse_args()
    for step in args.only:
        for cmd in STEPS[step]:
            print(f"[{step}] python {' '.join(cmd)}", flush=True)
            subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)

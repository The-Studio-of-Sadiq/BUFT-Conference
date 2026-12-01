"""End-to-end orchestrator for verification, ML training, evaluation, statistics, and figures."""

from __future__ import annotations

import time

from fig_pipeline import generate_fig_02
from fig_results import generate_all_result_figures
from fig_static import generate_fig_01
from ml_strat import evaluate_heldout_and_stratified
from ml_train import train_and_save
from run_eval import run_all_evaluations
from stats2 import compute_all_paired_stats
from vv import run_vv_checks


def build_figures_only() -> None:
    """Regenerate all 7 manuscript figures (fig_01.png through fig_07.png)."""
    generate_fig_01()
    generate_fig_02()
    generate_all_result_figures()
    print("[run_all] Generated fig_01.png through fig_07.png.")


def main() -> None:
    t0 = time.perf_counter()
    print("=== Step 1/6: Verification & Validation (vv.py) ===")
    vv_res = run_vv_checks()
    print(f"V&V all_passed = {vv_res['all_passed']}")

    print("=== Step 2/6: State Logging, RF Training & Calibration (ml_train.py) ===")
    tr_res = train_and_save()
    print(f"Train states = {tr_res['n_train_states']}, Calib states = {tr_res['n_calib_states']}")

    print("=== Step 3/6: Held-Out & Stratified ML Evaluation (ml_strat.py) ===")
    ms_res = evaluate_heldout_and_stratified()
    ov = ms_res["overall"]["rf_calibrated"]
    print(f"Held-out AUC = {ov['auc']:.4f}, ECE = {ov['ece']:.4f}")

    print("=== Step 4/6: Policy Tuning, 12-Scenario CRN Eval & Trade-off (run_eval.py) ===")
    ev_res = run_all_evaluations()
    print(f"Evaluated {len(ev_res['scenarios'])} scenarios.")

    print("=== Step 5/6: Paired Statistical Analysis & Holm Correction (stats2.py) ===")
    st_res = compute_all_paired_stats()
    print(f"Computed {len(st_res['comparisons'])} paired comparison families.")

    print("=== Step 6/6: Figure Generation (fig_01.png - fig_07.png) ===")
    build_figures_only()

    elapsed = time.perf_counter() - t0
    print(f"=== Pipeline completed successfully in {elapsed:.1f} s ===")


if __name__ == "__main__":
    main()

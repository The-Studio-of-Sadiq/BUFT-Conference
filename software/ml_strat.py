"""Held-out classifier metrics, reliability curves, stratification, and stress test (Section 8.2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from config import (
    FEATURE_NAMES,
    HELDOUT_SEEDS,
    MODELS_DIR,
    OOR_STRESS_SEEDS,
    RESULTS_DIR,
)
from ml_train import collect_logged_states, records_to_arrays
from sim import LoggedDecisionState


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> Tuple[float, List[Dict[str, float]]]:
    """Compute Expected Calibration Error and bin-level reliability stats (equal-width bins)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    bins_info: List[Dict[str, float]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_p = float(probs[mask].mean())
            obs_f = float(y_true[mask].mean())
            ece += (cnt / n) * abs(obs_f - avg_p)
            bins_info.append(
                {
                    "bin_lo": float(lo),
                    "bin_hi": float(hi),
                    "count": cnt,
                    "mean_pred": avg_p,
                    "obs_freq": obs_f,
                }
            )
    return float(ece), bins_info


def calibration_slope_intercept(y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    """Estimate Cox logistic calibration slope and intercept on logit(p)."""
    p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
    if len(np.unique(y_true)) < 2:
        return 1.0, 0.0
    lr = LogisticRegression(C=1e9, max_iter=1000)
    lr.fit(logits, y_true)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def evaluate_prob_model(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    """Compute discrimination and calibration metrics for probability predictions."""
    p_clip = np.clip(probs, 1e-12, 1.0 - 1e-12)
    auc = float(roc_auc_score(y_true, probs))
    brier = float(brier_score_loss(y_true, probs))
    ll = float(log_loss(y_true, p_clip))
    ece, bins = compute_ece(y_true, probs, n_bins=10)
    slope, intercept = calibration_slope_intercept(y_true, probs)
    return {
        "n": int(len(y_true)),
        "prevalence": float(y_true.mean()),
        "mean_pred": float(probs.mean()),
        "auc": auc,
        "brier": brier,
        "log_loss": ll,
        "ece": ece,
        "cal_slope": slope,
        "cal_intercept": intercept,
        "reliability_bins": bins,
    }


def evaluate_heldout_and_stratified(
    heldout_seeds: Sequence[int] = HELDOUT_SEEDS,
    oor_seeds: Sequence[int] = OOR_STRESS_SEEDS,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Dict[str, Any]:
    """Run held-out classification evaluation, stratification, and OOR stress test."""
    bundle_path = models_dir / "rf_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Trained model bundle not found at {bundle_path}; run ml_train.py first.")
    bundle = joblib.load(bundle_path)
    rf_model = bundle["rf_model"]
    calibrator = bundle["calibrator"]
    logreg_model = bundle["logreg_model"]

    heldout_records: List[LoggedDecisionState] = collect_logged_states(
        heldout_seeds, rollout_offset=240_000
    )
    x_test, y_test, slack_test = records_to_arrays(heldout_records)

    rf_raw_p = rf_model.predict_proba(x_test)[:, 1]
    rf_cal_p = np.clip(calibrator.predict(rf_raw_p), 0.0, 1.0)
    logreg_p = logreg_model.predict_proba(x_test)[:, 1]
    slack_auc = float(roc_auc_score(y_test, -slack_test))

    overall = {
        "rf_raw": evaluate_prob_model(y_test, rf_raw_p),
        "rf_calibrated": evaluate_prob_model(y_test, rf_cal_p),
        "logistic_regression": evaluate_prob_model(y_test, logreg_p),
        "slack_rule": {"auc": slack_auc},
    }

    # Stratified evaluation (Table 15)
    strata_masks: Dict[str, np.ndarray] = {
        "Mix: low": np.array([r.mix_level == "low" for r in heldout_records]),
        "Mix: medium": np.array([r.mix_level == "medium" for r in heldout_records]),
        "Mix: high": np.array([r.mix_level == "high" for r in heldout_records]),
        "p_d = 0": np.array([abs(r.p_d - 0.0) < 1e-9 for r in heldout_records]),
        "p_d = 0.10": np.array([abs(r.p_d - 0.10) < 1e-9 for r in heldout_records]),
        "p_d = 0.25": np.array([abs(r.p_d - 0.25) < 1e-9 for r in heldout_records]),
    }

    stratified: Dict[str, Any] = {}
    for label, mask in strata_masks.items():
        m_res = evaluate_prob_model(y_test[mask], rf_cal_p[mask])
        m_res["auc_slack_rule"] = float(roc_auc_score(y_test[mask], -slack_test[mask]))
        stratified[label] = m_res

    # Out-of-range stress test at p_d = 0.40, high mix, 2 AMRs
    oor_records = collect_logged_states(
        oor_seeds,
        mix_levels=("high",),
        delay_probs=(0.40,),
        fleet_sizes=(2,),
        rollout_offset=320_000,
    )
    x_oor, y_oor, slack_oor = records_to_arrays(oor_records)
    oor_raw_p = rf_model.predict_proba(x_oor)[:, 1]
    oor_cal_p = np.clip(calibrator.predict(oor_raw_p), 0.0, 1.0)
    oor_res = {
        "rf_raw": evaluate_prob_model(y_oor, oor_raw_p),
        "rf_calibrated": evaluate_prob_model(y_oor, oor_cal_p),
        "auc_slack_rule": float(roc_auc_score(y_oor, -slack_oor)),
    }

    feature_importances = {
        name: float(val)
        for name, val in zip(FEATURE_NAMES, rf_model.feature_importances_)
    }

    output = {
        "overall": overall,
        "stratified": stratified,
        "oor_stress_pd40": oor_res,
        "feature_importances": feature_importances,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "ml_strat.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main() -> None:
    res = evaluate_heldout_and_stratified()
    ov = res["overall"]["rf_calibrated"]
    print(
        f"[ml_strat] Held-out n={ov['n']}, prev={ov['prevalence']:.3f}, "
        f"AUC={ov['auc']:.4f}, Brier={ov['brier']:.4f}, ECE={ov['ece']:.4f}, "
        f"slope={ov['cal_slope']:.2f}"
    )


if __name__ == "__main__":
    main()

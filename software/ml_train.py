"""State logging, Monte-Carlo roll-out labelling, RF training, and isotonic calibration (Section 7.5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    CALIB_SEEDS,
    FEATURE_NAMES,
    MODELS_DIR,
    RESULTS_DIR,
    RF_MAX_FEATURES,
    RF_MIN_SAMPLES_LEAF,
    RF_N_ESTIMATORS,
    TRAIN_SEEDS,
)
from sim import (
    LoggedDecisionState,
    PolicyConfig,
    generate_exogenous_streams,
    run_simulation,
)

BASELINE_POLICIES: Tuple[PolicyConfig, ...] = (
    PolicyConfig(policy_type="M1", reorder_point=8),
    PolicyConfig(policy_type="M2"),
    PolicyConfig(policy_type="M3", slack_margin_s=300.0),
)


def collect_logged_states(
    seeds: Sequence[int],
    mix_levels: Sequence[str] = ("low", "medium", "high"),
    delay_probs: Sequence[float] = (0.0, 0.10, 0.25),
    fleet_sizes: Sequence[int] = (1, 2, 3),
    rollout_offset: int = 80_000,
) -> List[LoggedDecisionState]:
    """Run shifts across mix/delay/fleet combinations and collect labelled decision states."""
    records: List[LoggedDecisionState] = []
    shift_idx = 0
    for seed in seeds:
        for mix_level in mix_levels:
            for p_d in delay_probs:
                streams = generate_exogenous_streams(seed=seed, mix_level=mix_level, p_d=p_d)
                for n_amrs in fleet_sizes:
                    policy = BASELINE_POLICIES[shift_idx % len(BASELINE_POLICIES)]
                    shift_idx += 1
                    _, logged = run_simulation(
                        streams=streams,
                        n_amrs=n_amrs,
                        policy=policy,
                        log_states=True,
                        rollout_seed=seed * 100 + rollout_offset + shift_idx,
                    )
                    records.extend(logged)
    return records


def records_to_arrays(
    records: Sequence[LoggedDecisionState],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert logged records to (X, y, slack) arrays."""
    x_mat = np.asarray([r.features for r in records], dtype=np.float64)
    y_vec = np.asarray([r.label for r in records], dtype=np.int64)
    slack_vec = np.asarray([r.slack_s for r in records], dtype=np.float64)
    return x_mat, y_vec, slack_vec


def train_and_save(
    train_seeds: Sequence[int] = TRAIN_SEEDS,
    calib_seeds: Sequence[int] = CALIB_SEEDS,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Dict[str, object]:
    """Train Random Forest, fit isotonic calibrator & logistic baseline, and persist artifacts."""
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_records = collect_logged_states(train_seeds, rollout_offset=80_000)
    calib_records = collect_logged_states(calib_seeds, rollout_offset=160_000)

    x_train, y_train, _ = records_to_arrays(train_records)
    x_calib, y_calib, _ = records_to_arrays(calib_records)

    rf_model = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        max_features=RF_MAX_FEATURES,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(x_train, y_train)

    raw_calib_probs = rf_model.predict_proba(x_calib)[:, 1]
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    calibrator.fit(raw_calib_probs, y_calib)

    logreg_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    logreg_model.fit(x_train, y_train)

    bundle = {
        "rf_model": rf_model,
        "calibrator": calibrator,
        "logreg_model": logreg_model,
        "feature_names": list(FEATURE_NAMES),
        "train_seeds": list(train_seeds),
        "calib_seeds": list(calib_seeds),
    }
    bundle_path = models_dir / "rf_bundle.joblib"
    joblib.dump(bundle, bundle_path)

    importances = {
        name: float(val)
        for name, val in zip(FEATURE_NAMES, rf_model.feature_importances_)
    }
    summary = {
        "n_train_shifts": len(train_seeds) * 27,
        "n_calib_shifts": len(calib_seeds) * 27,
        "total_train_calib_shifts": (len(train_seeds) + len(calib_seeds)) * 27,
        "n_train_states": int(len(y_train)),
        "n_calib_states": int(len(y_calib)),
        "train_prevalence": float(y_train.mean()),
        "calib_prevalence": float(y_calib.mean()),
        "feature_importances": importances,
        "model_bundle_path": str(bundle_path),
    }
    out_path = results_dir / "ml_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    summary = train_and_save()
    print(
        f"[ml_train] Trained on {summary['n_train_states']} states ({summary['n_train_shifts']} shifts), "
        f"calibrated on {summary['n_calib_states']} states ({summary['n_calib_shifts']} shifts)."
    )


if __name__ == "__main__":
    main()

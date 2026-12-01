"""Verification and validation checks following Sargent (Section 7.9 & Table 13)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from config import (
    AMR_SPEED_MPS,
    LOAD_TIME_S,
    RESULTS_DIR,
    SHIFT_LENGTH_S,
    UNLOAD_TIME_S,
    VV_SEEDS,
    WORKSTATION_DISTANCES_M,
)
from sim import PolicyConfig, generate_exogenous_streams, run_simulation


def run_vv_checks(
    seeds: Sequence[int] = VV_SEEDS,
    results_dir: Path = RESULTS_DIR,
) -> Dict[str, Any]:
    """Run all four verification checks from Table 13 and save vv_results.json."""
    # Check 1: Conservation of pieces across 90 runs (30 seeds x 3 mix levels)
    conservation_violations = 0
    conservation_runs = 0
    for mix_level in ("low", "medium", "high"):
        for seed in seeds:
            streams = generate_exogenous_streams(seed=seed, mix_level=mix_level, p_d=0.10)
            metrics, _ = run_simulation(
                streams=streams,
                n_amrs=2,
                policy=PolicyConfig(policy_type="M1", reorder_point=8),
            )
            conservation_runs += 1
            if metrics.conservation_error != 0:
                conservation_violations += 1

    # Check 2: Null policy (never dispatch) across 30 runs
    null_diffs: List[int] = []
    for seed in seeds:
        streams = generate_exogenous_streams(seed=seed, mix_level="high", p_d=0.10)
        metrics, _ = run_simulation(
            streams=streams,
            n_amrs=2,
            policy=PolicyConfig(policy_type="null"),
        )
        null_diffs.append(abs(metrics.throughput_pieces - metrics.initial_total_stock))

    # Check 3: Unlimited fleet (50 AMRs), Kanban R = 12 across 30 runs
    unlimited_starv: List[float] = []
    for seed in seeds:
        streams = generate_exogenous_streams(seed=seed, mix_level="high", p_d=0.10)
        metrics, _ = run_simulation(
            streams=streams,
            n_amrs=50,
            policy=PolicyConfig(policy_type="M1", reorder_point=12),
        )
        unlimited_starv.append(metrics.starvation_min_per_station_h)

    # Check 4: Analytical vs simulated AMR utilization (3 AMRs, p_d = 0) across mix levels
    mean_round_trip_service_s = LOAD_TIME_S + UNLOAD_TIME_S + 2.0 * (
        float(np.mean(WORKSTATION_DISTANCES_M)) / AMR_SPEED_MPS
    )
    util_checks: Dict[str, Dict[str, float]] = {}
    for mix_level in ("low", "medium", "high"):
        sim_utils: List[float] = []
        ana_utils: List[float] = []
        for seed in seeds:
            streams = generate_exogenous_streams(seed=seed, mix_level=mix_level, p_d=0.0)
            metrics, _ = run_simulation(
                streams=streams,
                n_amrs=3,
                policy=PolicyConfig(policy_type="M1", reorder_point=8),
            )
            sim_utils.append(metrics.amr_utilization_pct)
            ana_util = 100.0 * (metrics.deliveries * mean_round_trip_service_s) / (3.0 * SHIFT_LENGTH_S)
            ana_utils.append(ana_util)
        sim_mean = float(np.mean(sim_utils))
        ana_mean = float(np.mean(ana_utils))
        util_checks[mix_level] = {
            "analytical_pct": ana_mean,
            "simulated_pct": sim_mean,
            "abs_diff_pp": abs(ana_mean - sim_mean),
        }

    all_passed = (
        conservation_violations == 0
        and max(null_diffs) == 0
        and float(np.mean(unlimited_starv)) < 0.05
        and all(v["abs_diff_pp"] < 2.0 for v in util_checks.values())
    )

    output = {
        "all_passed": all_passed,
        "conservation_check": {
            "n_runs": conservation_runs,
            "violations": conservation_violations,
        },
        "null_policy_check": {
            "n_runs": len(null_diffs),
            "max_abs_diff_pieces": int(max(null_diffs)),
        },
        "unlimited_fleet_check": {
            "n_runs": len(unlimited_starv),
            "n_amrs": 50,
            "mean_starvation_min_per_station_h": float(np.mean(unlimited_starv)),
            "max_starvation_min_per_station_h": float(np.max(unlimited_starv)),
        },
        "utilization_check": util_checks,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "vv_results.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main() -> None:
    res = run_vv_checks()
    print(
        f"[vv] Passed={res['all_passed']} | "
        f"Conservation violations={res['conservation_check']['violations']}/{res['conservation_check']['n_runs']} | "
        f"Null max diff={res['null_policy_check']['max_abs_diff_pieces']} | "
        f"Unlimited 50-AMR mean starv={res['unlimited_fleet_check']['mean_starvation_min_per_station_h']:.4f}"
    )


if __name__ == "__main__":
    main()

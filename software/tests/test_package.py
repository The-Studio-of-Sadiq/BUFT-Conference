"""Unit and integration test suite for amr-garment-dispatch."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from config import FEATURE_NAMES, MIX_LEVELS, SCENARIOS
from fig_pipeline import generate_fig_02
from fig_static import generate_fig_01
from ml_strat import compute_ece, evaluate_heldout_and_stratified
from ml_train import train_and_save
from sim import (
    ModelPredictor,
    PolicyConfig,
    generate_exogenous_streams,
    lognormal_mu_sigma,
    run_simulation,
)
from stats2 import holm_bonferroni, paired_summary
from vv import run_vv_checks


def test_lognormal_parameterization() -> None:
    rng = np.random.default_rng(12345)
    mu, sig = lognormal_mu_sigma(50.0, 0.25)
    draws = np.exp(mu + sig * rng.standard_normal(100_000))
    assert math.isclose(float(draws.mean()), 50.0, rel_tol=0.01)
    assert math.isclose(float(draws.std() / draws.mean()), 0.25, rel_tol=0.02)


def test_exogenous_streams_determinism_and_conservation() -> None:
    s1 = generate_exogenous_streams(seed=7, mix_level="high", p_d=0.10)
    s2 = generate_exogenous_streams(seed=7, mix_level="high", p_d=0.10)
    assert s1.initial_stocks == s2.initial_stocks
    assert np.array_equal(s1.outbound_factors, s2.outbound_factors)

    for p_cfg in (
        PolicyConfig(policy_type="null"),
        PolicyConfig(policy_type="M1", reorder_point=8),
        PolicyConfig(policy_type="M2"),
        PolicyConfig(policy_type="M3", slack_margin_s=300.0),
    ):
        m1, _ = run_simulation(s1, n_amrs=2, policy=p_cfg)
        m2, _ = run_simulation(s2, n_amrs=2, policy=p_cfg)
        assert m1 == m2
        assert m1.conservation_error == 0


def test_null_and_unlimited_fleet_invariants() -> None:
    streams = generate_exogenous_streams(seed=42, mix_level="high", p_d=0.10)
    null_m, _ = run_simulation(streams, n_amrs=2, policy=PolicyConfig(policy_type="null"))
    assert null_m.deliveries == 0
    assert null_m.throughput_pieces == null_m.initial_total_stock

    unlim_m, _ = run_simulation(streams, n_amrs=50, policy=PolicyConfig(policy_type="M1", reorder_point=12))
    assert unlim_m.starvation_min_per_station_h < 0.05
    assert unlim_m.conservation_error == 0


def test_state_logging_and_ml_pipeline(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"

    streams = generate_exogenous_streams(seed=11, mix_level="medium", p_d=0.10)
    _, logged = run_simulation(
        streams=streams,
        n_amrs=2,
        policy=PolicyConfig(policy_type="M1", reorder_point=8),
        log_states=True,
    )
    assert len(logged) > 0
    for rec in logged:
        assert len(rec.features) == len(FEATURE_NAMES)
        assert rec.inv <= 14
        assert rec.label in (0, 1)

    train_sum = train_and_save(
        train_seeds=(5000,),
        calib_seeds=(6000,),
        models_dir=models_dir,
        results_dir=results_dir,
    )
    assert train_sum["n_train_states"] > 200
    assert (models_dir / "rf_bundle.joblib").exists()
    assert (results_dir / "ml_results.json").exists()

    strat_res = evaluate_heldout_and_stratified(
        heldout_seeds=(7000,),
        oor_seeds=(7100,),
        models_dir=models_dir,
        results_dir=results_dir,
    )
    assert strat_res["overall"]["rf_calibrated"]["auc"] > 0.90
    assert (results_dir / "ml_strat.json").exists()

    # Ensure ModelPredictor works cleanly inside M4a, M4b, M4c
    import joblib

    bundle = joblib.load(models_dir / "rf_bundle.joblib")
    pred = ModelPredictor(bundle["rf_model"], bundle["calibrator"])
    for ptype in ("M4a", "M4b", "M4c"):
        m, _ = run_simulation(
            streams,
            n_amrs=2,
            policy=PolicyConfig(policy_type=ptype, tau=0.1, lookahead_s=180.0, kappa=1.0),
            predictor=pred,
        )
        assert m.conservation_error == 0
        assert m.deliveries > 0


def test_holm_bonferroni_and_paired_stats() -> None:
    adj = holm_bonferroni([0.001, 0.04, 0.03])
    assert math.isclose(adj[0], 0.003)
    assert math.isclose(adj[2], 0.06)
    assert math.isclose(adj[1], 0.06)

    zero_stats = paired_summary([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert zero_stats["mean_diff"] == 0.0
    assert zero_stats["p_raw_wilcoxon"] == 1.0

    ece, bins = compute_ece(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), n_bins=5)
    assert 0.0 <= ece <= 1.0
    assert len(bins) >= 2


def test_static_figures_and_config_completeness(tmp_path: Path) -> None:
    assert len(SCENARIOS) == 12
    assert set(MIX_LEVELS.keys()) == {"low", "medium", "high"}

    f1 = generate_fig_01(tmp_path)
    f2 = generate_fig_02(tmp_path)
    assert f1.exists() and f1.stat().st_size > 10_000
    assert f2.exists() and f2.stat().st_size > 10_000


def test_vv_subset(tmp_path: Path) -> None:
    vv_res = run_vv_checks(seeds=(2000, 2001, 2002), results_dir=tmp_path)
    assert vv_res["all_passed"] is True
    assert vv_res["conservation_check"]["violations"] == 0
    assert vv_res["null_policy_check"]["max_abs_diff_pieces"] == 0

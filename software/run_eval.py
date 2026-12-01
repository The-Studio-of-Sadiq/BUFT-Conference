"""Parameter tuning, 12-scenario CRN evaluation, and trade-off sweep (Sections 7.6 & 8.3-8.8)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np

from config import (
    EVAL_SEEDS,
    MODELS_DIR,
    POLICY_ORDER,
    RESULTS_DIR,
    SCENARIOS,
    TRADEOFF_SEEDS,
    TUNING_SCENARIOS,
    TUNING_SEEDS,
)
from sim import (
    ExogenousStreams,
    ModelPredictor,
    PolicyConfig,
    SimulationMetrics,
    generate_exogenous_streams,
    run_simulation,
)


def load_predictor(models_dir: Path = MODELS_DIR) -> ModelPredictor:
    bundle_path = models_dir / "rf_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found at {bundle_path}; run ml_train.py first.")
    bundle = joblib.load(bundle_path)
    return ModelPredictor(rf_model=bundle["rf_model"], calibrator=bundle["calibrator"])


def evaluate_policy_on_streams(
    streams_list: Sequence[Tuple[ExogenousStreams, int]],
    policy: PolicyConfig,
    predictor: Optional[ModelPredictor] = None,
) -> List[SimulationMetrics]:
    """Run one policy across a list of (streams, n_amrs) shift configurations."""
    return [
        run_simulation(streams=st, n_amrs=n_amrs, policy=policy, predictor=predictor)[0]
        for st, n_amrs in streams_list
    ]


def summarize_metrics(runs: Sequence[SimulationMetrics]) -> Dict[str, Dict[str, float]]:
    """Compute mean and sample SD across replications for all indicators."""
    fields = (
        "starvation_min_per_station_h",
        "starvation_pct_shift",
        "throughput_pieces",
        "amr_utilization_pct",
        "robot_distance_km",
        "avg_inventory_pieces",
        "deliveries",
        "precision_pct",
        "false_dispatch_pct",
        "late_arrival_pct",
        "cost_index_j",
    )
    summary: Dict[str, Dict[str, float]] = {}
    for f in fields:
        vals = np.asarray([getattr(r, f) for r in runs], dtype=np.float64)
        summary[f] = {
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        }
    return summary


def tune_policies(
    predictor: ModelPredictor,
    tuning_seeds: Sequence[int] = TUNING_SEEDS,
) -> Dict[str, Any]:
    """Select policy parameters on tuning seeds minimizing mean cost index J."""
    tuning_configs: List[Tuple[ExogenousStreams, int]] = []
    for mix_level, p_d, n_amrs in TUNING_SCENARIOS:
        for seed in tuning_seeds:
            tuning_configs.append((generate_exogenous_streams(seed, mix_level, p_d), n_amrs))

    # M1 Kanban grid
    m1_grid = []
    for r_val in (4, 6, 8, 10, 12):
        runs = evaluate_policy_on_streams(
            tuning_configs, PolicyConfig(policy_type="M1", reorder_point=r_val)
        )
        m1_grid.append(
            {
                "R": r_val,
                "J": float(np.mean([r.cost_index_j for r in runs])),
                "starvation": float(np.mean([r.starvation_min_per_station_h for r in runs])),
                "inventory": float(np.mean([r.avg_inventory_pieces for r in runs])),
            }
        )
    best_m1 = min(m1_grid, key=lambda x: x["J"])

    # M3 TTS grid
    m3_grid = []
    for m_val in (-60.0, 0.0, 60.0, 120.0, 180.0, 300.0, 420.0):
        runs = evaluate_policy_on_streams(
            tuning_configs, PolicyConfig(policy_type="M3", slack_margin_s=m_val)
        )
        m3_grid.append(
            {
                "m": m_val,
                "J": float(np.mean([r.cost_index_j for r in runs])),
                "starvation": float(np.mean([r.starvation_min_per_station_h for r in runs])),
                "inventory": float(np.mean([r.avg_inventory_pieces for r in runs])),
            }
        )
    best_m3 = min(m3_grid, key=lambda x: x["J"])

    # M4a & M4b grids (tau x lookahead)
    taus = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
    lambdas = (0.0, 90.0, 180.0, 270.0)

    m4a_grid = []
    m4b_grid = []
    for tau in taus:
        for lam in lambdas:
            runs_a = evaluate_policy_on_streams(
                tuning_configs,
                PolicyConfig(policy_type="M4a", tau=tau, lookahead_s=lam),
                predictor=predictor,
            )
            m4a_grid.append(
                {
                    "tau": tau,
                    "lambda_s": lam,
                    "J": float(np.mean([r.cost_index_j for r in runs_a])),
                    "starvation": float(np.mean([r.starvation_min_per_station_h for r in runs_a])),
                    "inventory": float(np.mean([r.avg_inventory_pieces for r in runs_a])),
                }
            )
            runs_b = evaluate_policy_on_streams(
                tuning_configs,
                PolicyConfig(policy_type="M4b", tau=tau, lookahead_s=lam),
                predictor=predictor,
            )
            m4b_grid.append(
                {
                    "tau": tau,
                    "lambda_s": lam,
                    "J": float(np.mean([r.cost_index_j for r in runs_b])),
                    "starvation": float(np.mean([r.starvation_min_per_station_h for r in runs_b])),
                    "inventory": float(np.mean([r.avg_inventory_pieces for r in runs_b])),
                }
            )

    best_m4a = min(m4a_grid, key=lambda x: x["J"])
    best_m4b = min(m4b_grid, key=lambda x: x["J"])

    # M4c grid (tau x kappa x lookahead)
    m4c_grid = []
    for tau in (0.05, 0.1, 0.2, 0.3):
        for kappa in (0.5, 1.0, 1.5):
            for lam in (90.0, 180.0, 270.0):
                runs_c = evaluate_policy_on_streams(
                    tuning_configs,
                    PolicyConfig(policy_type="M4c", tau=tau, kappa=kappa, lookahead_s=lam),
                    predictor=predictor,
                )
                m4c_grid.append(
                    {
                        "tau": tau,
                        "kappa": kappa,
                        "lambda_s": lam,
                        "J": float(np.mean([r.cost_index_j for r in runs_c])),
                        "starvation": float(np.mean([r.starvation_min_per_station_h for r in runs_c])),
                        "inventory": float(np.mean([r.avg_inventory_pieces for r in runs_c])),
                    }
                )
    best_m4c = min(m4c_grid, key=lambda x: x["J"])

    selected_policies = {
        "M1": PolicyConfig(policy_type="M1", reorder_point=int(best_m1["R"])),
        "M2": PolicyConfig(policy_type="M2"),
        "M3": PolicyConfig(policy_type="M3", slack_margin_s=float(best_m3["m"])),
        "M4a": PolicyConfig(
            policy_type="M4a", tau=float(best_m4a["tau"]), lookahead_s=float(best_m4a["lambda_s"])
        ),
        "M4b": PolicyConfig(
            policy_type="M4b", tau=float(best_m4b["tau"]), lookahead_s=float(best_m4b["lambda_s"])
        ),
        "M4c": PolicyConfig(
            policy_type="M4c",
            tau=float(best_m4c["tau"]),
            kappa=float(best_m4c["kappa"]),
            lookahead_s=float(best_m4c["lambda_s"]),
        ),
    }

    return {
        "m1_grid": m1_grid,
        "m3_grid": m3_grid,
        "m4a_grid": m4a_grid,
        "m4b_grid": m4b_grid,
        "m4c_grid": m4c_grid,
        "selected": {k: asdict(v) for k, v in selected_policies.items()},
        "best_tuning_costs": {
            "M1": best_m1,
            "M3": best_m3,
            "M4a": best_m4a,
            "M4b": best_m4b,
            "M4c": best_m4c,
        },
    }


def run_tradeoff_sweep(
    predictor: ModelPredictor,
    selected_configs: Dict[str, PolicyConfig],
    seeds: Sequence[int] = TRADEOFF_SEEDS,
) -> Dict[str, List[Dict[str, float]]]:
    """Sweep main parameters in the primary scenario (high mix, p_d=0.10, 2 AMRs)."""
    streams_list = [(generate_exogenous_streams(s, "high", 0.10), 2) for s in seeds]
    sweep: Dict[str, List[Dict[str, float]]] = {}

    def record_point(policy_cfg: PolicyConfig, param_label: str) -> Dict[str, float]:
        runs = evaluate_policy_on_streams(streams_list, policy_cfg, predictor=predictor)
        return {
            "param": param_label,
            "starvation": float(np.mean([r.starvation_min_per_station_h for r in runs])),
            "inventory": float(np.mean([r.avg_inventory_pieces for r in runs])),
            "J": float(np.mean([r.cost_index_j for r in runs])),
        }

    sweep["M1"] = [
        record_point(PolicyConfig(policy_type="M1", reorder_point=r), f"R={r}")
        for r in (2, 4, 6, 8, 10, 12)
    ]
    sweep["M2"] = [record_point(PolicyConfig(policy_type="M2"), "R=3")]
    sweep["M3"] = [
        record_point(PolicyConfig(policy_type="M3", slack_margin_s=float(m)), f"m={m}")
        for m in (-60, 0, 60, 120, 180, 240, 300, 360, 420)
    ]
    sweep["M4a"] = [
        record_point(
            PolicyConfig(
                policy_type="M4a",
                tau=tau,
                lookahead_s=selected_configs["M4a"].lookahead_s,
            ),
            f"tau={tau}",
        )
        for tau in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
    ]
    sweep["M4b"] = [
        record_point(
            PolicyConfig(
                policy_type="M4b",
                tau=tau,
                lookahead_s=selected_configs["M4b"].lookahead_s,
            ),
            f"tau={tau}",
        )
        for tau in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
    ]
    sweep["M4c"] = [
        record_point(
            PolicyConfig(
                policy_type="M4c",
                tau=tau,
                kappa=selected_configs["M4c"].kappa,
                lookahead_s=selected_configs["M4c"].lookahead_s,
            ),
            f"tau={tau}",
        )
        for tau in (0.05, 0.1, 0.2, 0.3, 0.5)
    ]
    return sweep


def run_all_evaluations(
    eval_seeds: Sequence[int] = EVAL_SEEDS,
    tuning_seeds: Sequence[int] = TUNING_SEEDS,
    tradeoff_seeds: Sequence[int] = TRADEOFF_SEEDS,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Dict[str, Any]:
    """Run tuning, 12-scenario CRN evaluation, and trade-off sweep, then save JSON."""
    predictor = load_predictor(models_dir)
    tuning_res = tune_policies(predictor, tuning_seeds=tuning_seeds)
    selected_configs = {
        k: PolicyConfig(**v) for k, v in tuning_res["selected"].items()
    }

    scenarios_out: List[Dict[str, Any]] = []
    for sc in SCENARIOS:
        sc_streams = [
            (generate_exogenous_streams(seed=s, mix_level=sc.mix_level, p_d=sc.p_d), sc.n_amrs)
            for s in eval_seeds
        ]
        policy_results: Dict[str, Any] = {}
        for p_key in POLICY_ORDER:
            runs = evaluate_policy_on_streams(
                sc_streams, selected_configs[p_key], predictor=predictor
            )
            policy_results[p_key] = {
                "summary": summarize_metrics(runs),
                "replications": [asdict(r) for r in runs],
            }
        scenarios_out.append(
            {
                "scenario_id": sc.scenario_id,
                "label": sc.label,
                "mix_level": sc.mix_level,
                "p_d": sc.p_d,
                "n_amrs": sc.n_amrs,
                "is_primary": sc.is_primary,
                "is_oor_stress": sc.is_oor_stress,
                "policies": policy_results,
            }
        )

    tradeoff = run_tradeoff_sweep(predictor, selected_configs, seeds=tradeoff_seeds)

    output = {
        "tuning": tuning_res,
        "scenarios": scenarios_out,
        "tradeoff_sweep": tradeoff,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "eval_results.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main() -> None:
    res = run_all_evaluations()
    sel = res["tuning"]["selected"]
    print(f"[run_eval] Selected policies: M1 R={sel['M1']['reorder_point']}, "
          f"M3 m={sel['M3']['slack_margin_s']}, "
          f"M4b tau={sel['M4b']['tau']} Lam={sel['M4b']['lookahead_s']}")
    primary = next(s for s in res["scenarios"] if s["is_primary"])
    for p_key in POLICY_ORDER:
        st = primary["policies"][p_key]["summary"]["starvation_min_per_station_h"]
        j_val = primary["policies"][p_key]["summary"]["cost_index_j"]
        print(f"  {p_key}: starvation={st['mean']:.3f}+/-{st['sd']:.3f}, J={j_val['mean']:.3f}")


if __name__ == "__main__":
    main()

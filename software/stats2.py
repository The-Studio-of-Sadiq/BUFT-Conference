"""Paired statistical analysis with 95% t-CIs, Wilcoxon tests, Holm correction, and Cohen's d_z (Section 7.8)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats

from config import RESULTS_DIR


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Apply Holm step-down correction across a family of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        cand = min(1.0, (m - rank) * float(p_val))
        running_max = max(running_max, cand)
        adjusted[orig_idx] = running_max
    return adjusted


def paired_summary(a_vals: Sequence[float], b_vals: Sequence[float]) -> Dict[str, float]:
    """Compute paired difference stats for (a - b): mean, SD, 95% t-CI, raw Wilcoxon p, Cohen's d_z."""
    arr_a = np.asarray(a_vals, dtype=np.float64)
    arr_b = np.asarray(b_vals, dtype=np.float64)
    diffs = arr_a - arr_b
    n = len(diffs)
    mean_d = float(diffs.mean())
    sd_d = float(diffs.std(ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 0 else 0.0

    if n > 1 and se_d > 0.0:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_lo = mean_d - t_crit * se_d
        ci_hi = mean_d + t_crit * se_d
        dz = mean_d / sd_d
    else:
        ci_lo = mean_d
        ci_hi = mean_d
        dz = 0.0

    if np.allclose(diffs, 0.0):
        p_raw = 1.0
    else:
        _, p_raw_val = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
        p_raw = float(p_raw_val)

    return {
        "n": int(n),
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "p_raw_wilcoxon": p_raw,
        "cohens_dz": float(dz),
    }


COMPARISONS: Tuple[Tuple[str, str, str], ...] = (
    ("M4b_vs_M1", "M4b", "M1"),
    ("M4b_vs_M3", "M4b", "M3"),
    ("M4b_vs_M4a", "M4b", "M4a"),
    ("M4c_vs_M4b", "M4c", "M4b"),
)

METRICS_TO_COMPARE: Tuple[str, ...] = (
    "starvation_min_per_station_h",
    "avg_inventory_pieces",
    "cost_index_j",
    "throughput_pieces",
)


def compute_all_paired_stats(results_dir: Path = RESULTS_DIR) -> Dict[str, Any]:
    """Compute paired comparisons and Holm-adjusted p-values across all 12 scenarios."""
    eval_path = results_dir / "eval_results.json"
    if not eval_path.exists():
        raise FileNotFoundError(f"eval_results.json not found at {eval_path}; run run_eval.py first.")
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    scenarios = eval_data["scenarios"]

    output: Dict[str, Any] = {"comparisons": {}}
    for comp_name, pol_a, pol_b in COMPARISONS:
        comp_dict: Dict[str, List[Dict[str, Any]]] = {}
        for metric in METRICS_TO_COMPARE:
            rows: List[Dict[str, Any]] = []
            raw_p_vals: List[float] = []
            for sc in scenarios:
                reps_a = sc["policies"][pol_a]["replications"]
                reps_b = sc["policies"][pol_b]["replications"]
                vals_a = [r[metric] for r in reps_a]
                vals_b = [r[metric] for r in reps_b]
                p_stats = paired_summary(vals_a, vals_b)
                raw_p_vals.append(p_stats["p_raw_wilcoxon"])
                rows.append(
                    {
                        "scenario_id": sc["scenario_id"],
                        "label": sc["label"],
                        **p_stats,
                    }
                )
            adj_p_vals = holm_bonferroni(raw_p_vals)
            for row, adj_p in zip(rows, adj_p_vals):
                row["p_holm"] = float(adj_p)
                row["significant_0_05"] = bool(adj_p < 0.05)
            comp_dict[metric] = rows
        output["comparisons"][comp_name] = comp_dict

    out_path = results_dir / "stats2.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main() -> None:
    res = compute_all_paired_stats()
    m4b_m1_starv = res["comparisons"]["M4b_vs_M1"]["starvation_min_per_station_h"]
    sig_better = sum(1 for r in m4b_m1_starv if r["significant_0_05"] and r["mean_diff"] < 0)
    print(f"[stats2] M4b vs M1 starvation significantly lower in {sig_better}/{len(m4b_m1_starv)} scenarios.")


if __name__ == "__main__":
    main()

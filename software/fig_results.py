"""Generate Figures 3-7 from ml_strat.json and eval_results.json (Section 8 & Appendix D)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from config import FIGURES_DIR, POLICY_LABELS, POLICY_ORDER, RESULTS_DIR


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required result file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def generate_fig_03(ml_strat: Dict[str, Any], figures_dir: Path) -> Path:
    """Figure 3: Reliability diagrams (raw vs calibrated RF) on held-out seeds."""
    out_path = figures_dir / "fig_03.png"
    raw_bins = ml_strat["overall"]["rf_raw"]["reliability_bins"]
    cal_bins = ml_strat["overall"]["rf_calibrated"]["reliability_bins"]

    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=220)
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
    ax.plot(
        [b["mean_pred"] for b in raw_bins],
        [b["obs_freq"] for b in raw_bins],
        "o-",
        color="#D95F02",
        lw=1.8,
        label=f"RF raw (ECE={ml_strat['overall']['rf_raw']['ece']:.4f})",
    )
    ax.plot(
        [b["mean_pred"] for b in cal_bins],
        [b["obs_freq"] for b in cal_bins],
        "s-",
        color="#1B9E77",
        lw=1.8,
        label=f"RF calibrated (ECE={ml_strat['overall']['rf_calibrated']['ece']:.4f})",
    )
    ax.set_xlabel("Mean predicted shortage probability")
    ax.set_ylabel("Observed stock-out frequency")
    ax.set_title("Reliability Diagrams on Held-Out Seeds")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def generate_fig_04(ml_strat: Dict[str, Any], figures_dir: Path) -> Path:
    """Figure 4: Impurity-based feature importance of the random forest."""
    out_path = figures_dir / "fig_04.png"
    imp = ml_strat["feature_importances"]
    items = sorted(imp.items(), key=lambda kv: kv[1], reverse=True)
    names = [k for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]

    fig, ax = plt.subplots(figsize=(7.0, 5.0), dpi=220)
    ax.barh(names, vals, color="#2B5B84", edgecolor="#1A3A57")
    ax.set_xlabel("Mean decrease in Gini impurity")
    ax.set_title("Random Forest Feature Importances")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def generate_fig_05(eval_data: Dict[str, Any], figures_dir: Path) -> Path:
    """Figure 5: Starvation by product-mix level and delay probability (2 AMRs, log scale)."""
    out_path = figures_dir / "fig_05.png"
    sc_2amr = [s for s in eval_data["scenarios"] if s["n_amrs"] == 2 and not s["is_oor_stress"]]

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=220)
    x = np.arange(len(sc_2amr))
    width = 0.13
    colors = ["#4E79A7", "#E15759", "#F28E2B", "#76B7B2", "#59A14F", "#B07AA1"]

    for p_idx, p_key in enumerate(POLICY_ORDER):
        means = []
        ci_errs = []
        for sc in sc_2amr:
            vals = np.array(
                [r["starvation_min_per_station_h"] for r in sc["policies"][p_key]["replications"]],
                dtype=np.float64,
            )
            m = float(vals.mean())
            se = float(vals.std(ddof=1) / math.sqrt(len(vals)))
            t_c = float(stats.t.ppf(0.975, df=len(vals) - 1))
            means.append(max(m, 1e-4))
            ci_errs.append(min(m - 1e-4, t_c * se) if m > 1e-4 else 0.0)
        offset = (p_idx - 2.5) * width
        ax.bar(
            x + offset,
            means,
            width=width,
            yerr=ci_errs,
            capsize=2,
            color=colors[p_idx],
            label=POLICY_LABELS[p_key],
        )

    ax.set_yscale("log")
    ax.set_ylim(0.003, 10.0)
    ax.set_xticks(x)
    ax.set_xticklabels([s["label"].replace(", 2 AMRs", "") for s in sc_2amr], rotation=20, ha="right")
    ax.set_ylabel("Starvation (min per station-hour, log scale)")
    ax.set_title("Starvation Across Product-Mix Variability and Delay Probability (2 AMRs)")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.legend(ncol=3, loc="upper left", fontsize=8.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def generate_fig_06(eval_data: Dict[str, Any], figures_dir: Path) -> Path:
    """Figure 6: Starvation-inventory trade-off in the primary scenario."""
    out_path = figures_dir / "fig_06.png"
    sweep = eval_data["tradeoff_sweep"]
    styles = {
        "M1": ("o-", "#4E79A7"),
        "M2": ("X", "#E15759"),
        "M3": ("^-", "#F28E2B"),
        "M4a": ("d--", "#76B7B2"),
        "M4b": ("s-", "#59A14F"),
        "M4c": ("v:", "#B07AA1"),
    }

    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=220)
    for p_key in POLICY_ORDER:
        pts = sweep[p_key]
        pts_sorted = sorted(pts, key=lambda d: d["inventory"])
        fmt, col = styles[p_key]
        ax.plot(
            [d["inventory"] for d in pts_sorted],
            [d["starvation"] for d in pts_sorted],
            fmt,
            color=col,
            lw=1.8,
            markersize=6,
            label=POLICY_LABELS[p_key],
        )

    ax.set_xlabel("Average on-hand inventory per workstation (pieces)")
    ax.set_ylabel("Starvation (min per station-hour)")
    ax.set_title("Starvation-Inventory Trade-Off (High Mix, p_d = 0.10, 2 AMRs)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def generate_fig_07(eval_data: Dict[str, Any], figures_dir: Path) -> Path:
    """Figure 7: Starvation by fleet size (1, 2, 3 AMRs) in high-mix p_d = 0.10 scenario."""
    out_path = figures_dir / "fig_07.png"
    fleet_ids = ("high_pd10_1amr", "high_pd10_2amr", "high_pd10_3amr")
    sc_map = {s["scenario_id"]: s for s in eval_data["scenarios"]}
    fleet_scs = [sc_map[sid] for sid in fleet_ids]

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=220)
    x = np.arange(len(fleet_scs))
    width = 0.13
    colors = ["#4E79A7", "#E15759", "#F28E2B", "#76B7B2", "#59A14F", "#B07AA1"]

    for p_idx, p_key in enumerate(POLICY_ORDER):
        means = [
            max(sc["policies"][p_key]["summary"]["starvation_min_per_station_h"]["mean"], 1e-3)
            for sc in fleet_scs
        ]
        offset = (p_idx - 2.5) * width
        ax.bar(x + offset, means, width=width, color=colors[p_idx], label=POLICY_LABELS[p_key])

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["1 AMR (Overloaded)", "2 AMRs (Adequate)", "3 AMRs (Abundant)"])
    ax.set_ylabel("Starvation (min per station-hour, log scale)")
    ax.set_title("Starvation by AMR Fleet Size (High Mix, p_d = 0.10)")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.legend(ncol=3, loc="upper right", fontsize=8.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def generate_all_result_figures(
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> List[Path]:
    """Generate Figures 3-7 from saved JSON files."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    ml_strat = _load_json(results_dir / "ml_strat.json")
    eval_data = _load_json(results_dir / "eval_results.json")
    return [
        generate_fig_03(ml_strat, figures_dir),
        generate_fig_04(ml_strat, figures_dir),
        generate_fig_05(eval_data, figures_dir),
        generate_fig_06(eval_data, figures_dir),
        generate_fig_07(eval_data, figures_dir),
    ]


def main() -> None:
    paths = generate_all_result_figures()
    for p in paths:
        print(f"[fig_results] Saved {p}")


if __name__ == "__main__":
    main()

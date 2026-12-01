"""Generate Figure 2: study methodology pipeline (Appendix D)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from config import FIGURES_DIR


def generate_fig_02(figures_dir: Path = FIGURES_DIR) -> Path:
    """Draw Figure 2 (simulator -> state logging -> roll-out -> RF + calibration -> dispatcher -> evaluation)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / "fig_02.png"

    fig, ax = plt.subplots(figsize=(11.2, 3.8), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")

    boxes = [
        (2.0, 10.0, 14.0, 10.0, "1. DES Simulator\n(8 WS, 1-3 AMRs,\nCRN streams)", "#DCE8F5", "#2B5B84"),
        (19.0, 10.0, 13.5, 10.0, "2. State Logger\n(60 s interval,\ninv <= 14, 14 feat.)", "#E8EAF6", "#3949AB"),
        (35.5, 10.0, 14.0, 10.0, "3. Roll-Out Label\n(Monte Carlo\nT_out < D -> y)", "#FFF3E0", "#E65100"),
        (52.5, 10.0, 15.0, 10.0, "4. Calibrated RF\n(100 trees + Isotonic\n+ Tree SD sigma)", "#E6F4EA", "#2E7D32"),
        (70.5, 10.0, 14.0, 10.0, "5. Dispatcher\n(15 s poll, look-ahead\nLam, risk >= tau)", "#FCE4EC", "#AD1457"),
        (87.5, 10.0, 11.0, 10.0, "6. Stats & V&V\n(12 scenarios,\nHolm p, J)", "#F3E5F5", "#6A1B9A"),
    ]

    for x, y, w, h, text, fc, ec in boxes:
        patch = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.35", facecolor=fc, edgecolor=ec, linewidth=1.6
        )
        ax.add_patch(patch)
        ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1F1F1F")

    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2] + 0.4
        x2 = boxes[i + 1][0] - 0.4
        ym = 15.0
        ax.annotate("", xy=(x2, ym), xytext=(x1, ym), arrowprops=dict(arrowstyle="->", lw=1.8, color="#333333"))

    ax.set_title("Predictive AMR Material Replenishment Pipeline", fontsize=11.5, fontweight="bold", pad=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    p = generate_fig_02()
    print(f"[fig_pipeline] Saved {p}")


if __name__ == "__main__":
    main()

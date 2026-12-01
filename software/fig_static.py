"""Generate Figure 1: simulated sewing floor layout (Appendix D)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from config import FIGURES_DIR, WORKSTATION_DISTANCES_M


def generate_fig_01(figures_dir: Path = FIGURES_DIR) -> Path:
    """Draw Figure 1 (central store, 8 workstations at 20-76 m, and AMR corridor)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / "fig_01.png"

    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=220)
    ax.set_xlim(0, 86)
    ax.set_ylim(0, 26)
    ax.axis("off")

    # Central Store
    store = patches.FancyBboxPatch(
        (2.0, 7.0),
        10.0,
        12.0,
        boxstyle="round,pad=0.3",
        facecolor="#DCE8F5",
        edgecolor="#2B5B84",
        linewidth=1.8,
    )
    ax.add_patch(store)
    ax.text(7.0, 14.0, "Central\nMaterial\nStore", ha="center", va="center", fontsize=10, fontweight="bold", color="#1A3A57")
    ax.text(7.0, 8.8, "24 pcs/bundle\nLoad: 15 s", ha="center", va="center", fontsize=7.8, color="#333333")

    # AMR Corridor
    corridor = patches.Rectangle((13.0, 10.5), 70.0, 5.0, facecolor="#F2F2F2", edgecolor="#888888", linestyle="--", linewidth=1.2)
    ax.add_patch(corridor)
    ax.text(48.0, 13.0, "AMR Bidirectional Corridor (v = 0.6 m/s; stochastic outbound delay p_d)", ha="center", va="center", fontsize=8.8, color="#444444")

    # AMR icons in corridor
    for rx in (18.5, 39.0):
        amr = patches.FancyBboxPatch(
            (rx - 1.5, 11.4),
            3.0,
            1.2,
            boxstyle="round,pad=0.15",
            facecolor="#F4A261",
            edgecolor="#B55D1C",
            linewidth=1.2,
        )
        ax.add_patch(amr)
        ax.text(rx, 12.0, "AMR", ha="center", va="center", fontsize=7, fontweight="bold", color="#222222")

    # 8 Workstations (alternating upper/lower sides of corridor, spaced linearly by distance)
    for idx, dist_m in enumerate(WORKSTATION_DISTANCES_M):
        x_pos = 16.0 + idx * 9.0
        upper = idx % 2 == 0
        y_box = 17.5 if upper else 3.5
        ws = patches.FancyBboxPatch(
            (x_pos - 3.2, y_box),
            6.4,
            5.0,
            boxstyle="round,pad=0.25",
            facecolor="#E6F4EA",
            edgecolor="#2E7D32",
            linewidth=1.4,
        )
        ax.add_patch(ws)
        ax.text(x_pos, y_box + 3.2, f"WS{idx + 1}", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1B5E20")
        ax.text(x_pos, y_box + 1.3, f"{int(dist_m)} m", ha="center", va="center", fontsize=8.2, color="#222222")

        # Connector spur to corridor
        y_edge = y_box if upper else y_box + 5.0
        y_corr = 15.5 if upper else 10.5
        ax.plot([x_pos, x_pos], [y_edge, y_corr], color="#2E7D32", linewidth=1.3)

    ax.set_title("Simulated Sewing Floor Layout (8 Workstations, 20-76 m from Store)", fontsize=11.5, fontweight="bold", pad=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    p = generate_fig_01()
    print(f"[fig_static] Saved {p}")


if __name__ == "__main__":
    main()

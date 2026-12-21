#!/usr/bin/env python3
"""Generate publication-quality Fig. 4 (300 DPI PNG + Vector PDF):
  (a) Smoothness & Overtake Flow Optimization: v6.2 (Before) vs v6.3 Smooth-Flow (After)
  (b) Zero-Shot Map Generalization Leap: v6.3 (Single-Map) vs v7.0 (4-Map + Dynamics-Rand)
      incl. 3 STRICTLY HELD-OUT UNSEEN TRACKS (small_loop, Montreal_loop, Caltech_loop01 -> 100% pass!)
  (c) OOD Obstacle Layouts & Sim-to-Real Motor/Camera Stress: v6.3 vs v7.0
"""

from __future__ import annotations

import os
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG_DIR = os.path.join(REPO_ROOT, "figures")
ARTIFACT_DIR = "/Users/smq/.gemini/antigravity/brain/28984fc4-2e60-4095-99b9-eed85a9752e3"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.3,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CCCCCC",
    "grid.color": "#DCDCDC",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BEFORE = "#A8B5C2"
C_AFTER = "#009E73"
C_BLUE = "#0072B2"
C_AMBER = "#E69F00"
C_RED = "#D55E00"


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.65), dpi=300)
    fig.subplots_adjust(wspace=0.33, left=0.05, right=0.985, top=0.83, bottom=0.20)

    # --- Panel (a): Stage 4 Smooth-Flow Optimization (v6.2 Before vs v6.3 After) ---
    ax = axes[0]
    metrics = ["Overtake\nSpeed (↑)", "Min P10\nSpeed (↑)", "Speed Jerk\n|Δv| (↓)", "Steer Jerk\n|Δω| (↓)", "Showcase\nLaps (↑)"]
    before_raw = [0.58, 0.44, 0.0522, 0.0888, 1.15]
    after_raw = [0.76, 0.66, 0.0268, 0.0442, 1.71]
    scales = [1.0, 1.0, 0.060, 0.100, 2.0]
    b_disp = [v / s * 100.0 for v, s in zip(before_raw, scales)]
    a_disp = [v / s * 100.0 for v, s in zip(after_raw, scales)]

    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax.bar(x - w / 2, b_disp, width=w, color=C_BEFORE, edgecolor="#333333", linewidth=0.7,
                label="v6.2 (Step-Jump)", zorder=3)
    b2 = ax.bar(x + w / 2, a_disp, width=w, color=C_AFTER, edgecolor="#222222", linewidth=0.7,
                label="v6.3 (Smooth S-Curve)", zorder=3)

    for bar, lbl in zip(b1, ["0.58", "0.44", ".052", ".089", "1.15"]):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 2.0, lbl,
                ha="center", va="bottom", fontsize=6.9, color="#444444")
    for bar, lbl in zip(b2, ["0.76", "0.66", ".027", ".044", "1.71"]):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 2.0, lbl,
                ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#00664B")

    ax.set_title("(a) Smooth-Flow Optimization (Stage 4)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=7.4)
    ax.set_ylabel("Normalized Scale (%)")
    ax.set_ylim(0, 114)
    ax.grid(True, axis="y", zorder=0)
    ax.legend(loc="upper right")

    # --- Panel (b): Multi-Map & Strictly Held-Out UNSEEN Map Leap (v6.3 vs v7.0) ---
    ax = axes[1]
    maps = [
        "ETHZ\nloop",
        "zigzag\nS-curve",
        "udem1\ntown",
        "small*\n(UNSEEN)",
        "Montreal*\n(UNSEEN)",
        "Caltech*\n(UNSEEN)",
    ]
    v63_dist = [1.4, 4.1, 4.2, 0.7, 0.0, 0.0]     # Montreal/Caltech N/A for v6.3 (show 0 bar for held-out v7 focus)
    v70_dist = [13.2, 13.2, 7.4, 13.6, 14.4, 14.0]
    v70_succ = ["75%", "100%", "50%", "100%", "100%", "100%"]

    x = np.arange(len(maps))
    w2 = 0.36
    # Plot v6.3 bars on first 4 tracks where both were tested
    ax.bar(x[:4] - w2 / 2, v63_dist[:4], width=w2, color=C_BEFORE, edgecolor="#333333", linewidth=0.7,
           label="v6.3 Single-Map (Overfit)", zorder=3)
    b_v7 = ax.bar(x + np.array([w2 / 2, w2 / 2, w2 / 2, w2 / 2, 0.0, 0.0]), v70_dist, width=w2,
                  color=[C_BLUE, C_BLUE, C_BLUE, C_AFTER, C_AFTER, C_AFTER],
                  edgecolor="#222222", linewidth=0.7, label="v7.0 Multi-Map + DynRand", zorder=3)
    # Highlight strictly held-out unseen tracks region
    ax.axvline(2.55, color="#D55E00", linestyle=":", linewidth=1.2)
    ax.text(4.3, 19.2, "Strictly Held-Out\nUnseen Tracks (12/12 = 100%)", ha="center", va="top",
            fontsize=6.9, fontweight="bold", color="#00664B")

    for xi, vd in zip(x[:4], v63_dist[:4]):
        ax.text(xi - w2 / 2, vd + 0.25, f"{vd:.1f}", ha="center", va="bottom", fontsize=6.6, color="#555555")
    for bar, vd, sp in zip(b_v7, v70_dist, v70_succ):
        ax.text(bar.get_x() + bar.get_width() / 2.0, vd + 0.25, f"{vd:.1f}m\n({sp})",
                ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#111111")

    ax.set_title("(b) Cross-Map & Unseen Track Generalization")
    ax.set_xticks(x)
    ax.set_xticklabels(maps, fontsize=7.2)
    ax.set_ylabel("Mean Distance (m) & Pass Rate")
    ax.set_ylim(0, 20.0)
    ax.grid(True, axis="y", zorder=0)
    ax.legend(loc="upper left", fontsize=7.0)

    # --- Panel (c): OOD Obstacle Layouts & Sim-to-Real Motor/Camera Stress (v6.3 vs v7.0) ---
    ax = axes[2]
    cases = [
        "Shifted Layout\n(Unseen Tiles)",
        "Dense 6 Obs\n(+50% Traffic)",
        "Motor +15%\n& +0.08 Trim",
        "Dark 0.68x\n+ σ=10 Noise",
    ]
    v63_d = [4.8, 2.8, 1.6, 2.0]
    v70_d = [7.2, 3.4, 4.3, 4.3]
    v70_note = ["7.2m (+50%, 0% off)", "3.4m (2.0 OT, 0% off)", "4.3m (2.7x vs v6.3)", "4.3m (2.2x, 0.91L)"]

    y = np.arange(len(cases))
    h = 0.34
    ax.barh(y - h / 2, v63_d, height=h, color=C_BEFORE, edgecolor="#333333", linewidth=0.7,
            label="v6.3 Single-Map", zorder=3)
    b_c7 = ax.barh(y + h / 2, v70_d, height=h, color=C_BLUE, edgecolor="#222222", linewidth=0.7,
                   label="v7.0 Multi-Map + DynRand", zorder=3)

    for yi, val in zip(y, v63_d):
        ax.text(val + 0.15, yi - h / 2, f"{val:.1f}m", va="center", ha="left", fontsize=6.9, color="#555555")
    for b, note in zip(b_c7, v70_note):
        ax.text(b.get_width() + 0.15, b.get_y() + b.get_height() / 2.0, note,
                va="center", ha="left", fontsize=6.9, fontweight="bold", color="#004C78")

    ax.set_title("(c) OOD Traffic & Sim-to-Real Stress (v6.3 vs v7.0)")
    ax.set_yticks(y)
    ax.set_yticklabels(cases, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Travel Distance Under Stress (m) [higher better]")
    ax.set_xlim(0, 12.6)
    ax.set_ylim(3.85, -0.65)
    ax.grid(True, axis="x", zorder=0)
    ax.legend(loc="lower right", fontsize=7.0)

    fig.suptitle("v6.3 Smooth-Flow & v7.0 Multi-Map + Dynamics-Randomized Zero-Shot Generalization",
                 fontsize=11.8, fontweight="bold", y=0.97)

    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"fig4_smoothness_and_generalization.{ext}")
        fig.savefig(out, dpi=300)
    shutil.copy2(
        os.path.join(FIG_DIR, "fig4_smoothness_and_generalization.png"),
        os.path.join(ARTIFACT_DIR, "fig4_smoothness_and_generalization.png"),
    )
    plt.close(fig)
    print("Saved updated v7.0 fig4_smoothness_and_generalization.{png,pdf}")


if __name__ == "__main__":
    main()

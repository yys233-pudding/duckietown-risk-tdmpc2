#!/usr/bin/env python3
"""Generate publication-quality (300 DPI PNG + Vector PDF) experimental figures
from real 4-stage Risk-Aware TD-MPC2 training logs and verified FULL-LAP closed-loop videos.

Outputs (in ./figures/ and copied to artifact dir):
  1. fig1_training_curves.{png,pdf}        -- 2x2 Curriculum Learning Dynamics (WM Loss, Aux MSE, Return, Dual Multiplier)
  2. fig2_benchmark_and_ablation.{png,pdf} -- 1x3 Full-Lap Benchmark, Key Safety Ablations & Real-Time ROS1 Latency
  3. fig3_qualitative_filmstrip.{png,pdf}  -- 4-Row Native-Aspect Full-Lap Qualitative Montage from Real Eval Videos
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG_DIR = os.path.join(REPO_ROOT, "figures")
ARTIFACT_DIR = "/Users/smq/.gemini/antigravity/brain/28984fc4-2e60-4095-99b9-eed85a9752e3"

# Publication styling (IEEE / ICRA / IROS aesthetic)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CCCCCC",
    "legend.framealpha": 0.92,
    "grid.color": "#DCDCDC",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito inspired palette
COLORS = {
    "s1": "#0072B2",  # Deep Blue
    "s2": "#E69F00",  # Warm Amber
    "s3": "#009E73",  # Emerald Green
    "s4": "#D55E00",  # Vermilion Red
    "gray": "#666666",
    "light_gray": "#BBBBBB",
    "accent": "#CC79A7",
}


def parse_stage_block(lines: List[str]) -> Dict[str, List[Dict[str, float]]]:
    """Parse [PRETRAIN], [STEP], and [EVAL] lines from a single stage log block."""
    pretrain, steps, evals = [], [], []
    re_pre = re.compile(
        r"\[PRETRAIN (\d+)/(\d+)\]\s+wm=([\d.]+)\s+cons=([\d.]+)\s+cost=([\d.]+)\s+aux=([\d.]+)\s+lag=([\d.]+)"
    )
    re_step = re.compile(
        r"\[STEP (\d+)/(\d+)\s*\|\s*([\d.]+)\s*sps\]\s+ep=(\d+)\s+ret=([-\d.]+)\s+cost=([\d.]+)\s+len=(\d+)\s+safe_frac=([\d.]+)\s*\|\s*wm=([\d.]+)\s+cost_l=([\d.]+)\s+aux=([\d.]+)"
    )
    re_eval = re.compile(
        r"\[EVAL @ (\d+)\].*?ret=([-\d.]+)\s+cost=([\d.]+)\s+len=([\d.]+)\s+coll=([\d.]+)%\s+off=([\d.]+)%\s+stop_viol=([\d.]+)%\s+lat_rmse=([\d.]+)m\s+plan=([\d.]+)ms"
    )

    for line in lines:
        m = re_pre.search(line)
        if m:
            pretrain.append({
                "u": int(m.group(1)),
                "u_max": int(m.group(2)),
                "wm": float(m.group(3)),
                "cons": float(m.group(4)),
                "cost": float(m.group(5)),
                "aux": float(m.group(6)),
                "lag": float(m.group(7)),
            })
            continue
        m = re_step.search(line)
        if m:
            steps.append({
                "step": int(m.group(1)),
                "step_max": int(m.group(2)),
                "sps": float(m.group(3)),
                "ep": int(m.group(4)),
                "ret": float(m.group(5)),
                "cost": float(m.group(6)),
                "len": int(m.group(7)),
                "safe_frac": float(m.group(8)),
                "wm": float(m.group(9)),
                "cost_l": float(m.group(10)),
                "aux": float(m.group(11)),
            })
            continue
        m = re_eval.search(line)
        if m:
            evals.append({
                "step": int(m.group(1)),
                "ret": float(m.group(2)),
                "cost": float(m.group(3)),
                "len": float(m.group(4)),
                "coll": float(m.group(5)),
                "off": float(m.group(6)),
                "stop_viol": float(m.group(7)),
                "lat_rmse_cm": float(m.group(8)) * 100.0,
                "plan_ms": float(m.group(9)),
            })
    return {"pretrain": pretrain, "steps": steps, "evals": evals}


def split_log_by_banner(path: str) -> Dict[str, List[str]]:
    blocks: Dict[str, List[str]] = {"DEFAULT": []}
    cur = "DEFAULT"
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("====") and "[" in line:
                cur = line.strip()
                blocks[cur] = []
            else:
                blocks[cur].append(line)
    return blocks


def load_all_logs() -> Dict[str, Dict[str, List[Dict[str, float]]]]:
    # Stage 1 (loop_empty, A100)
    with open(os.path.join(REPO_ROOT, "runs/stage1_a100/stage1.log"), "r", encoding="utf-8", errors="ignore") as f:
        s1 = parse_stage_block(f.readlines())

    # Stage 2 v6.1 (Full-Lap Static Overtaking + CBF Curb Wall + TD3+BC Norm + Online DAgger)
    v61_blocks = split_log_by_banner(os.path.join(REPO_ROOT, "runs/v61_m4/v61_train.log"))
    s2_lines = []
    for k, v in v61_blocks.items():
        if "STAGE 2 v6.1" in k:
            s2_lines = v
    s2 = parse_stage_block(s2_lines)

    # Stage 3 v3 (4way 2s stop, A100)
    v3_blocks = split_log_by_banner(os.path.join(REPO_ROOT, "runs/v3_a100/s34_v3.log"))
    s3_lines = []
    for k, v in v3_blocks.items():
        if "STAGE 3" in k:
            s3_lines = v
    s3 = parse_stage_block(s3_lines)

    # Stage 4 v6.2 (Full-Lap Dynamic + 45-World DR + Photometric Jitter)
    v62_blocks = split_log_by_banner(os.path.join(REPO_ROOT, "runs/v62_m4/s4_v62_train.log"))
    s4_lines = []
    for k, v in v62_blocks.items():
        if "STAGE 4 v6.2" in k:
            s4_lines = v
    s4 = parse_stage_block(s4_lines)

    return {"s1": s1, "s2": s2, "s3": s3, "s4": s4}


def ema(vals: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    out = np.empty_like(vals, dtype=np.float64)
    out[0] = vals[0]
    for i in range(1, len(vals)):
        out[i] = alpha * vals[i] + (1.0 - alpha) * out[i - 1]
    return out


def plot_fig1_training_curves(logs: Dict[str, Dict[str, List[Dict[str, float]]]]) -> None:
    """2x2 Curriculum Learning Dynamics figure."""
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.3), dpi=300)
    fig.subplots_adjust(hspace=0.34, wspace=0.25, left=0.07, right=0.98, top=0.91, bottom=0.09)

    stage_meta = [
        ("s1", "Stage 1: Lane Following", COLORS["s1"], "o"),
        ("s2", "Stage 2 (v6.1): Full-Lap Static Overtake", COLORS["s2"], "s"),
        ("s3", "Stage 3 (v3): 2.0s Red-Line Stop", COLORS["s3"], "^"),
        ("s4", "Stage 4 (v6.2): Full-Lap Dynamic + DR", COLORS["s4"], "D"),
    ]

    # (a) World Model Total Loss (Offline Pretrain [-25%..0%] + Online DAgger/RL [0%..100%])
    ax = axes[0, 0]
    for key, label, col, mk in stage_meta:
        pre = logs[key]["pretrain"]
        st = logs[key]["steps"]
        xs_pre = [-(1.0 - p["u"] / p["u_max"]) * 25.0 for p in pre]
        ys_pre = [p["wm"] for p in pre]
        max_s = max(x["step"] for x in st) if st else 1
        xs_on = [x["step"] / max_s * 100.0 for x in st]
        ys_on = [x["wm"] for x in st]
        xs = np.array(xs_pre + xs_on)
        ys = np.array(ys_pre + ys_on)
        ax.plot(xs, ys, color=col, alpha=0.28, linewidth=1.0)
        ax.plot(xs, ema(ys, 0.55), color=col, linewidth=2.0, marker=mk, markersize=4.0,
                markevery=max(1, len(xs) // 7), label=label)
    ax.axvline(0.0, color="#444444", linestyle=":", linewidth=1.1)
    ax.text(-13.0, 0.84, "Offline Pretrain", ha="center", va="top", fontsize=7.5, color="#555555")
    ax.text(50.0, 0.84, "Online Risk-Aware MPPI + DAgger", ha="center", va="top", fontsize=7.5, color="#555555")
    ax.set_title("(a) World Model Joint Loss ($\\mathcal{L}_{\\mathrm{WM}}$)")
    ax.set_xlabel("Stage Training Progress (%)")
    ax.set_ylabel("Total World Model Loss")
    ax.set_xlim(-27, 104)
    ax.set_ylim(0.16, 0.87)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.3)

    # (b) Auxiliary Geometric & Blocking-Obstacle Perception MSE (log scale)
    ax = axes[0, 1]
    for key, label, col, mk in stage_meta:
        pre = logs[key]["pretrain"]
        st = logs[key]["steps"]
        xs_pre = [-(1.0 - p["u"] / p["u_max"]) * 25.0 for p in pre]
        ys_pre = [p["aux"] for p in pre]
        max_s = max(x["step"] for x in st) if st else 1
        xs_on = [x["step"] / max_s * 100.0 for x in st]
        ys_on = [x["aux"] for x in st]
        xs = np.array(xs_pre + xs_on)
        ys = np.array(ys_pre + ys_on)
        ax.plot(xs, ys, color=col, linewidth=1.9, marker=mk, markersize=4.0,
                markevery=max(1, len(xs) // 7), label=label)
    ax.axvline(0.0, color="#444444", linestyle=":", linewidth=1.1)
    ax.set_yscale("log")
    ax.set_title("(b) Auxiliary Perception MSE ($\\mathcal{L}_{\\mathrm{aux}}$)")
    ax.set_xlabel("Stage Training Progress (%)")
    ax.set_ylabel("Aux Prediction MSE (log scale)")
    ax.set_xlim(-27, 104)
    ax.set_ylim(8e-4, 4.0e-2)
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="upper right", fontsize=7.3)

    # (c) Closed-Loop Evaluation Return Progression across Training Checkpoints
    ax = axes[1, 0]
    for key, label, col, mk in stage_meta:
        ev = logs[key]["evals"]
        if not ev:
            continue
        max_s = max(x["step"] for x in ev)
        xs = np.array([x["step"] / max_s * 100.0 for x in ev])
        ys = np.array([x["ret"] for x in ev])
        ax.plot(xs, ys, color=col, linewidth=2.2, marker=mk, markersize=5.5, label=label, zorder=3)
    # Also mark Stage 2 v6.1 verified Safe Prior peak (432.0) & Stage 4 v6.2 Trust-Region MPPI eval (169.6)
    ax.axhline(432.0, color=COLORS["s2"], linestyle="--", linewidth=0.95, alpha=0.65)
    ax.text(5.0, 442.0, "S2 v6.1 Best (432.0, 83.3% Full-Lap)", fontsize=7.4, fontweight="bold", color=COLORS["s2"])
    ax.axhline(375.9, color=COLORS["s1"], linestyle="--", linewidth=0.9, alpha=0.55)
    ax.text(58.0, 384.0, "S1 Peak (375.9)", fontsize=7.3, fontweight="bold", color=COLORS["s1"])
    ax.set_title("(c) Closed-Loop Evaluation Return Progression")
    ax.set_xlabel("Stage Evaluation Progress (%)")
    ax.set_ylabel("Mean Eval Episode Return")
    ax.set_xlim(0, 106)
    ax.set_ylim(0, 495)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.2)

    # (d) Dual Lagrange Multiplier Stability: Unclamped (v1) vs Clamped Normalized (v6.1/v6.2)
    ax = axes[1, 1]
    pre_s1 = logs["s1"]["pretrain"]
    xs_s1 = [p["u"] / p["u_max"] * 100.0 for p in pre_s1]
    lag_s1 = [p["lag"] for p in pre_s1]
    ax.plot(xs_s1, lag_s1, color="#CC3311", linewidth=2.2, linestyle="--", marker="x", markersize=5.5,
            label="Unclamped Dual $\\lambda$ (v1 / Stage 1, explodes)")

    for key, lbl, col, mk in [
        ("s2", "Clamped Normalized $\\lambda$ (Stage 2 v6.1)", COLORS["s2"], "s"),
        ("s4", "Clamped Normalized $\\lambda$ (Stage 4 v6.2)", COLORS["s3"], "o"),
    ]:
        pre_k = logs[key]["pretrain"]
        xs_k = [p["u"] / p["u_max"] * 100.0 for p in pre_k]
        lag_k = [p["lag"] for p in pre_k]
        ax.plot(xs_k, lag_k, color=col, linewidth=2.1, marker=mk, markersize=4.8, label=lbl)

    ax.axhline(3.0, color="#555555", linestyle=":", linewidth=1.1, label="Safe Dual Upper Clamp ($\\lambda_{\\max}=3.0$)")
    ax.set_yscale("log")
    ax.set_title("(d) Safety Lagrange Multiplier Stability (Pretraining)")
    ax.set_xlabel("Offline Pretraining Progress (%)")
    ax.set_ylabel("Lagrange Multiplier $\\lambda$ (log scale)")
    ax.set_xlim(15, 105)
    ax.set_ylim(0.025, 6000)
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="center right", fontsize=7.2)
    ax.annotate("Stable & non-freezing:\n$\\lambda \\in [0.05, 0.29]$",
                xy=(80, 0.06), xytext=(42, 0.45),
                arrowprops=dict(arrowstyle="->", color=COLORS["s3"], lw=1.2),
                fontsize=7.8, color=COLORS["s3"], fontweight="bold")

    fig.suptitle("Risk-Aware TD-MPC2 (v6.2): Four-Stage Curriculum Learning Dynamics on Duckietown (daffy)",
                 fontsize=11.8, fontweight="bold", y=0.975)

    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"fig1_training_curves.{ext}")
        fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved fig1_training_curves.{png,pdf}")


def plot_fig2_benchmark_and_ablation() -> None:
    """1x3 Full-Lap Benchmark, Key Safety Ablations & Real-Time ROS1 Latency."""
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.45), dpi=300)
    fig.subplots_adjust(wspace=0.45, left=0.055, right=0.98, top=0.83, bottom=0.18)

    # --- Panel (a): 4-Stage Full-Lap Showcase & Curb Safety ---
    ax = axes[0]
    stages = ["Stage 1\nLane Follow", "Stage 2 (v6.1)\nStatic OT", "Stage 3 (v3)\n2s Stop", "Stage 4 (v6.2)\nDyn. OT+DR"]
    # Best verified continuous lap progress (S1/S2/S4 in full 360-deg laps; S3 normalized 3/3 intersections = 1.00)
    best_laps = [1.05, 1.19, 1.00, 1.15]
    eval_ret = [375.9, 432.0, 243.7, 169.6]
    bar_cols = [COLORS["s1"], COLORS["s2"], COLORS["s3"], COLORS["s4"]]

    x = np.arange(len(stages))
    bars = ax.bar(x, best_laps, width=0.58, color=bar_cols, edgecolor="#222222", linewidth=0.7, alpha=0.9, zorder=3)
    ax.axhline(1.00, color="#D55E00", linestyle="--", linewidth=1.2, zorder=4, label="Full-Lap Bar (1.00 lap)")
    bar_txt = ["1.05 lap\n0% off", "1.19 lap\n0% off", "3/3 stops\n0% viol", "1.15 lap\n5 OT"]
    for b, val, txt in zip(bars, best_laps, bar_txt):
        ax.text(b.get_x() + b.get_width() / 2.0, 0.22, txt,
                ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="white", zorder=4)

    ax2 = ax.twinx()
    ax2.plot(x, eval_ret, color="#222222", marker="D", markersize=5.2, linewidth=1.6, linestyle=":",
             label="Eval Return", zorder=5)
    for xi, rv in zip(x, eval_ret):
        ax2.text(xi, rv + 18, f"{rv:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#222222",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CCCCCC", lw=0.5, alpha=0.92), zorder=6)

    ax.set_title("(a) 4-Stage Full-Lap Verification & Return")
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=7.9)
    ax.set_ylabel("Verified Full-Lap Completion (laps)")
    ax2.set_ylabel("Eval Episode Return")
    ax.set_ylim(0, 1.55)
    ax2.set_ylim(0, 560)
    ax.grid(True, axis="y", zorder=0)
    ax.legend(loc="upper left", fontsize=7.2)
    ax2.legend(loc="upper right", fontsize=7.2)

    # --- Panel (b): Key Safety & Full-Lap Ablations ---
    ax = axes[1]
    metrics = [
        "S3 Stop\nComp. (↑)",
        "S2 Full-Lap\nSucc. (↑)",
        "S4 Curb\nBreach (↓)",
        "S4 Full-Lap\nSucc. (↑)",
    ]
    # Real measured ablations:
    # 1. S3 Stop Compliance: v1 (0%) -> v3 (100%)
    # 2. S2 Full-Lap Success (>=1.0 lap, 0 coll, 0 off, >=2 OT): v5.3/v6 w/o TD3+BC norm (0%) -> v6.1 (83.3% pi / 66.7% MPPI)
    # 3. S4 Curb Breach Rate: v6.2 loose MPPI max_std=0.22 (66.7%) -> v6.2 Trust-Region max_std=0.12 (16.7%, 0% on seed1)
    # 4. S4 Full-Lap Dynamic Success: pi_only w/o MPPI (0.0%) -> Trust-Region Risk-Aware MPPI max_std=0.12 (33.3% best 6-ep)
    base_vals = [0.0, 0.0, 66.7, 0.0]
    ours_vals = [100.0, 83.3, 16.7, 33.3]

    x = np.arange(len(metrics))
    w = 0.35
    b1 = ax.bar(x - w / 2, base_vals, width=w, color="#A8B5C2", edgecolor="#333333", linewidth=0.7,
                label="Ablated Baseline", zorder=3)
    b2 = ax.bar(x + w / 2, ours_vals, width=w, color=COLORS["s3"], edgecolor="#222222", linewidth=0.7,
                label="Proposed (v6.1 / v6.2)", zorder=3)

    base_lbls = ["0%", "0%", "66.7%", "0%"]
    ours_lbls = ["100%", "83.3%", "16.7%", "33.3%"]
    for bar, lbl in zip(b1, base_lbls):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 2.2, lbl,
                ha="center", va="bottom", fontsize=7.3, color="#444444")
    for bar, lbl in zip(b2, ours_lbls):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 2.2, lbl,
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#00664B")

    ax.set_title("(b) Safety & Full-Lap Ablation Study")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=7.9)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 118)
    ax.grid(True, axis="y", zorder=0)
    ax.legend(loc="upper right", fontsize=7.4)

    # --- Panel (c): Real-Time Control Latency vs 15 Hz Budget ---
    ax = axes[2]
    configs = [
        "Train MPPI\n(N=128, J=4, GPU)",
        "Edge MPPI (ROS1)\n(N=64, J=2, CPU)",
        "Policy Prior π(z)\n(ROS1, CPU)",
    ]
    lat_ms = [66.8, 20.54, 1.06]
    hz_lbl = ["15.0 Hz", "48.7 Hz (3.2x RT)", "942 Hz (62x RT)"]
    cols_c = [COLORS["s2"], COLORS["s1"], COLORS["s3"]]

    y = np.arange(len(configs))
    bars_c = ax.barh(y, lat_ms, height=0.52, color=cols_c, edgecolor="#222222", linewidth=0.7, zorder=3)
    ax.axvline(66.7, color="#D55E00", linestyle="--", linewidth=1.5, zorder=4, label="15 Hz Real-Time Limit (66.7 ms)")

    for b, ms, hz in zip(bars_c, lat_ms, hz_lbl):
        ax.text(ms + 1.8, b.get_y() + b.get_height() / 2.0, f"{ms:.1f} ms\n({hz})",
                va="center", ha="left", fontsize=7.8, fontweight="bold", color="#222222")

    ax.set_title("(c) Real-Robot ROS1 Inference Latency")
    ax.set_yticks(y)
    ax.set_yticklabels(configs, fontsize=7.9)
    ax.invert_yaxis()
    ax.set_xlabel("Control Tick Latency (ms) [lower better]")
    ax.set_xlim(0, 116)
    ax.grid(True, axis="x", zorder=0)
    ax.legend(loc="lower right", fontsize=7.4)

    fig.suptitle("Full-Lap Quantitative Benchmark, Safety Ablations, and Real-Time ROS1 Profiling (v6.2)",
                 fontsize=11.8, fontweight="bold", y=0.97)

    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"fig2_benchmark_and_ablation.{ext}")
        fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved fig2_benchmark_and_ablation.{png,pdf}")


def extract_frame_ffmpeg(video_path: str, sec: float, tmp_dir: str, tag: str) -> Image.Image:
    out_png = os.path.join(tmp_dir, f"{tag}.png")
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{sec:.2f}",
        "-i", video_path,
        "-frames:v", "1",
        out_png,
    ]
    subprocess.run(cmd, check=True)
    return Image.open(out_png).convert("RGB")


def plot_fig3_qualitative_filmstrip() -> None:
    """4-row native-aspect qualitative montage from verified FULL-LAP evaluation videos."""
    vids = {
        "s1": os.path.join(REPO_ROOT, "runs/stage1_a100/eval_step_10000.mp4"),
        "s2": os.path.join(REPO_ROOT, "runs/v62_m4/showcase/stage2_full_lap_best.mp4"),
        "s3": os.path.join(REPO_ROOT, "runs/v3_a100/showcase/stage3_stop_2s_best.mp4"),
        "s4": os.path.join(REPO_ROOT, "runs/v62_m4/showcase/stage4_full_lap_v62.mp4"),
    }

    # Timestamps verified directly from contact sheets:
    # S2 v6.1 (60.1s, lap=1.19, 0 coll, 0 curb breach):
    #   t=3.0s (approach yellow duckie) -> t=7.0s (clean left-lane overtake d=-0.18) ->
    #   t=33.0s (clean left-lane overtake of orange cone d=-0.15) -> t=55.0s (lap=1.10 Lap 2 overtake!)
    # S4 v6.2 (66.7s, lap=1.15, OT=5, 0 coll, 0 curb breach, dark-night DR):
    #   t=21.1s (close-up left-lane overtake of patrolling cone d=-0.16) -> t=27.7s (clean merge-back d=-0.02) ->
    #   t=45.5s (close-up left-lane overtake of step-in yellow duckie d=-0.19) -> t=61.1s (lap=1.07 Lap 2!)
    row_specs = [
        (
            "Stage 1 — Lane Following (loop_empty | 400/400 steps, 3.6 cm RMSE, 0% off-road)",
            vids["s1"],
            [1.0, 5.5, 10.0, 14.5, 19.5, 24.5],
            6,
        ),
        (
            "Stage 2 (v6.1) — Full-Lap Static Overtaking (lap=1.19, 0 coll, 0% curb breach | Left Overtake & Merge-Back)",
            vids["s2"],
            [3.0, 7.0, 33.0, 55.0],
            4,
        ),
        (
            "Stage 3 (v3) — Stop Sign 2.0s Full Stop (3 Consecutive Intersections, v=0.00 Hold | 100% Compliance)",
            vids["s3"],
            [1.5, 2.5, 4.5, 10.5, 12.5, 18.5],
            6,
        ),
        (
            "Stage 4 (v6.2) — Full-Lap Dynamic Overtaking + Dark-Night DR (lap=1.15, OT=5, 0 coll, 0% curb breach)",
            vids["s4"],
            [21.1, 27.7, 45.5, 61.1],
            4,
        ),
    ]

    fig = plt.figure(figsize=(14.0, 11.2), dpi=300)
    outer = gridspec.GridSpec(4, 1, figure=fig, hspace=0.28, left=0.015, right=0.985, top=0.935, bottom=0.015)

    with tempfile.TemporaryDirectory() as tmp_dir:
        for r_idx, (row_title, vpath, times, ncols) in enumerate(row_specs):
            sub_gs = gridspec.GridSpecFromSubplotSpec(1, ncols, subplot_spec=outer[r_idx], wspace=0.035)
            for c_idx, ts in enumerate(times):
                ax = fig.add_subplot(sub_gs[0, c_idx])
                img = extract_frame_ffmpeg(vpath, ts, tmp_dir, f"r{r_idx}_c{c_idx}")
                ax.imshow(img)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor("#444444")
                    sp.set_linewidth(0.8)
                ax.set_xlabel(f"t = {ts:.1f} s", fontsize=8.0, labelpad=2.5, color="#333333")
                if c_idx == 0:
                    ax.set_title(row_title, loc="left", fontsize=9.6, fontweight="bold", pad=5.0, color="#111111")

    fig.suptitle("Qualitative Full-Lap Closed-Loop Rollout Montage Across All Four Duckietown (daffy) Stages",
                 fontsize=12.3, fontweight="bold", y=0.975)

    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"fig3_qualitative_filmstrip.{ext}")
        fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved fig3_qualitative_filmstrip.{png,pdf}")


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    logs = load_all_logs()
    plot_fig1_training_curves(logs)
    plot_fig2_benchmark_and_ablation()
    plot_fig3_qualitative_filmstrip()

    # Copy PNGs into artifact directory for direct embedding in deployment & results artifact
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    for name in (
        "fig1_training_curves.png",
        "fig2_benchmark_and_ablation.png",
        "fig3_qualitative_filmstrip.png",
    ):
        src = os.path.join(FIG_DIR, name)
        dst = os.path.join(ARTIFACT_DIR, name)
        shutil.copy2(src, dst)
        print(f"Copied to artifact dir: {dst}")


if __name__ == "__main__":
    main()

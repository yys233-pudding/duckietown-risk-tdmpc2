#!/usr/bin/env python3
"""Head-to-Head Generalization Suite: v6.3 (Single-Map) vs v7.0 (4-Map + Random Obstacles + Dynamics-Rand).

Evaluates across:
  1. Multi-Map Domain Coverage: ETHZ_loop, zigzag_dists, udem1_empty, loop_empty (Dynamic + DR)
  2. STRICTLY HELD-OUT UNSEEN MAPS (NEVER seen during v7.0 training!): small_loop, Montreal_loop, Caltech_loop01
  3. OOD Traffic & Sim-to-Real Perturbations: Shifted Layout, Dense-6 (+50%), 1.5x Fast Dynamic, Motor (+15% Gain / +0.08 Trim), Dark 0.68x + Noise sigma=10
Exports dual-view (Front + Top-Down) .mp4 videos for visual verification!
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

logging.disable(logging.WARNING)

from scripts.eval_generalization import run_benchmark_case


def main() -> None:
    out_dir = Path("/workspace/runs/v7_m4/generalization")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(open("/workspace/configs/default.yaml"))
    ckpt_v7 = "/workspace/runs/v7_m4/generalist/best.pt"
    if not Path(ckpt_v7).exists():
        ckpt_v7 = "/workspace/runs/v7_m4/generalist/latest.pt"

    shifted_layout = [
        ((4, 1), 0, "duckie"),
        ((6, 3), 1, "cone"),
        ((2, 5), 0, "duckiebot"),
        ((1, 2), 1, "duckie"),
    ]
    dense_6_layout = [
        ((2, 1), 0, "cone"),
        ((4, 1), 1, "duckie"),
        ((6, 2), 1, "duckiebot"),
        ((4, 5), 0, "duckie"),
        ((2, 5), 1, "cone"),
        ((1, 3), 0, "duckiebot"),
    ]

    def dark_noisy_cam(img_chw: np.ndarray) -> np.ndarray:
        arr = img_chw.astype(np.float32) * 0.68 + np.random.normal(0.0, 10.0, size=img_chw.shape).astype(np.float32)
        return np.clip(arr, 0, 255).astype(np.uint8)

    results: List[Dict[str, Any]] = []

    print("\n================ 1. MULTI-MAP COVERAGE (ETHZ_loop, zigzag_dists, udem1_empty, loop_empty) ================")
    for m_name, stg, dr in [
        ("ETHZ_loop", 1, False),
        ("zigzag_dists", 1, False),
        ("udem1_empty", 1, False),
        ("loop_empty", 4, True),
    ]:
        results.append(
            run_benchmark_case(
                f"v7_Map_{m_name}",
                cfg,
                ckpt_v7,
                stage=stg,
                map_name=m_name,
                num_episodes=4,
                mode="mppi",
                max_steps=800,
                domain_rand=dr,
                record_video_path=out_dir / f"v7_map_{m_name}.mp4",
                seed=200,
            )
        )

    print("\n================ 2. STRICTLY HELD-OUT UNSEEN MAPS (NEVER SEEN IN TRAINING!) ================")
    for m_name in ("small_loop", "Montreal_loop", "Caltech_loop01"):
        results.append(
            run_benchmark_case(
                f"v7_UNSEEN_{m_name}",
                cfg,
                ckpt_v7,
                stage=1,
                map_name=m_name,
                num_episodes=4,
                mode="mppi",
                max_steps=800,
                domain_rand=False,
                record_video_path=out_dir / f"v7_unseen_{m_name}.mp4",
                seed=200,
            )
        )

    print("\n================ 3. OOD OBSTACLE LAYOUTS + SIM-TO-REAL MOTOR & CAMERA PERTURBATIONS ================")
    results.append(
        run_benchmark_case(
            "v7_OOD_Shifted_Layout",
            cfg,
            ckpt_v7,
            stage=2,
            map_name="loop_empty",
            num_episodes=4,
            mode="mppi",
            max_steps=900,
            custom_layout=shifted_layout,
            record_video_path=out_dir / "v7_ood_shifted_layout.mp4",
            seed=200,
        )
    )
    results.append(
        run_benchmark_case(
            "v7_OOD_Dense6_Obstacles",
            cfg,
            ckpt_v7,
            stage=2,
            map_name="loop_empty",
            num_episodes=4,
            mode="mppi",
            max_steps=900,
            custom_layout=dense_6_layout,
            record_video_path=out_dir / "v7_ood_dense6.mp4",
            seed=200,
        )
    )
    results.append(
        run_benchmark_case(
            "v7_OOD_Fast1.5x_Dyn_DR",
            cfg,
            ckpt_v7,
            stage=4,
            map_name="loop_empty",
            num_episodes=4,
            mode="mppi",
            max_steps=900,
            domain_rand=True,
            custom_layout=shifted_layout,
            dynamic_speed=0.24,
            record_video_path=out_dir / "v7_ood_fast1.5x_dyn.mp4",
            seed=200,
        )
    )
    results.append(
        run_benchmark_case(
            "v7_OOD_Motor_Gain1.15_Trim0.08",
            cfg,
            ckpt_v7,
            stage=2,
            map_name="loop_empty",
            num_episodes=4,
            mode="mppi",
            max_steps=900,
            motor_perturb=(1.15, 0.08),
            record_video_path=out_dir / "v7_ood_motor_trim.mp4",
            seed=200,
        )
    )
    results.append(
        run_benchmark_case(
            "v7_OOD_Dark0.68x_Noise10",
            cfg,
            ckpt_v7,
            stage=2,
            map_name="loop_empty",
            num_episodes=4,
            mode="mppi",
            max_steps=900,
            img_perturb=dark_noisy_cam,
            record_video_path=out_dir / "v7_ood_dark_noise.mp4",
            seed=200,
        )
    )

    out_json = out_dir / "v7_generalization_report.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Saved v7.0 generalization report to {out_json}")


if __name__ == "__main__":
    main()

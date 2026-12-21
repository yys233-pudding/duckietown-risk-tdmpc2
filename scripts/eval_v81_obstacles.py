#!/usr/bin/env python3
"""Comprehensive Multi-Layout Static & Dynamic Obstacle Generalization Benchmark for v8.1 (128x128) Risk-Aware MPPI.

Evaluates a SINGLE 128x128 checkpoint across:
  - 4 Static Obstacle Layouts on loop_empty (S0 Standard, S1 Shifted-A, S2 Shifted-B Dual-Bot, S3 Dense-6)
  - 3 Dynamic Obstacle Layouts on loop_empty (D1 Standard 0.16 m/s, D2 Shifted Fast 0.24 m/s, D3 Dense-6 0.20 m/s)
  - 4 Multi-Map & Rule Zero-Regression Checks (udem1_empty 2.0s stop, unseen small_loop / Montreal_loop / Caltech_loop01)

Optimization: runs all N episodes without top-down rendering (deterministic per-episode seed),
then deterministically replays ONLY the best episode with dual-view top-down rendering -> 6x faster!
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

logging.disable(logging.WARNING)

from envs import make_duckietown_env
from models import RiskAwareTDMPC2Agent
from scripts.eval_generalization import _spawn_custom_layout
from train import _annotate_frame, save_eval_video, set_seed

# All coordinates verified to be valid `straight` tiles on loop_empty!
LAYOUT_S1_SHIFTED_A = [
    ((4, 1), 0, "duckie"),
    ((6, 3), 1, "cone"),
    ((2, 5), 0, "duckiebot"),
    ((1, 2), 1, "duckie"),
]

LAYOUT_S2_SHIFTED_B = [
    ((2, 1), 1, "duckiebot"),
    ((6, 2), 0, "cone"),
    ((3, 5), 1, "duckiebot"),
    ((1, 4), 0, "cone"),
]

LAYOUT_S3_DENSE_6 = [
    ((2, 1), 0, "duckie"),
    ((5, 1), 1, "cone"),
    ((6, 3), 0, "duckiebot"),
    ((3, 5), 0, "cone"),
    ((2, 5), 1, "duckie"),
    ((1, 3), 1, "duckiebot"),
]

LAYOUT_D3_DENSE_6_DYN = [
    ((2, 1), 0, "duckie"),
    ((5, 1), 1, "cone"),
    ((6, 3), 0, "duckiebot"),
    ((3, 5), 0, "duckie"),
    ((2, 5), 1, "cone"),
    ((1, 3), 1, "duckiebot"),
]


def _run_single_episode(
    env,
    agent: RiskAwareTDMPC2Agent,
    name: str,
    stage: int,
    mode: str,
    ep_seed: int,
    custom_layout: Optional[List[Tuple[Tuple[int, int], int, str]]],
    dynamic_speed: float,
    record_dual_view: bool,
) -> Tuple[Dict[str, Any], List[np.ndarray]]:
    set_seed(ep_seed)
    for _ in range(25):
        img, vec, info = env.reset()
        if custom_layout is None:
            break
        _spawn_custom_layout(env, custom_layout, dynamic_speed=dynamic_speed)
        rgb = env.base_env.render_obs()
        chw = env._frame_to_chw(rgb)
        env._frames.clear()
        for _k in range(env.frame_stack):
            env._frames.append(chw)
        img, vec = env._build_obs()
        info["gt"] = env._extract_gt_state(rgb, {})
        info["rgb"] = rgb
        if (
            info["gt"]["obs_dist"] > 0.72
            and (not info["gt"]["off_road"])
            and abs(info["gt"]["d"]) < 0.11
            and abs(info["gt"]["phi"]) < 0.32
        ):
            break

    agent.reset_planner()
    done = False
    steps = 0
    ot = 0
    was_blk = False
    coll = False
    off = False
    sv = False
    stops_done = 0
    prev_sd = False
    frames: List[np.ndarray] = []

    while not done:
        if mode == "mppi":
            act, pinfo = agent.act(img, vec, eval_mode=True)
            rsk = pinfo["min_pred_risk"]
        else:
            with torch.no_grad():
                o = torch.as_tensor(img, dtype=torch.float32).unsqueeze(0) / 255.0
                vt = torch.as_tensor(vec, dtype=torch.float32).unsqueeze(0)
                z = agent.model.encode(o, vt, augment=False)
                act = agent.model.pi(z, deterministic=True)[0].squeeze(0).numpy()
            rsk = 0.0

        img, vec, _, _, done, info = env.step(act)
        steps += 1
        is_blk = bool(info["gt"].get("has_blocking_obs", False))
        if was_blk and (not is_blk) and (not info["collision"]):
            ot += 1
        was_blk = is_blk
        sd = bool(info.get("stop_completed", False))
        if sd and not prev_sd:
            stops_done += 1
        prev_sd = sd
        coll = coll or info["collision"]
        off = off or info["off_road"]
        sv = sv or info["run_stop_line"]

        if record_dual_view and "rgb" in info:
            td = env.render_top_down()
            st_tag = f" STOP:{int(round(vec[2]*30))}/30" if vec[2] > 0.01 else ""
            blk_tag = " PASS" if is_blk else ""
            hud = (
                f"[{name}|{mode}] t={steps} lap={info['laps']:.2f} v={vec[0]:.2f} "
                f"d={info['gt']['d']:+.2f} OT={ot} S2={stops_done} rsk={rsk:.2f}{st_tag}{blk_tag}"
            )
            frames.append(_annotate_frame(info["rgb"], hud, top_down=td))

    laps = float(info["laps"])
    dist = float(info["dist_traveled"])
    if stage == 3:
        ep_ok = (not coll) and (not off) and (not sv) and (stops_done >= 1) and (dist >= 6.0)
    elif stage in (2, 4):
        ep_ok = (not coll) and (not off) and (laps >= 1.00) and (ot >= 2)
    else:
        ep_ok = (not coll) and (not off) and ((laps >= 1.00) or (dist >= 9.5))

    sc = (
        600 * int(ep_ok)
        + 150 * stops_done
        + 100 * laps
        + 10 * dist
        + 40 * ot
        - 250 * int(coll)
        - 250 * int(off)
        - 250 * int(sv)
    )
    return {
        "steps": steps,
        "laps": laps,
        "dist": dist,
        "ot": ot,
        "stops_done": stops_done,
        "coll": int(coll),
        "off": int(off),
        "sv": int(sv),
        "ok": int(ep_ok),
        "score": sc,
        "seed": ep_seed,
    }, frames


def eval_case(
    name: str,
    cfg_base: Dict[str, Any],
    ckpt_path: str,
    stage: int,
    map_name: str,
    mode: str = "mppi",
    n_eps: int = 4,
    max_steps: int = 900,
    custom_layout: Optional[List[Tuple[Tuple[int, int], int, str]]] = None,
    dynamic_speed: float = 0.0,
    vid_path: Optional[Path] = None,
    seed: int = 200,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    c = yaml.safe_load(yaml.safe_dump(cfg_base))
    c["env"]["stage"] = stage
    c["env"]["map_name"] = map_name
    c["env"]["max_episode_steps"] = max_steps
    c["env"]["domain_rand"] = False
    c["env"]["dynamics_rand"] = False
    c["env"]["randomize_obstacles"] = False
    if dynamic_speed > 0.0:
        c["env"]["dynamic_obs_speed"] = dynamic_speed

    env = make_duckietown_env(c, mock=False)
    agent = RiskAwareTDMPC2Agent(c, device=torch.device("cpu"))
    agent.load(ckpt_path)

    ep_rows = []
    best_row = None
    for ep in range(n_eps):
        ep_seed = seed + ep * 37
        row, _ = _run_single_episode(
            env, agent, name, stage, mode, ep_seed, custom_layout, dynamic_speed, record_dual_view=False
        )
        ep_rows.append(row)
        if best_row is None or row["score"] > best_row["score"]:
            best_row = row
        print(
            f"    [{name:24s}|{mode}] ep={ep}: steps={row['steps']:3d} laps={row['laps']:.2f} "
            f"dist={row['dist']:4.1f}m ot={row['ot']} S2={row['stops_done']} "
            f"coll={row['coll']} off={row['off']} sv={row['sv']} ok={row['ok']}",
            flush=True,
        )

    # Deterministically replay ONLY the single best episode to render crisp dual-view video
    if vid_path is not None and best_row is not None:
        _, best_frames = _run_single_episode(
            env, agent, name, stage, mode, best_row["seed"], custom_layout, dynamic_speed, record_dual_view=True
        )
        if best_frames:
            save_eval_video(best_frames, vid_path, fps=15)

    env.close()

    res = {
        "name": name,
        "mode": mode,
        "n_eps": n_eps,
        "succ_pct": round(100.0 * float(np.mean([r["ok"] for r in ep_rows])), 1),
        "mean_laps": round(float(np.mean([r["laps"] for r in ep_rows])), 2),
        "max_laps": round(float(np.max([r["laps"] for r in ep_rows])), 2),
        "mean_dist": round(float(np.mean([r["dist"] for r in ep_rows])), 2),
        "coll_pct": round(100.0 * float(np.mean([r["coll"] for r in ep_rows])), 1),
        "off_pct": round(100.0 * float(np.mean([r["off"] for r in ep_rows])), 1),
        "sv_pct": round(100.0 * float(np.mean([r["sv"] for r in ep_rows])), 1),
        "mean_stops2s": round(float(np.mean([r["stops_done"] for r in ep_rows])), 2),
        "mean_ot": round(float(np.mean([r["ot"] for r in ep_rows])), 2),
        "video": str(vid_path) if vid_path else None,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(
        f"=> SUMMARY [{name:24s}|{mode}] ({res['elapsed_s']:.0f}s): succ={res['succ_pct']:5.1f}% "
        f"laps={res['mean_laps']:.2f}(max {res['max_laps']:.2f}) dist={res['mean_dist']:4.1f}m "
        f"coll={res['coll_pct']:5.1f}% off={res['off_pct']:5.1f}% sv={res['sv_pct']:4.1f}% "
        f"S2={res['mean_stops2s']:.2f} ot={res['mean_ot']:.2f}",
        flush=True,
    )
    return res


def run_suite(args, mode: str, record_videos: bool) -> List[Dict[str, Any]]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(args.cfg, "r", encoding="utf-8"))

    cases = [
        ("S0_Std4_Static", 2, "loop_empty", args.n_eps, 900, None, 0.0, f"v81_{mode}_S0_std_static.mp4"),
        ("S1_ShiftedA_BlindConeBot", 2, "loop_empty", args.n_eps, 900, LAYOUT_S1_SHIFTED_A, 0.0, f"v81_{mode}_S1_shiftedA.mp4"),
        ("S2_ShiftedB_DualBotCone", 2, "loop_empty", args.n_eps, 900, LAYOUT_S2_SHIFTED_B, 0.0, f"v81_{mode}_S2_shiftedB.mp4"),
        ("S3_Dense6_Static", 2, "loop_empty", args.n_eps, 900, LAYOUT_S3_DENSE_6, 0.0, f"v81_{mode}_S3_dense6_static.mp4"),
        ("D1_Std4_Dynamic_016", 4, "loop_empty", args.n_eps, 900, None, 0.16, f"v81_{mode}_D1_std_dyn016.mp4"),
        ("D2_ShiftedA_FastDyn_024", 4, "loop_empty", args.n_eps, 900, LAYOUT_S1_SHIFTED_A, 0.24, f"v81_{mode}_D2_shiftedA_dyn024.mp4"),
        ("D3_Dense6_MixedDyn_020", 4, "loop_empty", args.n_eps, 900, LAYOUT_D3_DENSE_6_DYN, 0.20, f"v81_{mode}_D3_dense6_dyn020.mp4"),
        ("R1_udem1_Stop2s", 3, "udem1_empty", 4, 700, None, 0.0, f"v81_{mode}_R1_udem1_stop2s.mp4"),
        ("R2_UNSEEN_small_loop", 1, "small_loop", 3, 700, None, 0.0, None),
        ("R3_UNSEEN_Montreal", 1, "Montreal_loop", 3, 700, None, 0.0, None),
        ("R4_UNSEEN_Caltech", 1, "Caltech_loop01", 3, 700, None, 0.0, None),
    ]

    results = []
    for name, stage, mp, ne, ms, lay, dspd, vname in cases:
        vpath = (out_dir / vname) if (record_videos and vname) else None
        results.append(
            eval_case(
                name=name,
                cfg_base=cfg,
                ckpt_path=args.ckpt,
                stage=stage,
                map_name=mp,
                mode=mode,
                n_eps=ne,
                max_steps=ms,
                custom_layout=lay,
                dynamic_speed=dspd,
                vid_path=vpath,
                seed=200,
            )
        )

    rep_path = out_dir / f"v81_{mode}_obstacle_generalization.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved {mode} benchmark report to {rep_path}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="/workspace/runs/v81_m4/hires_mppi/best.pt")
    parser.add_argument("--cfg", type=str, default="/workspace/runs/v81_m4/hires_mppi/config_v81.yaml")
    parser.add_argument("--out_dir", type=str, default="/workspace/runs/v81_m4/eval")
    parser.add_argument("--n_eps", type=int, default=4)
    parser.add_argument("--mode", type=str, default="both", choices=["mppi", "policy", "both"])
    args = parser.parse_args()

    if args.mode in ("policy", "both"):
        print("\n================ RUNNING v8.1 (128x128) POLICY PRIOR SUITE ================", flush=True)
        run_suite(args, mode="policy", record_videos=(args.mode == "policy"))
    if args.mode in ("mppi", "both"):
        print("\n================ RUNNING v8.1 (128x128) RISK-AWARE MPPI SUITE ================", flush=True)
        run_suite(args, mode="mppi", record_videos=True)


if __name__ == "__main__":
    main()

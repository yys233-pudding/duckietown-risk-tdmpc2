#!/usr/bin/env python3
"""ObsTag v2. Require one winding, one geometric pass, a tag hold,
a red hold in towns, no collision, off-road, red violation or unfinished hold.
A completed hold is measured in command frames, not physical wheel velocity.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
from scripts.benchmark_metrics import passes, PassCounter
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

logging.disable(logging.WARNING)

from envs import make_duckietown_env
from models import RiskAwareTDMPC2Agent
from perception.apriltag_signs import (
    AprilTagSignDetector,
    SignBehaviorArbiter,
    draw_apriltag_overlay,
)
from scripts.demo_apriltag_closedloop import spawn_roadside_apriltag_signs
from scripts.eval_generalization import _spawn_custom_layout
from train import _annotate_frame, save_eval_video, set_seed


def _pair_both_lanes(specs: List[Tuple[Tuple[int, int], int, str]]) -> List[Tuple[Tuple[int, int], int, int, str]]:
    """Place each 3D AprilTag sign beside BOTH lane 0 (outer) and lane 1 (inner) so any spawn direction sees all signs."""
    out = []
    for coords, tid, stype in specs:
        out.append((coords, 0, tid, stype))
        out.append((coords, 1, tid, stype))
    return out


# Verified straight-tile obstacle + 3D AprilTag layouts for all 6 maps
MAP_BENCHMARKS = [
    {
        "name": "UNSEEN_Montreal_ObsTag",
        "map_name": "Montreal_loop",
        "unseen": True,
        "stage": 2,
        "max_steps": 1100,
        "obstacles": [
            ((0, 2), 0, "duckie"),
            ((4, 2), 1, "cone"),
            ((3, 5), 0, "cone"),
            ((2, 0), 1, "duckie"),
        ],
        "signs": _pair_both_lanes([
            ((3, 0), 1, "stop"),
            ((0, 3), 95, "duck-crossing"),
            ((4, 3), 8, "4-way-intersect"),
            ((2, 5), 6, "oneway-right"),
        ]),
    },
    {
        "name": "UNSEEN_ETH_Large_ObsTag",
        "map_name": "ETH_large_loop",
        "unseen": True,
        "stage": 2,
        "max_steps": 1000,
        "obstacles": [
            ((3, 2), 0, "duckie"),
            ((2, 4), 1, "cone"),
        ],
        "signs": _pair_both_lanes([
            ((0, 2), 1, "stop"),
            ((3, 1), 95, "duck-crossing"),
            ((2, 0), 8, "4-way-intersect"),
        ]),
    },
    {
        "name": "UNSEEN_small_loop_ObsTag",
        "map_name": "small_loop",
        "unseen": True,
        "stage": 2,
        "max_steps": 800,
        "obstacles": [
            ((0, 1), 0, "duckie"),
            ((2, 1), 1, "cone"),
        ],
        "signs": _pair_both_lanes([
            ((1, 0), 1, "stop"),
            ((1, 2), 95, "duck-crossing"),
        ]),
    },
    {
        "name": "UNSEEN_Caltech_ObsTag",
        "map_name": "Caltech_loop01",
        "unseen": True,
        "stage": 2,
        "max_steps": 800,
        "obstacles": [
            ((1, 2), 0, "cone"),
            ((3, 2), 1, "duckie"),
        ],
        "signs": _pair_both_lanes([
            ((2, 1), 1, "stop"),
            ((2, 3), 8, "4-way-intersect"),
        ]),
    },
    {
        "name": "TOWN_udem1_RedLine_ObsTag",
        "map_name": "udem1_empty",
        "unseen": False,
        "stage": 3,   # BOTH Red Stop-Line 2.0s enforcement AND obstacle overtaking active!
        "max_steps": 1000,
        "obstacles": [
            ((6, 2), 0, "duckie"),
            ((5, 1), 1, "cone"),
            ((1, 4), 0, "cone"),
        ],
        "signs": _pair_both_lanes([
            ((4, 1), 1, "stop"),
            ((4, 5), 95, "duck-crossing"),
            ((6, 3), 8, "4-way-intersect"),
        ]),
    },
    {
        "name": "TOWN_4way_RedLine_ObsTag",
        "map_name": "4way",
        "unseen": False,
        "stage": 3,
        "max_steps": 1000,
        "obstacles": [
            ((0, 1), 0, "duckie"),
            ((4, 3), 1, "cone"),
        ],
        "signs": _pair_both_lanes([
            ((1, 0), 1, "stop"),
            ((3, 4), 8, "4-way-intersect"),
            ((0, 3), 95, "duck-crossing"),
        ]),
    },
]


def run_map_benchmark(
    spec: Dict[str, Any],
    cfg_model: Dict[str, Any],
    ckpt_path: str,
    device: torch.device,
    mode: str,
    n_eps: int,
    out_dir: Path,
    seed: int = 300,
    video: bool = False,
    preview: Optional[str] = None,
    turn_brake: bool = False,
    shared_red: bool = False,
    actor_only: bool = False,
    sign_trial=None,
    joint=None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    name = spec["name"]
    map_name = spec["map_name"]
    stage = int(spec["stage"])
    max_steps = int(spec["max_steps"])

    cfg_env = yaml.safe_load(yaml.safe_dump(cfg_model))
    cfg_env["env"]["stage"] = stage
    cfg_env["env"]["map_name"] = map_name
    cfg_env["env"]["train_maps"] = [map_name]
    cfg_env["env"]["obstacles_on_stop_maps"] = False
    cfg_env["env"]["max_episode_steps"] = max_steps
    cfg_env["env"]["domain_rand"] = False
    cfg_env["env"]["dynamics_rand"] = False
    cfg_env["env"]["randomize_obstacles"] = False
    # For single wide-frame trials, keep the same 480-square driving and scoring crop.
    cfg_env["env"]["camera_width"] = getattr(sign_trial, "camera_width", 480)
    cfg_env["env"]["camera_height"] = 480

    env = make_duckietown_env(cfg_env, mock=False)
    env.driving_view = getattr(sign_trial, "driving_view", None)
    env.W = int(cfg_model["env"]["camera_width"])
    env.H = int(cfg_model["env"]["camera_height"])

    set_seed(seed)
    agent = None
    if joint is not None:
        if preview or actor_only or not shared_red or mode != joint.mode:
            raise ValueError("Incompatible joint controller configuration")
        agent = joint.agent
    elif mode == "pursuit":
        if not preview or ckpt_path:
            raise ValueError("Pursuit requires only --preview")
    else:
        agent = RiskAwareTDMPC2Agent(cfg_model, device=device)
        if actor_only:
            if mode != "policy":
                raise ValueError("Actor checkpoint cannot plan")
            state = torch.load(ckpt_path, map_location=device, weights_only=True)
            agent.model.encoder.load_state_dict(state["encoder"])
            agent.model.policy.load_state_dict(state["policy"])
        else:
            agent.load(ckpt_path)
        agent.model.eval()
    recovery = joint.recovery if joint is not None else None
    if preview:
        from models.lane_recovery import LaneRecovery
        recovery = LaneRecovery(preview)

    detector = AprilTagSignDetector(
        db_path=str(Path(__file__).resolve().parent.parent / "configs" / "apriltagsDB.yaml"),
        tag_size_m=0.065,
        camera_intrinsics=(375.0, 375.0, 240.0, 240.0),
        min_area_px=100.0,
        max_dist_m=2.6,
    )
    if joint is not None:
        from perception.sim_stop import calibrated
        detector = calibrated(75)
    arbiter = SignBehaviorArbiter(
        control_hz=15.0,
        stop_hold_sec=2.0,
        stop_trigger_dist_m=0.95,
        caution_trigger_dist_m=1.55,
        turn_trigger_dist_m=1.15,
        stop_cooldown_sec=7.0,
    )

    if sign_trial is not None:
        detector = sign_trial.configure(detector)

    ep_rows: List[Dict[str, Any]] = []
    best_score = -1e9
    best_frames: List[np.ndarray] = []

    for ep in range(n_eps):
        set_seed(seed + ep * 41)
        env.base_env.seed(seed + ep * 41)
        for _ in range(30):
            img, vec, info = env.reset()
            _spawn_custom_layout(env, spec["obstacles"], dynamic_speed=0.0)
            spawn_roadside_apriltag_signs(env, spec["signs"])
            rgb = env.base_env.render_obs()
            if env.driving_view is not None:
                rgb = env.driving_view(rgb)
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
                and abs(info["gt"]["d"]) < 0.10
                and abs(info["gt"]["phi"]) < 0.30
            ):
                break

        else:
            raise RuntimeError(f"No valid spawn on {map_name} for episode {ep}")
        start_pose = [*map(float, env.base_env.cur_pos), float(env.base_env.cur_angle)]
        counter = PassCounter(env.base_env.objects)
        if len(counter.objects) != len(spec["obstacles"]) or len(env.base_env.objects) != len(counter.objects) + len(spec["signs"]):
            raise ValueError(f"Incomplete layout on {map_name}")
        if agent:
            agent.reset_planner()
        if shared_red and not recovery:
            from models.lane_recovery import RedBrake
            red_brake = RedBrake()
        arbiter.reset()
        if sign_trial is not None:
            sign_trial.reset(seed + ep * 41)
        if recovery:
            recovery.reset()
        done = False
        steps = 0
        ot = 0
        violation_steps = []
        trace = deque(maxlen=16)
        coll = False
        off = False
        sv = False
        red_stops = 0
        prev_sd = False
        seen_ids: Dict[int, str] = {}
        frames: List[np.ndarray] = []
        at_times: List[float] = []
        inference_ms = []
        min_obstacle = 5.0
        steering_change = 0.
        stop_visible_frames = 0
        raw_change = 0.

        while not done:
            rgb_full = info["rgb"]
            t_at = time.perf_counter()
            dets = detector.detect(rgb_full)
            if sign_trial is not None:
                dets = sign_trial.sense(env.base_env, rgb_full, dets, steps)
            at_times.append((time.perf_counter() - t_at) * 1000.0)
            for d in dets:
                seen_ids[d.tag_id] = d.label

            stop_visible_frames += int(any(d.label == "stop" for d in dets))
            plan = {}
            if joint is not None:
                act_raw, plan, pred = joint.infer(img, vec)
            elif mode == "pursuit":
                act_raw = None
            elif mode == "mppi":
                act_raw, plan = agent.act(img, vec, eval_mode=True)
            else:
                with torch.no_grad():
                    o = torch.as_tensor(img, dtype=torch.float32, device=device).unsqueeze(0) / 255.0
                    vt = torch.as_tensor(vec, dtype=torch.float32, device=device).unsqueeze(0)
                    z = agent.model.encode(o, vt, augment=False)
                    act_raw = agent.model.pi(z, deterministic=True)[0].squeeze(0).cpu().numpy()

            route = getattr(sign_trial, "control", None)
            if route is not None:
                dec = route.update(arbiter, dets, pred, vec, rgb_full)
            else:
                dec = arbiter.update(dets, red_line_visible=False)
            if recovery and joint is not None:
                v_cmd, w_cmd = recovery.follow(pred, rgb_full, vec, act_raw, dec.speed_cap, plan.get("failsafe"))
            elif recovery:
                v_cmd, w_cmd = recovery.correct(rgb_full, vec, act_raw, dec.speed_cap, plan.get("failsafe"))
            else:
                v_cmd, w_cmd = map(float, act_raw)
                if shared_red and red_brake.stop(rgb_full, vec):
                    v_cmd, w_cmd = 0., 0.
            if act_raw is not None:
                raw_change += abs(w_cmd - float(act_raw[1]))
            if route is not None:
                v_cmd, w_cmd = route.speed(v_cmd, w_cmd)
            requested_w = w_cmd
            v_cmd, w_cmd = arbiter.apply_to_action(v_cmd, w_cmd, dec)
            if turn_brake and (dec.forbid_left or dec.forbid_right):
                from models.lane_recovery import turn_speed
                v_cmd = turn_speed(v_cmd, requested_w, w_cmd)
            if dec.force_stop:
                env.prev_action[:] = 0.0
            act = np.array([v_cmd, w_cmd], dtype=np.float32)
            inference_ms.append(1000 * (time.perf_counter() - t_at))

            if sign_trial is not None:
                sign_trial.log(env.base_env, rgb_full, dets, dec, arbiter, act, steps)

            if video:
                # Record full annotated dual-view frame directly during rollout (100% authentic, zero replay mismatch!)
                rgb_ov = draw_apriltag_overlay(rgb_full, dets, dec)
                td = env.render_top_down()
                st_txt = ""
                if dec.action_mode == "STOP_2S":
                    st_txt = f" TAG_STOP:{int(round(dec.stop_progress*30))}/30"
                elif vec[2] > 0.01:
                    st_txt = f" RED_STOP:{int(round(vec[2]*30))}/30"
                hud = (
                    f"[{name}|{mode}] t={steps:4d} lap={info['laps']:.2f} v={v_cmd:.2f} "
                    f"d={info['gt']['d']:+.2f} OT={ot} S_red={red_stops} S_tag={arbiter.stop_completed_count} "
                    f"LED={dec.led_name}{st_txt}"
                )
                frames.append(_annotate_frame(rgb_ov, hud, top_down=td))
            gt = info["gt"]
            sim = env.base_env
            i, j = sim.get_grid_coords(sim.cur_pos)
            tile = sim._get_tile(i, j)
            trace.append(dict(step=steps, tile=tile["kind"] if tile else "none",
                              d=round(float(gt["d"]), 4), phi=round(float(gt["phi"]), 4),
                              obs=round(float(gt["obs_dist"]), 3), block=bool(gt["has_blocking_obs"]),
                              v=round(float(act[0]), 3), w=round(float(act[1]), 3),
                              raw_w=round(float(act_raw[1]), 3) if act_raw is not None else None, sign=dec.action_mode))
            if recovery:
                trace[-1].update(recovery.trace)
            prev_w = float(vec[1])
            img, vec, _, _, done, info = env.step(act)
            min_obstacle = min(min_obstacle, float(info["gt"]["obs_dist"]))
            steering_change += abs(float(vec[1]) - prev_w)
            trace[-1].update(v_exec=round(float(vec[0]), 3), w_exec=round(float(vec[1]), 3))
            steps += 1
            ot = counter.update(env.base_env.cur_pos, env.base_env.cur_angle, info["collision"])
            if hasattr(sign_trial, "after_step"):
                sign_trial.after_step(vec, info)
            if info["run_stop_line"]:
                violation_steps.append(steps)
            sd = bool(info.get("stop_completed", False))
            if sd and not prev_sd:
                red_stops += 1
            prev_sd = sd
            coll = coll or info["collision"]
            off = off or info["off_road"]
            sv = sv or info["run_stop_line"]

        laps = float(info["laps"])
        dist = float(info["dist_traveled"])
        tag_stops = int(arbiter.stop_completed_count)
        pending = bool(arbiter.stop_hold_counter or
                       (info["gt"]["in_stop_zone"] and not env.stop_cooldown))
        ep_ok = passes(stage, laps, coll, off, sv, red_stops, tag_stops, ot, pending)
        sc = (
            1000 * int(ep_ok)
            + 200 * tag_stops
            + 200 * red_stops
            + 120 * laps
            + 60 * ot
            + 50 * len(seen_ids)
            - 350 * (int(coll) + int(off) + int(sv))
        )
        row = {
            "ep": ep,
            "control_ms_median": round(float(np.median(inference_ms)), 4),
            "control_ms_p95": round(float(np.percentile(inference_ms,95)), 4),
            "min_obs_m": min_obstacle,
            "mean_abs_delta_w": steering_change / steps,
            "mean_abs_correction_w": raw_change / steps if agent else None,
            "stop_seen_frames": stop_visible_frames,
            "wrong_way": bool(info["wrong_way"]),
            "invalid_pose": bool(info["invalid_pose"]),
            "boundary": bool(info["gt"]["off_road"]),
            "end_d": float(info["gt"]["d"]),
            "end_phi": float(info["gt"]["phi"]),
            "tail": list(trace),
            "seed": seed + ep * 41,
            "start_pose": start_pose,
            "violation_steps": violation_steps,
            "pending": pending,
            "laps_raw": laps,
            "steps": steps,
            "laps": round(laps, 2),
            "dist_m": round(dist, 2),
            "ot": ot,
            "red_stops2s": red_stops,
            "tag_stops2s": tag_stops,
            "signs_seen": sorted(seen_ids.keys()),
            "coll": int(coll),
            "off": int(off),
            "sv": int(sv),
            "ok": int(ep_ok),
            "avg_at_ms": round(float(np.mean(at_times)), 2) if at_times else 0.0,
        }
        if sign_trial is not None:
            row["sign_audit"] = sign_trial.finish()
            row["guard_count"] = getattr(recovery, "events", 0)
        ep_rows.append(row)
        if sc > best_score:
            best_score = sc
            best_frames = frames
        print(
            f"    [{name:25s}|{mode}] ep={ep}: laps={laps:.2f} dist={dist:4.1f}m ot={ot} "
            f"S_red={red_stops} S_tag={tag_stops} tags={sorted(seen_ids.keys())} "
            f"coll={int(coll)} off={int(off)} sv={int(sv)} ok={int(ep_ok)}",
            flush=True,
        )

    vid_path = out_dir / f"{(Path(ckpt_path).stem if ckpt_path else mode)}_{mode}_{name}.mp4"
    if best_frames:
        save_eval_video(best_frames, vid_path, fps=15)
    env.close()

    summary = {
        "name": name,
        "map_name": map_name,
        "unseen": bool(spec["unseen"]),
        "mode": mode,
        "n_eps": n_eps,
        "succ_pct": round(100.0 * float(np.mean([r["ok"] for r in ep_rows])), 1),
        "mean_laps": round(float(np.mean([r["laps"] for r in ep_rows])), 2),
        "max_laps": round(float(np.max([r["laps"] for r in ep_rows])), 2),
        "mean_dist": round(float(np.mean([r["dist_m"] for r in ep_rows])), 2),
        "coll_pct": round(100.0 * float(np.mean([r["coll"] for r in ep_rows])), 1),
        "off_pct": round(100.0 * float(np.mean([r["off"] for r in ep_rows])), 1),
        "sv_pct": round(100.0 * float(np.mean([r["sv"] for r in ep_rows])), 1),
        "mean_ot": round(float(np.mean([r["ot"] for r in ep_rows])), 2),
        "mean_red_stops2s": round(float(np.mean([r["red_stops2s"] for r in ep_rows])), 2),
        "mean_tag_stops2s": round(float(np.mean([r["tag_stops2s"] for r in ep_rows])), 2),
        "all_tags_seen": sorted(list({tid for r in ep_rows for tid in r["signs_seen"]})),
        "avg_at_ms": round(float(np.mean([r["avg_at_ms"] for r in ep_rows])), 2),
        "video": str(vid_path) if video else None,
        "protocol": "ObsTag-v2",
        "config": cfg_model,
        "turn_brake": turn_brake,
        "preview_sha256": hashlib.sha256(Path(preview).read_bytes()).hexdigest() if preview else None,
        "checkpoint_sha256": hashlib.sha256(Path(ckpt_path).read_bytes()).hexdigest() if ckpt_path else None,
        "shared_red": bool(preview or shared_red),
        "actor_only": actor_only,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "episodes": ep_rows,
    }
    print(
        f"=> SUMMARY [{name:25s}|{mode}] ({summary['elapsed_s']:.0f}s): succ={summary['succ_pct']:5.1f}% "
        f"laps={summary['mean_laps']:.2f}(max {summary['max_laps']:.2f}) dist={summary['mean_dist']:4.1f}m "
        f"coll={summary['coll_pct']:4.1f}% off={summary['off_pct']:4.1f}% sv={summary['sv_pct']:4.1f}% "
        f"ot={summary['mean_ot']:.2f} S_red={summary['mean_red_stops2s']:.2f} S_tag={summary['mean_tag_stops2s']:.2f} "
        f"tags={summary['all_tags_seen']}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="weights/v82_hires_overlay_128.pt")
    parser.add_argument("--preview", help="Enable hybrid control with this LanePreview checkpoint")
    parser.add_argument("--turn-brake", action="store_true", help="Slow down when sign arbitration limits steering")
    parser.add_argument("--cfg", type=str, default="configs/v82_overlay.yaml")
    parser.add_argument("--out_dir", type=str, default="runs/repaired/eval")
    parser.add_argument("--n_eps", type=int, default=3)
    parser.add_argument("--mode", type=str, default="mppi", choices=["mppi", "policy", "both"])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--maps", type=str, default="", help="Optional comma-separated map_name filter")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--seed", type=int, default=300)
    args = parser.parse_args()
    if args.n_eps < 1:
        parser.error("n_eps must be positive")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(args.cfg, "r", encoding="utf-8"))

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    print(f"[INFO] Running Unseen-Map + Obstacles + 3D AprilTag Benchmark on device={device} (mode={args.mode})", flush=True)

    filter_set = {m.strip() for m in args.maps.split(",") if m.strip()}
    selected = [s for s in MAP_BENCHMARKS if (not filter_set or s["map_name"] in filter_set)]

    if len(selected) != (len(filter_set) or len(MAP_BENCHMARKS)):
        parser.error("Unknown map")
    modes = ["mppi", "policy"] if args.mode == "both" else [args.mode]
    for m in modes:
        print(f"\n================ MODE: {m.upper()} ================", flush=True)
        res = []
        suffix = "_" + "_".join(sorted(filter_set)) if filter_set else ""
        rep_path = out_dir / f"{Path(args.ckpt).stem}_{m}_{args.seed}_{args.n_eps}{suffix}_report.json"
        if rep_path.exists():
            parser.error(f"Report exists, select a new --out_dir: {rep_path}")
        for spec in selected:
            res.append(run_map_benchmark(spec, cfg, args.ckpt, device, m, args.n_eps, out_dir, args.seed, args.video, args.preview, args.turn_brake))
            partial = rep_path.with_suffix(".partial")
            partial.write_text(json.dumps(res, indent=2) + "\n")
        partial.replace(rep_path)
        print(f"[DONE] Saved report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()

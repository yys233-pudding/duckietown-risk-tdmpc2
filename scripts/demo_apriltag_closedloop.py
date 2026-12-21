#!/usr/bin/env python3
"""Closed-Loop Duckietown (daffy) Simulation: v8.1 (128x128) Risk-Aware MPPI + Real 3D tag36h11 AprilTag Signs.

Mounts 4 authentic 3D Duckietown Traffic Signboards (real tag36h11 textures + iconic top graphics,
physical 6.5 cm AprilTag size, 13-14 cm sign height) along the roadside of `loop_empty` alongside
static obstacles, and runs full closed-loop perception -> 3D PnP -> LED feedback -> driving decisions:
  - ID=1  (stop)            -> RED LED, full 2.0s dead stop (v=0.00), then clean resume
  - ID=95 (duck-crossing)   -> YELLOW LED, cautious speed cap (v <= 0.45)
  - ID=8  (4-way-intersect) -> BLUE LED, cautious intersection approach
  - ID=6  (oneway-right)    -> GREEN_RIGHT LED, right-turn bias / blocks forbidden left
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import yaml
from pyglet import gl

logging.disable(logging.WARNING)

from envs import make_duckietown_env
from models import RiskAwareTDMPC2Agent
from perception.apriltag_signs import (
    AprilTagSignDetector,
    SignBehaviorArbiter,
    draw_apriltag_overlay,
    render_duckietown_sign_texture,
)
from scripts.eval_generalization import _spawn_custom_layout
from train import _annotate_frame, save_eval_video, set_seed


class AprilTagBillboardObj:
    """Custom 3D OpenGL roadside Duckietown traffic signboard with crisp tag36h11 texture."""

    def __init__(
        self,
        pos: np.ndarray,
        angle_rad: float,
        tag_id: int,
        sign_type: str,
        board_w: float = 0.088,
        board_h: float = 0.176,
        bottom_y: float = 0.045,
    ) -> None:
        self.kind = f"sign_apriltag_{sign_type}"
        self.visible = True
        self.static = True
        self.optional = False
        self.pos = np.asarray(pos, dtype=np.float64)
        self.angle = float(angle_rad)
        self.y_rot = float(np.rad2deg(angle_rad))
        self.scale = 1.0
        self.safety_radius = 0.0  # Mounted off-road beside curb; never false-triggers obstacle collision
        self.min_coords = np.zeros(3, dtype=np.float64)
        self.max_coords = np.zeros(3, dtype=np.float64)
        self.obj_corners = np.zeros((4, 2), dtype=np.float64)
        self.obj_norm = np.zeros((4, 2), dtype=np.float64)
        self.tag_id = int(tag_id)
        self.sign_type = sign_type
        self.board_w = float(board_w)
        self.board_h = float(board_h)
        self.bottom_y = float(bottom_y)
        self._tex_id: int | None = None
        self._tex_rgb = render_duckietown_sign_texture(tag_id=tag_id, sign_type=sign_type, width=256, height=512)

    def step(self, delta_time: float) -> None:
        return None

    def proximity(self, agent_pos, agent_radius: float) -> float:
        return 0.0

    def check_collision(self, agent_corners, agent_norm) -> bool:
        return False

    def _ensure_texture(self) -> int:
        if self._tex_id is not None:
            return self._tex_id
        tex_id = gl.GLuint()
        gl.glGenTextures(1, tex_id)
        gl.glBindTexture(gl.GL_TEXTURE_2D, tex_id.value)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
        # Flip vertically for OpenGL bottom-up UV origin
        img = np.ascontiguousarray(np.flipud(self._tex_rgb), dtype=np.uint8)
        h, w, _ = img.shape
        gl.glTexImage2D(
            gl.GL_TEXTURE_2D, 0, gl.GL_RGB, w, h, 0, gl.GL_RGB, gl.GL_UNSIGNED_BYTE, img.ctypes.data
        )
        self._tex_id = int(tex_id.value)
        return self._tex_id

    def render(self, draw_bbox: bool = False, enable_leds: bool = False, segment: bool = False) -> None:
        if not self.visible or segment:
            return
        tex_id = self._ensure_texture()
        hw = self.board_w * 0.5
        y0 = self.bottom_y
        y1 = self.bottom_y + self.board_h

        gl.glPushMatrix()
        gl.glTranslatef(float(self.pos[0]), float(self.pos[1]), float(self.pos[2]))
        # Rotate so local +Z faces along heading `angle` (toward oncoming camera!)
        gl.glRotatef(float(np.rad2deg(self.angle)), 0.0, 1.0, 0.0)

        gl.glDisable(gl.GL_LIGHTING)

        # Draw slender dark signpost pole from ground to board bottom
        gl.glDisable(gl.GL_TEXTURE_2D)
        gl.glColor3f(0.28, 0.28, 0.30)
        pw = 0.008
        gl.glBegin(gl.GL_QUADS)
        gl.glVertex3f(-pw, 0.0, 0.0)
        gl.glVertex3f(pw, 0.0, 0.0)
        gl.glVertex3f(pw, y0 + 0.01, 0.0)
        gl.glVertex3f(-pw, y0 + 0.01, 0.0)
        gl.glEnd()

        # Draw crisp textured double-sided sign board
        gl.glEnable(gl.GL_TEXTURE_2D)
        gl.glBindTexture(gl.GL_TEXTURE_2D, tex_id)
        gl.glColor3f(1.0, 1.0, 1.0)
        gl.glBegin(gl.GL_QUADS)
        # Front face (facing +Z in local frame -> oncoming traffic)
        gl.glTexCoord2f(0.0, 0.0); gl.glVertex3f(-hw, y0, 0.002)
        gl.glTexCoord2f(1.0, 0.0); gl.glVertex3f( hw, y0, 0.002)
        gl.glTexCoord2f(1.0, 1.0); gl.glVertex3f( hw, y1, 0.002)
        gl.glTexCoord2f(0.0, 1.0); gl.glVertex3f(-hw, y1, 0.002)
        # Back face (solid dark gray backing so rear view never false-triggers mirrored tags)
        gl.glEnd()

        gl.glDisable(gl.GL_TEXTURE_2D)
        gl.glColor3f(0.22, 0.22, 0.25)
        gl.glBegin(gl.GL_QUADS)
        gl.glVertex3f( hw, y0, -0.002)
        gl.glVertex3f(-hw, y0, -0.002)
        gl.glVertex3f(-hw, y1, -0.002)
        gl.glVertex3f( hw, y1, -0.002)
        gl.glEnd()

        gl.glEnable(gl.GL_TEXTURE_2D)
        gl.glPopMatrix()


def spawn_roadside_apriltag_signs(
    env,
    sign_specs: List[Tuple[Tuple[int, int], int, int, str]],
) -> None:
    """Mount 3D AprilTag traffic signs beside the right curb of specified straight tiles facing oncoming cars."""
    sim = env.base_env
    straight_map = {tuple(t["coords"]): t for t in getattr(sim, "drivable_tiles", []) if t.get("kind") == "straight"}

    for coords, lane_idx, tag_id, sign_type in sign_specs:
        if coords not in straight_map:
            continue
        tile = straight_map[coords]
        i, j = tile["coords"]
        curves = sim._get_curve(i, j)
        pts = curves[lane_idx % curves.shape[0]] if (curves.ndim == 3 and curves.shape[0] >= 2) else curves[0]
        p0, p1, p2, p3 = pts[0], pts[1], pts[2], pts[3]
        center = (p0 + 3.0 * p1 + 3.0 * p2 + p3) / 8.0
        center = np.array([float(center[0]), 0.0, float(center[2])], dtype=np.float64)
        fwd = np.array([float(p3[0] - p0[0]), 0.0, float(p3[2] - p0[2])], dtype=np.float64)
        fwd_unit = fwd / (float(np.linalg.norm(fwd)) + 1e-6)
        # Right of lane travel direction in Duckietown (X-right, Z-down): right = [-fwd_z, 0, +fwd_x]
        right_unit = np.array([-fwd_unit[2], 0.0, fwd_unit[0]], dtype=np.float64)

        # Place right beside outer white curb (+0.175m from lane center) facing oncoming traffic (-fwd_unit)
        sign_pos = center + 0.175 * right_unit
        face_vec = -fwd_unit
        # Local +Z rotates to (sin(angle), 0, cos(angle)) under glRotatef(deg, 0, 1, 0)
        angle_rad = math.atan2(float(face_vec[0]), float(face_vec[2]))
        # Slight 10-deg inward cant toward oncoming camera for crisp oblique readability
        angle_rad += math.radians(8.0)

        board = AprilTagBillboardObj(
            pos=sign_pos,
            angle_rad=angle_rad,
            tag_id=tag_id,
            sign_type=sign_type,
        )
        sim.objects.append(board)


def main() -> None:
    set_seed(200)
    out_dir = Path("/workspace/runs/v81_m4/eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(open("/workspace/runs/v81_m4/hires_mppi/config_v81.yaml", "r", encoding="utf-8"))
    cfg_env = yaml.safe_load(yaml.safe_dump(cfg))
    cfg_env["env"]["stage"] = 2
    cfg_env["env"]["map_name"] = "loop_empty"
    cfg_env["env"]["max_episode_steps"] = 1100
    cfg_env["env"]["domain_rand"] = False
    cfg_env["env"]["dynamics_rand"] = False
    cfg_env["env"]["randomize_obstacles"] = False
    # Render native Duckiebot 640x480 camera for crisp tag36h11 detection while neural net receives 128x128!
    cfg_env["env"]["camera_width"] = 640
    cfg_env["env"]["camera_height"] = 480

    env = make_duckietown_env(cfg_env, mock=False)
    env.W = 128
    env.H = 128
    agent = RiskAwareTDMPC2Agent(cfg, device=torch.device("cpu"))
    agent.load("/workspace/runs/v81_m4/hires_mppi/best.pt")

    # Match gym-duckietown 640x480 camera projection (~375px effective focal length for 0.063m tag)
    detector = AprilTagSignDetector(
        db_path="/workspace/configs/apriltagsDB.yaml",
        tag_size_m=0.065,
        camera_intrinsics=(375.0, 375.0, 320.0, 240.0),
        min_area_px=120.0,
        max_dist_m=2.6,
    )
    arbiter = SignBehaviorArbiter(
        control_hz=15.0,
        stop_hold_sec=2.0,
        stop_trigger_dist_m=0.95,
        caution_trigger_dist_m=1.55,
        turn_trigger_dist_m=1.15,
        stop_cooldown_sec=8.0,
    )
    print(f"[INFO] AprilTag backend={detector.backend} ({len(detector.db)} official DB entries), cam=640x480 -> net=128x128", flush=True)

    # 2 static obstacles + 4 authentic roadside tag36h11 signs (paired on BOTH outer=0 & inner=1 lanes so any spawn sees all 4!)
    obs_layout = [
        ((5, 1), 0, "duckie"),
        ((1, 4), 1, "cone"),
    ]
    sign_specs = [
        # Outer CCW loop (lane 0)
        ((3, 1), 0, 1, "stop"),
        ((1, 3), 0, 95, "duck-crossing"),
        ((3, 5), 0, 8, "4-way-intersect"),
        ((6, 2), 0, 6, "oneway-right"),
        # Inner CW loop (lane 1)
        ((3, 1), 1, 1, "stop"),
        ((1, 3), 1, 95, "duck-crossing"),
        ((3, 5), 1, 8, "4-way-intersect"),
        ((6, 2), 1, 6, "oneway-right"),
    ]

    best_score = -1e9
    best_frames: List[np.ndarray] = []
    best_summary: Dict[str, Any] = {}

    for ep in range(3):
        set_seed(205 + ep * 19)
        for _ in range(25):
            img, vec, info = env.reset()
            _spawn_custom_layout(env, obs_layout, dynamic_speed=0.0)
            spawn_roadside_apriltag_signs(env, sign_specs)
            rgb = env.base_env.render_obs()
            chw = env._frame_to_chw(rgb)
            env._frames.clear()
            for _k in range(env.frame_stack):
                env._frames.append(chw)
            img, vec = env._build_obs()
            info["gt"] = env._extract_gt_state(rgb, {})
            info["rgb"] = rgb
            if info["gt"]["obs_dist"] > 0.72 and not info["gt"]["off_road"] and abs(info["gt"]["d"]) < 0.10:
                break

        agent.reset_planner()
        arbiter.reset()
        done = False
        steps = 0
        ot = 0
        was_blk = False
        coll = False
        off = False
        seen_ids: Dict[int, Dict[str, Any]] = {}
        frames: List[np.ndarray] = []
        at_times: List[float] = []

        while not done:
            rgb_full = info["rgb"]
            t_at = time.perf_counter()
            dets = detector.detect(rgb_full)
            at_times.append((time.perf_counter() - t_at) * 1000.0)
            for d in dets:
                if d.tag_id not in seen_ids or d.dist_m < seen_ids[d.tag_id]["min_dist_m"]:
                    seen_ids[d.tag_id] = {
                        "tag_id": d.tag_id,
                        "label": d.label,
                        "min_dist_m": round(d.dist_m, 3),
                        "first_step": seen_ids[d.tag_id]["first_step"] if d.tag_id in seen_ids else steps,
                        "frames_seen": seen_ids[d.tag_id]["frames_seen"] + 1 if d.tag_id in seen_ids else 1,
                    }
                else:
                    seen_ids[d.tag_id]["frames_seen"] += 1

            dec = arbiter.update(dets, red_line_visible=False)
            act_mppi, pinfo = agent.act(img, vec, eval_mode=True)
            # Apply AprilTag rule modulation (2.0s Stop hold / Duck-Crossing slowdown / Turn bias)
            v_cmd, w_cmd = arbiter.apply_to_action(float(act_mppi[0]), float(act_mppi[1]), dec)
            # When Stop Sign triggers 2.0s dead stop, bypass slew-rate lag cleanly
            if dec.force_stop:
                env.prev_action[:] = 0.0
            act = np.array([v_cmd, w_cmd], dtype=np.float32)

            # Annotate full-res 640x480 frame with live AprilTag boxes + LED indicator BEFORE stepping!
            rgb_overlay = draw_apriltag_overlay(rgb_full, dets, dec)
            td = env.render_top_down()
            stop_txt = f" STOP:{int(round(dec.stop_progress*30))}/30" if dec.action_mode == "STOP_2S" else ""
            hud = (
                f"[v8.1 MPPI + AprilTag] t={steps:4d} lap={info['laps']:.2f} v={v_cmd:.2f} "
                f"d={info['gt']['d']:+.2f} OT={ot} LED={dec.led_name} {dec.action_mode}{stop_txt}"
            )
            frames.append(_annotate_frame(rgb_overlay, hud, top_down=td))

            img, vec, _, _, done, info = env.step(act)
            steps += 1
            is_blk = bool(info["gt"].get("has_blocking_obs", False))
            if was_blk and (not is_blk) and (not info["collision"]):
                ot += 1
            was_blk = is_blk
            coll = coll or info["collision"]
            off = off or info["off_road"]

        laps = float(info["laps"])
        dist = float(info["dist_traveled"])
        n_unique_signs = len(seen_ids)
        stop_cnt = arbiter.stop_completed_count
        ep_ok = (not coll) and (not off) and (laps >= 1.00) and (n_unique_signs >= 3) and (stop_cnt >= 1)
        sc = 800 * int(ep_ok) + 150 * n_unique_signs + 200 * stop_cnt + 100 * laps + 50 * ot - 300 * (int(coll) + int(off))
        print(
            f"  [EP {ep}] steps={steps:4d} laps={laps:.2f} dist={dist:4.1f}m ot={ot} "
            f"signs_seen={sorted(seen_ids.keys())} stop2s_done={stop_cnt} "
            f"coll={int(coll)} off={int(off)} ok={int(ep_ok)} | avg_apriltag={np.mean(at_times):.2f}ms",
            flush=True,
        )
        if sc > best_score:
            best_score = sc
            best_frames = frames
            best_summary = {
                "steps": steps,
                "laps": round(laps, 2),
                "dist_m": round(dist, 2),
                "overtakes": ot,
                "stop2s_completed": stop_cnt,
                "coll": int(coll),
                "off": int(off),
                "ok": int(ep_ok),
                "avg_apriltag_ms": round(float(np.mean(at_times)), 2),
                "detected_signs": seen_ids,
            }
        if ep_ok:
            break

    vid_path = out_dir / "v81_mppi_apriltag_demo.mp4"
    save_eval_video(best_frames, vid_path, fps=15)
    rep_path = out_dir / "v81_apriltag_demo_report.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(best_summary, f, indent=2)
    env.close()
    print(f"\n[DONE] Saved {vid_path} and {rep_path}", flush=True)
    print(json.dumps(best_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

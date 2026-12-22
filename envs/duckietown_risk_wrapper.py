"""Duckietown (daffy) Risk-Aware Environment Wrapper & Mock Environment.

Features:
1. 4-frame RGB stacking (12, H, W) + 4D proprio/rule vector [v_prev, omega_prev, stop_timer_norm, stop_done]
2. Curriculum stages:
   - Stage 1: Lane following (loop_empty)
   - Stage 2: Static obstacles (loop_obstacles)
   - Stage 3: Stop signs & red stop-line rule (4way / udem1)
   - Stage 4: Dynamic obstacles + domain randomization
3. Decoupled task reward `r_t`, safety cost `c_t in [0, 1]`, and 6D auxiliary GT `aux_gt`.
4. Built-in `MockDuckietownEnv` so the entire pipeline can be dry-run on Mac without OpenGL.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np


STAGE_DEFAULT_MAPS = {
    1: "loop_empty",
    2: "loop_empty",   # Clean loop + programmatically spawned right-lane-blocking static obstacles
    3: "4way",
    4: "loop_empty",   # Clean loop + programmatically spawned right-lane dynamic moving/crossing obstacles
}


def _detect_red_stop_line_ratio(rgb_img: np.ndarray) -> float:
    """Detect horizontal red stop-line strip in bottom-center road ROI.

    Requires BOTH strong red area AND horizontal column span (>= 40% of ROI width) so a compact
    red Duckiebot vehicle ahead NEVER false-triggers the intersection stop-line detector!
    """
    h, w, _ = rgb_img.shape
    roi = rgb_img[int(h * 0.66) : int(h * 0.96), int(w * 0.18) : int(w * 0.82)]
    r = roi[:, :, 0].astype(np.float32)
    g = roi[:, :, 1].astype(np.float32)
    b = roi[:, :, 2].astype(np.float32)
    red_mask = (r > 145.0) & (r > 1.65 * g) & (r > 1.65 * b)
    col_span = float(np.mean(np.any(red_mask, axis=0)))
    if col_span < 0.40:
        return 0.0
    return float(np.mean(red_mask))


class MockDuckietownEnv:
    """Pure-NumPy kinematic mock of Duckietown for fast Mac/CI debugging without OpenGL."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.env_cfg = cfg["env"]
        self.H = int(self.env_cfg["camera_height"])
        self.W = int(self.env_cfg["camera_width"])
        self.dt = 1.0 / float(self.env_cfg["frame_rate"])
        self.max_steps = int(self.env_cfg["max_episode_steps"])
        self.stage = int(self.env_cfg["stage"])
        self.reset()

    def reset(self) -> np.ndarray:
        self.step_count = 0
        self.d = float(np.random.uniform(-0.08, 0.08))        # lateral offset (m)
        self.phi = float(np.random.uniform(-0.15, 0.15))      # heading error (rad)
        self.s = 0.0                                          # progress along lane (m)
        self.obs_s = float(np.random.uniform(0.9, 1.8)) if self.stage >= 2 else 9.9
        self.obs_d = float(np.random.uniform(-0.05, 0.12))
        self.obs_vel_d = float(np.random.choice([-1.0, 1.0]) * 0.12) if self.stage >= 4 else 0.0
        self.stop_s = float(np.random.uniform(1.2, 2.2)) if self.stage >= 3 else 9.9
        return self._render_fake_rgb()

    def _render_fake_rgb(self) -> np.ndarray:
        img = np.full((self.H, self.W, 3), 50, dtype=np.uint8)
        # Draw yellow center line shifted by lateral error d
        cx = int(np.clip(self.W * 0.5 - self.d * 140.0 - self.phi * 25.0, 4, self.W - 5))
        img[self.H // 2 :, max(0, cx - 2) : min(self.W, cx + 2)] = [230, 210, 30]
        # Draw white right border
        rx = int(np.clip(cx + self.W * 0.35, 0, self.W - 1))
        img[self.H // 2 :, max(0, rx - 2) : min(self.W, rx + 2)] = [240, 240, 240]
        # Draw obstacle blob if ahead
        ds_obs = self.obs_s - self.s
        if 0.05 < ds_obs < 1.5:
            ox = int(np.clip(cx + (self.obs_d - self.d) * 140.0, 4, self.W - 5))
            oy = int(np.clip(self.H * (0.9 - 0.35 * ds_obs), self.H // 3, self.H - 6))
            rad = int(np.clip(10 / (ds_obs + 0.3), 2, 10))
            img[max(0, oy - rad) : min(self.H, oy + rad), max(0, ox - rad) : min(self.W, ox + rad)] = [245, 190, 20]
        # Draw red stop line if approaching
        ds_stop = self.stop_s - self.s
        if 0.0 < ds_stop < 0.7:
            sy = int(np.clip(self.H * (0.92 - 0.35 * ds_stop), int(self.H * 0.6), self.H - 4))
            img[sy : min(self.H, sy + 6), int(self.W * 0.2) : int(self.W * 0.8)] = [220, 30, 30]
        return img

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        v = float(np.clip(action[0], 0.0, 1.0)) * 0.45
        omega = float(np.clip(action[1], -1.0, 1.0)) * 2.5

        self.phi += omega * self.dt
        self.s += v * math.cos(self.phi) * self.dt
        self.d += v * math.sin(self.phi) * self.dt
        self.step_count += 1

        # Move dynamic obstacle laterally
        if self.stage >= 4:
            self.obs_d += self.obs_vel_d * self.dt
            if abs(self.obs_d) > 0.22:
                self.obs_vel_d *= -1.0

        # Respawn obstacle / stop line periodically for continuous lap simulation
        if self.stage >= 2 and (self.s - self.obs_s) > 0.4:
            self.obs_s = self.s + float(np.random.uniform(1.0, 1.8))
            self.obs_d = float(np.random.uniform(-0.08, 0.12))
        if self.stage >= 3 and (self.s - self.stop_s) > 0.35:
            self.stop_s = self.s + float(np.random.uniform(1.5, 2.5))

        obs_dist = math.hypot(self.obs_s - self.s, self.obs_d - self.d) if self.stage >= 2 else 5.0
        obs_angle = math.atan2(self.obs_d - self.d, max(1e-3, self.obs_s - self.s)) - self.phi
        stop_dist = max(0.0, self.stop_s - self.s) if self.stage >= 3 else 5.0
        off_road = abs(self.d) > 0.26

        done = off_road or (self.step_count >= self.max_steps)
        info = {
            "mock_gt": {
                "d": self.d,
                "phi": self.phi,
                "obs_dist": obs_dist,
                "obs_angle": obs_angle,
                "stop_dist": stop_dist,
                "off_road": off_road,
            }
        }
        return self._render_fake_rgb(), 0.0, done, info

    def close(self) -> None:
        pass


class DuckietownRiskEnv:
    """Unified Risk-Aware wrapper for both `gym-duckietown (daffy)` and `MockDuckietownEnv`."""

    def __init__(self, cfg: Dict[str, Any], mock: bool = False) -> None:
        self.cfg = cfg
        self.env_cfg = cfg["env"]
        self.rew_cfg = cfg["reward"]
        self.mock = mock
        self.driving_view = None  # optional center crop shared by control and scoring

        self.stage = int(self.env_cfg["stage"])
        self.frame_stack = int(self.env_cfg["frame_stack"])
        self.H = int(self.env_cfg["camera_height"])
        self.W = int(self.env_cfg["camera_width"])
        self.dt = 1.0 / float(self.env_cfg["frame_rate"])
        self.max_steps = int(self.env_cfg["max_episode_steps"])

        self.safe_obs_dist = float(self.env_cfg["safe_obs_dist"])
        self.collision_obs_dist = float(self.env_cfg["collision_obs_dist"])
        self.wrong_way_angle = float(self.env_cfg.get("wrong_way_angle", 1.20))
        self.max_v_phys = float(self.env_cfg.get("max_v_phys", 0.50))
        self.max_omega_phys = float(self.env_cfg.get("max_omega_phys", 5.0))
        self.max_delta_v = float(self.env_cfg.get("max_delta_v", 0.35))
        self.max_delta_omega = float(self.env_cfg.get("max_delta_omega", 0.35))
        self.stop_hold_steps = max(1, int(round(float(self.env_cfg["stop_hold_seconds"]) / self.dt)))
        self.stop_speed_thresh = float(self.env_cfg["stop_speed_thresh"])
        self.stop_cooldown_steps = int(self.env_cfg["stop_cooldown_steps"])

        self.map_name = self.env_cfg.get("map_name") or STAGE_DEFAULT_MAPS.get(self.stage, "loop_empty")
        raw_maps = self.env_cfg.get("train_maps") or []
        if isinstance(raw_maps, str):
            raw_maps = [m.strip() for m in raw_maps.split(",") if m.strip()]
        self.train_maps: List[str] = list(raw_maps) if raw_maps else [self.map_name]
        self.domain_rand = bool(self.env_cfg["domain_rand"])
        self.dynamics_rand = bool(self.env_cfg.get("dynamics_rand", False))
        self.randomize_obstacles = bool(self.env_cfg.get("randomize_obstacles", False))
        self._map_envs: Dict[str, Any] = {}
        self._map_rr_idx = 0

        if self.mock:
            self.base_env = MockDuckietownEnv(cfg)
        else:
            self.base_env = self._get_or_create_map_env(self.train_maps[0])
            self.map_name = self.train_maps[0]

        self._frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self._dynamic_objs: List[Dict[str, Any]] = []
        self._reset_internal_state()

    def _get_or_create_map_env(self, map_name: str):
        if map_name not in self._map_envs:
            from gym_duckietown.envs import DuckietownEnv

            self._map_envs[map_name] = DuckietownEnv(
                map_name=map_name,
                seed=self.env_cfg.get("sim_seed"),
                domain_rand=self.domain_rand,
                dynamics_rand=self.dynamics_rand,
                camera_width=self.W,
                camera_height=self.H,
                frame_rate=int(self.env_cfg["frame_rate"]),
                max_steps=self.max_steps,
                user_tile_start=None,
            )
        return self._map_envs[map_name]

    def _reset_internal_state(self) -> None:
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.stop_timer = 0
        self.stop_zone_frames = 0
        self.stop_cooldown = 0
        self.stop_completed_flag = 0.0
        self.episode_steps = 0
        self._was_in_stop_zone = False
        self.dist_traveled = 0.0
        self._prev_xz: Optional[np.ndarray] = None
        self.cum_theta = 0.0
        self._prev_theta: Optional[float] = None
        self._loop_center: Optional[Tuple[float, float]] = None

    def _setup_custom_right_lane_obstacles(self) -> None:
        """Programmatically spawn 6 strictly STAGGERED Inner/Outer lane obstacles on `loop_empty`.

        Verified directly on gym-duckietown (daffy):
          - `curves[0]` is ALWAYS the OUTER loop lane (cross < 0)
          - `curves[1]` is ALWAYS the INNER loop lane (cross > 0)
        By alternating 3 OUTER + 3 INNER obstacles on 6 well-separated straight tiles (spacing >= 1.17 m):
          - The road is NEVER blocked wall-to-wall; left-lane overtaking is always feasible.
          - Regardless of whether ego spawns on the inner or outer loop, EVERY lap guarantees
            3 obstacles dead-center (d = 0.00m) in ego's OWN driving lane + 3 staggered in the opposite lane.
        Stage 4 makes obstacles dynamically patrol ALONG their lanes (slow moving traffic / oncoming traffic)
        plus proximity-triggered lateral intrusion so ego MUST react to moving obstacles in its own lane.
        """
        self._dynamic_objs = []
        if self.mock or self.stage not in (2, 4):
            return

        sim = self.base_env
        try:
            from gym_duckietown.objects import WorldObj
            from gym_duckietown.objmesh import get_mesh
            from gym_duckietown.simulator import get_duckiebot_mesh
        except Exception:
            return

        straight_map = {tuple(t["coords"]): t for t in getattr(sim, "drivable_tiles", []) if t.get("kind") == "straight"}
        if not straight_map:
            return

        selected_specs = []
        if not self.randomize_obstacles:
            # 4 strictly STAGGERED Inner/Outer straight tiles on loop_empty (spacing > 1.8m!)
            preferred_layout = [
                ((3, 1), 0, "cone"),       # Top straight, OUTER lane (c0)
                ((6, 2), 1, "duckiebot"),  # Right straight, INNER lane (c1)
                ((3, 5), 0, "duckie"),     # Bottom straight, OUTER lane (c0)
                ((1, 3), 1, "cone"),       # Left straight, INNER lane (c1)
            ]
            for coords, lane_idx, kind in preferred_layout:
                if coords in straight_map:
                    selected_specs.append((straight_map[coords], lane_idx, kind))

        # Randomized or multi-map staggered placement: prevents memorizing fixed obstacle coordinates!
        # Keep 4way / udem1 intersection maps obstacle-free unless `obstacles_on_stop_maps` is enabled (v8.2+!)
        is_stop_map = any(k in self.map_name.lower() for k in ("4way", "inter", "udem"))
        if is_stop_map and not bool(self.env_cfg.get("obstacles_on_stop_maps", False)):
            sim.objects = []
            return

        if self.randomize_obstacles or not selected_specs:
            # 50% duckiebot, 25% duckie, 25% cone -> strong supervision on rear-view Duckiebot circlegrid!
            kinds = ["duckiebot", "duckiebot", "duckie", "cone"]
            tiles_list = list(straight_map.values())
            np.random.shuffle(tiles_list)
            picked = []
            max_obs = 3 if is_stop_map else min(4, max(2, len(tiles_list) // 3))
            min_manhattan = 3 if not is_stop_map else 2
            for t in tiles_list:
                c = t["coords"]
                if all(abs(c[0] - p["coords"][0]) + abs(c[1] - p["coords"][1]) >= min_manhattan for p in picked):
                    picked.append(t)
                if len(picked) >= max_obs:
                    break
            parity = int(np.random.randint(0, 2))
            for idx, t in enumerate(picked):
                k = kinds[int(np.random.randint(0, len(kinds)))]
                selected_specs.append((t, (idx + parity) % 2, k))

        sim.objects = []
        # Clear 84x84 visual visibility at 0.8-1.1m ahead while still fitting cleanly inside a 29cm lane
        heights = {"cone": 0.15, "duckie": 0.15, "duckiebot": 0.17}
        speed = float(self.env_cfg.get("dynamic_obs_speed", 0.16))

        for idx, (tile, lane_idx, kind) in enumerate(selected_specs):
            i, j = tile["coords"]
            curves = sim._get_curve(i, j)
            if curves.ndim == 3 and curves.shape[0] >= 2:
                pts = curves[lane_idx % curves.shape[0]]
            else:
                pts = curves[0] if curves.ndim == 3 else curves

            # Midpoint of cubic Bezier curve (+ optional +/-10cm longitudinal jitter when randomizing!)
            p0, p1, p2, p3 = pts[0], pts[1], pts[2], pts[3]
            center = (p0 + 3.0 * p1 + 3.0 * p2 + p3) / 8.0
            center = np.array([float(center[0]), 0.0, float(center[2])], dtype=np.float64)

            fwd = np.array([float(p3[0] - p0[0]), 0.0, float(p3[2] - p0[2])], dtype=np.float64)
            fwd_unit = fwd / (float(np.linalg.norm(fwd)) + 1e-6)
            if self.randomize_obstacles:
                center = center + float(np.random.uniform(-0.10, 0.10)) * fwd_unit
            # Left vector in (X-right, Z-down): [fwd_z, 0, -fwd_x]; right curb is -left_unit
            left_unit = np.array([fwd_unit[2], 0.0, -fwd_unit[0]], dtype=np.float64)
            angle_rad = math.atan2(-fwd_unit[2], fwd_unit[0])

            mesh = get_duckiebot_mesh("red") if kind == "duckiebot" else get_mesh(kind)
            scale = heights[kind] / float(mesh.max_coords[1])
            obj_desc = {
                "kind": kind,
                "mesh": mesh,
                "pos": center.copy(),
                "angle": angle_rad,
                "scale": scale,
                "optional": False,
                "static": True,
            }
            # safety_radius_mult=0.80 prevents inflated bounding-box false crashes during clean 24cm passing
            obj = WorldObj(obj_desc, domain_rand=False, safety_radius_mult=0.80)
            # Tag object with BOTH road lane index AND exact 2D lane forward tangent (works on ANY map incl. S-curves!)
            obj._lane_idx = int(lane_idx % 2)
            obj._fwd_unit_2d = np.array([float(fwd_unit[0]), float(fwd_unit[2])], dtype=np.float64)
            sim.objects.append(obj)

            if self.stage == 4:
                # Alternate dynamic behaviors that ALWAYS stay relevant to their assigned lane:
                # - Even/most obstacles: patrol ALONG the lane centerline (slow moving / oncoming vehicle!)
                # - Duckies (idx 0, 3): proximity-triggered step-in from right curb into lane center (d=+0.12 -> 0.00)!
                if kind == "duckie":
                    self._dynamic_objs.append(
                        {
                            "mode": "step_in",
                            "obj": obj,
                            "base_pos": center.copy(),
                            "right_unit": -left_unit,
                            "curb_offset": 0.13,
                            "progress": 0.0,
                        }
                    )
                    # Start duckie slightly toward right curb; steps dead-center into lane as ego approaches!
                    obj.pos = center + 0.13 * (-left_unit)
                else:
                    self._dynamic_objs.append(
                        {
                            "mode": "patrol",
                            "obj": obj,
                            "base_pos": center.copy(),
                            "motion_vec": fwd_unit,
                            "phase": float(np.random.uniform(0.0, 2.0 * math.pi)),
                            "amp": 0.22,
                            "freq": speed * float(np.random.uniform(3.5, 5.5)),
                        }
                    )

    def _update_dynamic_obstacles(self) -> None:
        if self.mock or not self._dynamic_objs:
            return
        t = self.episode_steps * self.dt
        ego_pos = np.asarray(self.base_env.cur_pos, dtype=np.float64)
        for item in self._dynamic_objs:
            if item["mode"] == "patrol":
                # Moves smoothly ALONG its own lane (stays dead-center in lane, never drifts out of lane!)
                offset = item["amp"] * math.sin(item["freq"] * t + item["phase"])
                item["obj"].pos = item["base_pos"] + offset * item["motion_vec"]
            elif item["mode"] == "step_in":
                # Smoothly steps from right curb (0.13m) into dead-center of lane (0.0m) when ego is within 1.35m!
                dist_to_ego = float(math.hypot(ego_pos[0] - item["base_pos"][0], ego_pos[2] - item["base_pos"][2]))
                target_prog = 1.0 if dist_to_ego < 1.35 else 0.0
                item["progress"] += float(np.clip(target_prog - item["progress"], -0.06, 0.10))
                cur_offset = item["curb_offset"] * (1.0 - item["progress"])
                item["obj"].pos = item["base_pos"] + cur_offset * item["right_unit"]

    def render_top_down(self) -> Optional[np.ndarray]:
        """Render bird's-eye top-down RGB frame from gym-duckietown for split-view showcase videos."""
        if self.mock:
            return None
        try:
            frame = self.base_env.render(mode="top_down")
            if frame is not None:
                return np.asarray(frame, dtype=np.uint8)
        except Exception:
            pass
        return None

    def _extract_gt_state(self, rgb_img: np.ndarray, raw_info: Dict[str, Any]) -> Dict[str, Any]:
        """Extract geometric/obstacle/stop-line ground truth for cost & auxiliary head supervision."""
        if self.mock:
            gt = raw_info["mock_gt"]
            red_ratio = _detect_red_stop_line_ratio(rgb_img)
            stop_visible = 1.0 if (gt["stop_dist"] < 0.7 or red_ratio > 0.08) else 0.0
            return {
                "d": float(gt["d"]),
                "phi": float(gt["phi"]),
                "obs_dist": float(gt["obs_dist"]),
                "obs_angle": float(gt["obs_angle"]),
                "obs_fwd": float(gt["obs_dist"]) * math.cos(float(gt["obs_angle"])),
                "obs_lat": float(gt["obs_dist"]) * math.sin(float(gt["obs_angle"])),
                "stop_dist": float(gt["stop_dist"]),
                "stop_visible": stop_visible,
                "off_road": bool(gt["off_road"]),
                "wrong_way": bool(abs(float(gt["phi"])) > self.wrong_way_angle),
                "collision": bool(gt["obs_dist"] < self.collision_obs_dist),
                "in_stop_zone": bool(self.stage >= 3 and (gt["stop_dist"] < 0.28 or red_ratio > 0.09)),
            }

        # Real gym-duckietown (daffy) ground-truth extraction
        sim = self.base_env
        off_road = False
        try:
            lane_pose = sim.get_lane_pos2(sim.cur_pos, sim.cur_angle)
            d = float(lane_pose.dist)
            phi = float(lane_pose.angle_rad)
        except Exception:
            d = 0.5
            phi = 0.0
            off_road = True

        # Compute (1) closest obstacle overall for safety/collision, AND (2) closest blocking obstacle in EGO'S RIGHT LANE
        min_obs_dist = 5.0
        obs_angle = 0.0
        obs_fwd = 5.0
        obs_lat = 0.0
        block_fwd = 5.0
        block_lat = 0.0
        has_blocking_obs = False

        cur_pos = np.asarray(sim.cur_pos, dtype=np.float64)
        cur_angle = float(sim.cur_angle)
        heading_vec = np.array([math.cos(cur_angle), -math.sin(cur_angle)])
        # Verified on gym-duckietown (X-right, Z-down): LEFT of heading is [heading_z, -heading_x]
        left_vec = np.array([heading_vec[1], -heading_vec[0]])

        # Determine ego's exact loop lane (0=outer CCW cross<0, 1=inner CW cross>=0), invariant to ego yaw during overtaking!
        ts = float(getattr(sim, "road_tile_size", 0.585))
        drivable = getattr(sim, "drivable_tiles", [])
        if drivable:
            cx = float(np.mean([(t["coords"][0] + 0.5) * ts for t in drivable]))
            cz = float(np.mean([(t["coords"][1] + 0.5) * ts for t in drivable]))
            ego_cross = (cur_pos[0] - cx) * heading_vec[1] - (cur_pos[2] - cz) * heading_vec[0]
            ego_lane_idx = 0 if ego_cross < 0.0 else 1
        else:
            ego_lane_idx = 0

        for obj in getattr(sim, "objects", []):
            kind = str(getattr(obj, "kind", "")).lower()
            if "sign" in kind or "tree" in kind or "house" in kind:
                continue
            opos = np.asarray(obj.pos, dtype=np.float64)
            rel = np.array([opos[0] - cur_pos[0], opos[2] - cur_pos[2]])
            fwd = float(np.dot(rel, heading_vec))
            lat = float(np.dot(rel, left_vec))
            dist = float(np.linalg.norm(rel))

            # Closest forward/beside obstacle for collision & risk head
            if fwd >= -0.15 and dist < min_obs_dist:
                min_obs_dist = dist
                obs_fwd = fwd
                obs_lat = lat
                obs_angle = math.atan2(lat, max(1e-4, fwd))

            # Map-agnostic, yaw-invariant same-lane blocking detection (works on loops, S-curves & multi-turn towns!):
            # Opposite-lane traffic has dot(heading, obj_fwd) ~ -1.0; ego's own lane has dot > +0.35 even at 45 deg yaw!
            obj_fwd2d = getattr(obj, "_fwd_unit_2d", None)
            if obj_fwd2d is not None:
                same_lane = float(np.dot(heading_vec, obj_fwd2d)) > 0.35
            else:
                obj_lane = getattr(obj, "_lane_idx", None)
                same_lane = (obj_lane == ego_lane_idx) if (obj_lane is not None) else (-0.12 <= (d - lat) <= 0.16)
            if same_lane and (-0.34 < fwd < 1.35) and (abs(lat) < 0.45):
                if fwd < block_fwd:
                    block_fwd = fwd
                    block_lat = lat
                    has_blocking_obs = True

        # Red stop-line visual heuristic + proximity check (active on Stage 3 AND all intersection maps incl. 4way & udem1!)
        has_stop_lines = (self.stage == 3) or any(k in self.map_name.lower() for k in ("4way", "inter", "udem"))
        red_ratio = _detect_red_stop_line_ratio(rgb_img) if has_stop_lines else 0.0
        stop_visible = 1.0 if (has_stop_lines and red_ratio > 0.035) else 0.0
        stop_dist = float(np.clip(1.0 - 4.0 * red_ratio, 0.0, 1.0)) if stop_visible > 0.5 else 2.0
        in_stop_zone = bool(has_stop_lines and red_ratio > 0.075)

        collision = bool(min_obs_dist < self.collision_obs_dist)
        wrong_way = bool(abs(phi) > self.wrong_way_angle)
        # Strict asphalt-road white-curb boundary in gym-duckietown:
        # d = 0 is right-lane center; d = +0.13m puts right tire onto right grass; d = -0.34m puts left tire onto left grass.
        if not off_road and (d > 0.13 or d < -0.34):
            off_road = True

        return {
            "d": d,
            "phi": phi,
            "obs_dist": min_obs_dist,
            "obs_angle": obs_angle,
            "obs_fwd": obs_fwd,
            "obs_lat": obs_lat,
            "block_fwd": block_fwd,
            "block_lat": block_lat,
            "has_blocking_obs": has_blocking_obs,
            "stop_dist": stop_dist,
            "stop_visible": stop_visible,
            "off_road": off_road,
            "wrong_way": wrong_way,
            "collision": collision,
            "in_stop_zone": in_stop_zone,
        }

    def _build_obs(self) -> Tuple[np.ndarray, np.ndarray]:
        # Stack K frames along channel dim -> (3*K, H, W) uint8
        stacked = np.concatenate(list(self._frames), axis=0)
        stop_timer_norm = min(1.0, self.stop_timer / float(self.stop_hold_steps))
        vec = np.array(
            [
                self.prev_action[0],
                self.prev_action[1],
                stop_timer_norm,
                self.stop_completed_flag,
            ],
            dtype=np.float32,
        )
        return stacked, vec

    def _frame_to_chw(self, rgb_img: np.ndarray) -> np.ndarray:
        if rgb_img.shape[0] != self.H or rgb_img.shape[1] != self.W:
            import cv2

            rgb_img = cv2.resize(rgb_img, (self.W, self.H), interpolation=cv2.INTER_AREA)
        return np.transpose(rgb_img, (2, 0, 1)).astype(np.uint8)

    def reset(self) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        self._reset_internal_state()

        if self.mock:
            rgb = self.base_env.reset()
            gt = self._extract_gt_state(
                rgb,
                {
                    "mock_gt": {
                        "d": self.base_env.d,
                        "phi": self.base_env.phi,
                        "obs_dist": 5.0,
                        "obs_angle": 0.0,
                        "stop_dist": 5.0,
                        "off_road": False,
                    }
                },
            )
        else:
            # Multi-map round-robin switching when train_maps has >1 maps (0.01s via cached DuckietownEnv!)
            if len(self.train_maps) > 1:
                next_map = self.train_maps[self._map_rr_idx % len(self.train_maps)]
                self._map_rr_idx += 1
                self.base_env = self._get_or_create_map_env(next_map)
                self.map_name = next_map

            # Ensure clean right-lane spawn well ahead of the first obstacle (eliminates 1-second off-lane spawns!)
            rgb = None
            gt = None
            for _attempt in range(30):
                rgb = self.base_env.reset()
                if self.dynamics_rand:
                    # Explicit Sim-to-Real motor calibration randomization (+/-16% gain, +/-0.08 trim)
                    self.base_env.gain = float(np.random.uniform(0.84, 1.16))
                    self.base_env.trim = float(np.random.uniform(-0.08, 0.08))
                self._setup_custom_right_lane_obstacles()
                # Re-render after placing custom right-lane obstacles so obs reflects them immediately
                try:
                    rgb = self.base_env.render_obs()
                except Exception:
                    pass
                if self.driving_view is not None:
                    rgb = self.driving_view(rgb)
                gt = self._extract_gt_state(rgb, {})
                if (not gt["off_road"]) and abs(gt["d"]) < 0.11 and abs(gt["phi"]) < 0.32 and gt["obs_dist"] > 0.72:
                    break

        chw = self._frame_to_chw(rgb)
        self._frames.clear()
        for _ in range(self.frame_stack):
            self._frames.append(chw)

        aux_gt = self._pack_aux_gt(gt)
        img, vec = self._build_obs()
        if not self.mock:
            self._prev_xz = np.array([float(self.base_env.cur_pos[0]), float(self.base_env.cur_pos[2])], dtype=np.float64)
            ts = float(getattr(self.base_env, "road_tile_size", 0.585))
            drivable = getattr(self.base_env, "drivable_tiles", [])
            if drivable:
                cx = float(np.mean([(t["coords"][0] + 0.5) * ts for t in drivable]))
                cz = float(np.mean([(t["coords"][1] + 0.5) * ts for t in drivable]))
                self._loop_center = (cx, cz)
                self._prev_theta = math.atan2(self._prev_xz[1] - cz, self._prev_xz[0] - cx)
        return img, vec, {"aux_gt": aux_gt, "gt": gt, "rgb": rgb, "dist_traveled": 0.0, "laps": 0.0}

    @staticmethod
    def _pack_aux_gt(gt: Dict[str, Any]) -> np.ndarray:
        # Ground latent representation explicitly in ego-lane blocking obstacle vs opposite-lane obstacle!
        blk_fwd = float(gt.get("block_fwd", gt["obs_dist"]))
        has_blk = 1.0 if bool(gt.get("has_blocking_obs", False)) else 0.0
        return np.array(
            [
                np.clip(gt["d"], -0.5, 0.5) * 2.0,
                np.clip(gt["phi"], -1.5, 1.5),
                min(2.0, blk_fwd) / 2.0,
                np.clip(gt["obs_angle"], -math.pi, math.pi) / math.pi,
                min(2.0, gt["stop_dist"]) / 2.0,
                max(float(gt["stop_visible"]), has_blk),
            ],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float, bool, Dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        v = float(np.clip(action[0], self.env_cfg["v_min"], self.env_cfg["v_max"]))
        omega = float(np.clip(action[1], self.env_cfg["omega_min"], self.env_cfg["omega_max"]))

        # Slew-rate limit on action changes to eliminate high-frequency bang-bang oscillation
        if self.episode_steps > 0:
            v = float(np.clip(v, float(self.prev_action[0]) - self.max_delta_v, float(self.prev_action[0]) + self.max_delta_v))
            omega = float(
                np.clip(omega, float(self.prev_action[1]) - self.max_delta_omega, float(self.prev_action[1]) + self.max_delta_omega)
            )

        # Dead-stop snap ONLY when inside an active red stop zone (prevents freezing during obstacle passing!)
        if self._was_in_stop_zone and self.stop_cooldown == 0 and v <= self.stop_speed_thresh:
            v = 0.0
            omega = 0.0

        clipped_act = np.array([v, omega], dtype=np.float32)

        self._update_dynamic_obstacles()
        if self.mock:
            env_act = clipped_act
        else:
            # Map normalized [0,1] / [-1,1] policy actions to gym-duckietown (daffy) physical units (m/s, rad/s)
            env_act = np.array([v * self.max_v_phys, omega * self.max_omega_phys], dtype=np.float32)
        rgb, _raw_rew, raw_done, raw_info = self.base_env.step(env_act)
        self.episode_steps += 1

        if self.driving_view is not None:
            rgb = self.driving_view(rgb)
        gt = self._extract_gt_state(rgb, raw_info)

        # --- Stop-line state machine (dense braking shaping prevents slow-rolling through red lines) ---
        if self.stop_cooldown > 0:
            self.stop_cooldown -= 1
            if self.stop_cooldown == 0:
                self.stop_completed_flag = 0.0

        stop_reward = 0.0
        stop_move_cost = 0.0
        run_stop_line = False
        active_stop_zone = gt["in_stop_zone"] and (self.stop_cooldown == 0)

        if active_stop_zone:
            self.stop_zone_frames += 1
            if v == 0.0 and omega == 0.0:
                self.stop_timer += 1
                stop_reward += float(self.rew_cfg["stop_hold_step_bonus"])
                if self.stop_timer >= self.stop_hold_steps:
                    stop_reward += float(self.rew_cfg["stop_complete_bonus"])
                    self.stop_completed_flag = 1.0
                    self.stop_cooldown = self.stop_cooldown_steps
                    self.stop_timer = 0
                    self.stop_zone_frames = 0
            else:
                self.stop_timer = 0
                # Strong dense braking shaping; allow 3 frames of smooth slew-rate deceleration before charging cost
                stop_reward -= float(self.rew_cfg.get("stop_move_penalty", 2.5)) * v
                if self.stop_zone_frames > 3:
                    stop_move_cost = float(np.clip(v / 0.18, 0.0, 1.0))
        else:
            if self._was_in_stop_zone and self.stop_cooldown == 0 and self.stop_timer < self.stop_hold_steps:
                # Exited stop zone without completing required 2-second hold
                run_stop_line = True
            self.stop_timer = 0
            self.stop_zone_frames = 0

        self._was_in_stop_zone = active_stop_zone

        # --- Decoupled task reward (supports smooth left-lane passing when an obstacle blocks ahead) ---
        smooth_pen = (
            float(self.rew_cfg["w_smooth_v"]) * (v - float(self.prev_action[0])) ** 2
            + float(self.rew_cfg["w_smooth_omega"]) * (omega - float(self.prev_action[1])) ** 2
        )
        # Continuous raised-cosine S-curve overtake blend alpha in [0, 1]:
        # Targets d=-0.19m (15cm safe margin to left white curb!) with prompt merge-back before next corner.
        passing_obs = (self.stage >= 2) and bool(gt.get("has_blocking_obs", False))
        pass_alpha = compute_overtake_blend(float(gt.get("block_fwd", 5.0)), passing_obs)
        d_target = -0.03 - 0.16 * pass_alpha
        w_lat_eff = float(self.rew_cfg["w_lat"]) * (1.5 + 1.5 * pass_alpha)

        if active_stop_zone:
            speed_term = 0.0
        elif passing_obs:
            # Smooth controlled overtaking speed (v ~ 0.56-0.66): brisk flow yet agile enough to merge back cleanly!
            speed_term = float(self.rew_cfg["w_speed"]) * (min(v, 0.66) - 0.8 * max(0.0, v - 0.72)) * max(-0.5, math.cos(gt["phi"]))
        else:
            speed_term = float(self.rew_cfg["w_speed"]) * v * max(-0.5, math.cos(gt["phi"]))
        # Explicitly penalize standing still outside a red stop zone so the car never freezes in place
        stall_pen = 0.5 if (not active_stop_zone and v < 0.15) else 0.0
        # Treat simulator out-of-bounds termination (wheel on grass) strictly as off_road!
        sim_out_of_road = bool(raw_done and (not gt["collision"]) and (self.episode_steps < self.max_steps))
        is_off_road = bool(gt["off_road"] or sim_out_of_road)

        reward = (
            speed_term
            - stall_pen
            - w_lat_eff * abs(gt["d"] - d_target)
            - float(self.rew_cfg["w_head"]) * abs(gt["phi"])
            - smooth_pen
            + stop_reward
        )
        if gt["wrong_way"] or is_off_road or gt["collision"]:
            reward -= 10.0

        # --- Decoupled safety cost in [0, 1] ---
        prox_cost = float(np.clip((self.safe_obs_dist - gt["obs_dist"]) / max(1e-4, self.safe_obs_dist), 0.0, 1.0))

        # Control Barrier Function (CBF) Lookahead White-Curb Safety Wall:
        # Predict lateral position 0.40s ahead using heading & speed:
        #   In daffy, positive phi points right and increases d -> d_pred = d + 0.40 * v_phys * sin(phi).
        # This fires BEFORE the car overshoots either white curb, forcing timely counter-steering!
        v_phys_now = v * self.max_v_phys
        d_pred = float(gt["d"]) + 0.40 * v_phys_now * math.sin(float(gt["phi"]))
        d_eff_right = max(float(gt["d"]), d_pred)
        d_eff_left = min(float(gt["d"]), d_pred)
        curb_right_cost = float(np.clip((d_eff_right - 0.04) / 0.06, 0.0, 1.0))
        curb_left_cost = float(np.clip((-0.22 - d_eff_left) / 0.07, 0.0, 1.0))
        curb_cost = max(curb_right_cost, curb_left_cost)

        # Yaw-Invariant Road-Frame Forward Collision Corridor Risk (0.95m ahead!):
        # ONLY shifting into the legal LEFT passing lane (d <= -0.18m, strictly inside asphalt road!) clears corridor risk!
        blk_fwd = float(gt.get("block_fwd", 5.0))
        if passing_obs and (-0.22 < blk_fwd < 0.95):
            fwd_factor = float(np.clip((0.95 - blk_fwd) / 0.75, 0.0, 1.0))
            road_lat_factor = float(np.clip((gt["d"] + 0.18) / 0.18, 0.0, 1.0))
            corridor_cost = road_lat_factor * fwd_factor
        else:
            corridor_cost = 0.0
        cost = max(
            1.0 if gt["collision"] else 0.0,
            1.0 if is_off_road else 0.0,
            1.0 if gt["wrong_way"] else 0.0,
            1.0 if run_stop_line else 0.0,
            stop_move_cost,
            curb_cost,
            prox_cost if self.stage >= 2 else 0.0,
            corridor_cost,
        )

        # Terminate immediately on U-turn / wrong-way, off-road, or collision
        done = bool(raw_done or is_off_road or gt["wrong_way"] or gt["collision"] or (self.episode_steps >= self.max_steps))

        self.prev_action = clipped_act
        self._frames.append(self._frame_to_chw(rgb))
        img, vec = self._build_obs()
        aux_gt = self._pack_aux_gt(gt)

        # Track exact world-frame distance & angular winding laps around loop centroid (laps >= 1.00 = full 360 deg lap!)
        if not self.mock:
            cur_xz = np.array([float(self.base_env.cur_pos[0]), float(self.base_env.cur_pos[2])], dtype=np.float64)
            step_dist = float(np.linalg.norm(cur_xz - self._prev_xz)) if self._prev_xz is not None else 0.0
            self._prev_xz = cur_xz
            self.dist_traveled += min(step_dist, 0.25)
            if self._loop_center is not None and self._prev_theta is not None:
                cur_th = math.atan2(cur_xz[1] - self._loop_center[1], cur_xz[0] - self._loop_center[0])
                d_th = math.atan2(math.sin(cur_th - self._prev_theta), math.cos(cur_th - self._prev_theta))
                self.cum_theta += d_th
                self._prev_theta = cur_th
        else:
            self.dist_traveled += float(v * self.max_v_phys * self.dt)
            self.cum_theta += float(v * self.max_v_phys * self.dt) * (2.0 * math.pi / 9.5)

        laps = abs(self.cum_theta) / (2.0 * math.pi)
        info = {
            "aux_gt": aux_gt,
            "gt": gt,
            "rgb": rgb,
            "dist_traveled": self.dist_traveled,
            "laps": laps,
            "collision": gt["collision"],
            "off_road": is_off_road or gt["wrong_way"],
            "invalid_pose": sim_out_of_road,
            "wrong_way": gt["wrong_way"],
            "run_stop_line": run_stop_line,
            "stop_completed": self.stop_completed_flag > 0.5,
        }
        return img, vec, float(reward), float(cost), done, info

    def close(self) -> None:
        if self._map_envs:
            for e in self._map_envs.values():
                try:
                    e.close()
                except Exception:
                    pass
            self._map_envs.clear()
        else:
            self.base_env.close()


def compute_overtake_blend(block_fwd: float, has_blocking_obs: bool) -> float:
    """Smooth raised-cosine S-curve blend alpha in [0, 1] with prompt merge-back before next corner."""
    if not has_blocking_obs:
        return 0.0
    if block_fwd > 0.65:
        # Smooth approach ramp from 1.35m -> 0.65m
        s = float(np.clip((1.35 - block_fwd) / 0.70, 0.0, 1.0))
        return 0.5 * (1.0 - math.cos(math.pi * s))
    if block_fwd >= -0.06:
        return 1.0
    # Prompt smooth merge-back ramp from -0.06m -> -0.24m so ego finishes merging BEFORE next corner!
    s = float(np.clip((block_fwd + 0.24) / 0.18, 0.0, 1.0))
    return 0.5 * (1.0 - math.cos(math.pi * s))


class PIDWarmstartPolicy:
    """Smooth S-curve overtaking PID with blind-corner exit speed control & integral trim rejection."""

    def __init__(self, kp_d: float = 4.0, kp_phi: float = 1.25, ki_d: float = 0.65, base_v: float = 0.70) -> None:
        self.kp_d = kp_d
        self.kp_phi = kp_phi
        self.ki_d = ki_d
        self.base_v = base_v
        self._d_int = 0.0

    def reset_state(self) -> None:
        self._d_int = 0.0

    def act(self, gt: Dict[str, Any], vec: Optional[np.ndarray] = None, noise_std: float = 0.0) -> np.ndarray:
        # Continuous raised-cosine lane-change profile: d=-0.19m leaves 15cm margin to left white curb!
        has_blk = bool(gt.get("has_blocking_obs", False))
        alpha = compute_overtake_blend(float(gt.get("block_fwd", 5.0)), has_blk)
        d_target = -0.03 - 0.16 * alpha
        v = self.base_v - 0.10 * alpha

        # Integral term automatically cancels steady-state motor trim (+/-0.08) so teacher stays dead-center!
        d_err = float(gt["d"]) - d_target
        self._d_int = float(np.clip(self._d_int * 0.96 + d_err * (1.0 / 15.0), -0.35, 0.35))

        # Verified on gym-duckietown (daffy): +omega corrects +d and +phi errors
        omega = self.kp_d * d_err + self.kp_phi * float(gt["phi"]) + self.ki_d * self._d_int
        omega = float(np.clip(omega, -0.88, 0.88))
        # Controlled blind-corner exit speed: eases to ~0.42 in sharp 90-deg turns -> +55% visual reaction time on corner-exit obstacles!
        v = v * max(0.50, 1.0 - 0.45 * abs(omega))

        # Temporal low-pass anchor against previous action for silky low-jerk expert targets
        if vec is not None and not gt["in_stop_zone"]:
            prev_v, prev_w = float(vec[0]), float(vec[1])
            if prev_v > 0.05:
                v = 0.72 * v + 0.28 * prev_v
                omega = 0.72 * omega + 0.28 * prev_w

        # Crisp stop-line full brake: hold v=0.0 until stop_completed_flag == 1
        stop_done = (vec is not None and float(vec[3]) > 0.5)
        if gt["in_stop_zone"] and not stop_done:
            v = 0.0
            omega = 0.0

        act = np.array([v, omega], dtype=np.float32)
        if noise_std > 0.0 and not (gt["in_stop_zone"] and not stop_done):
            act += np.random.normal(0.0, noise_std, size=2).astype(np.float32)

        act[0] = float(np.clip(act[0], 0.0, 1.0))
        act[1] = float(np.clip(act[1], -1.0, 1.0))
        return act


def make_duckietown_env(cfg: Dict[str, Any], mock: bool = False) -> DuckietownRiskEnv:
    return DuckietownRiskEnv(cfg=cfg, mock=mock)

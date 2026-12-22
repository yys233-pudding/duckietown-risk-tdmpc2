"""Offline diagnostic. Never imported by the driver."""

import math
import numpy as np
from perception.route_stop import stop_range


def crossings(poses, boards):
    """Directed sign-plane crossings, with a loose lane and heading tolerance."""
    passed = []
    for i, b in enumerate(boards):
        fwd = -np.array([np.sin(b[2]), np.cos(b[2])])
        right = np.array([-fwd[1], fwd[0]])
        dz = (b[:2] - poses[:, :2]) @ fwd
        dx = (b[:2] - poses[:, :2]) @ right
        alignment = np.cos(poses[:, 2]) * fwd[0] - np.sin(poses[:, 2]) * fwd[1]
        steps = np.flatnonzero(
            (dz[:-1] >= 0)
            & (dz[1:] < 0)
            & (np.abs(dx[1:] - 0.175) < 0.29)
            & (alignment[1:] > 0.5)
        )
        passed.extend((step + 1, i) for step in steps)
    return sorted(passed)


def locate(frame, boards):
    """Associate the detected image center and range with one physical board."""
    x, z, angle = frame["ego"]
    forward = np.array([math.cos(angle), -math.sin(angle)])
    right = np.array([-forward[1], forward[0]])
    u, v, d, _ = frame["stop"][0]
    cx = 720 if frame["source"] == "side" else 240
    pitch = math.radians(19.15)
    dx, dy = (u - cx) / 312.77, (v - 240) / 312.77
    depth = d / math.sqrt(1 + dx * dx + dy * dy)
    dz = math.cos(pitch) - dy * math.sin(pitch)
    point = [x, z] + (0.066 + depth * dz) * forward + depth * dx * right
    nearby = np.flatnonzero(np.linalg.norm(boards[:, :2] - point, axis=1) < 0.12)
    return int(nearby[0]) if len(nearby) == 1 else None


def audit_route(ep, events):
    frames = ep["frames"]
    poses = np.array([f["ego"] for f in frames])
    boards = np.array(frames[0]["boards"])
    if [f["step"] + 1 for f in frames if f["red_violation"]] != ep["violation_steps"]:
        raise ValueError("Red line violation mismatch")
    red = [int(f["red_done"]) for f in frames]
    if sum(np.diff([0] + red) > 0) != ep["red_stops2s"]:
        raise ValueError("Red line count mismatch")
    end = frames[-1]
    if bool(end["hold"] or (end["red_zone"] and not end["red_done"])) != ep["pending"]:
        raise ValueError("Unfinished stop mismatch")
    for f in frames:
        if f.get("choice") in ("approach", "stop"):
            x, _, turn = f["pose"]
            dist = f["stop"][0][2]
            # Allow for quantization of archived poses and distances.
            ranges = [
                stop_range(x + dx, turn + dt)
                for dx in (-0.00006, 0.00006)
                for dt in (-0.00006, 0.00006)
            ]
            if f["choice"] == "approach" and dist + 0.00051 < min(ranges):
                raise ValueError("Delayed STOP decision")
            if f["choice"] == "stop" and dist - 0.00051 > max(ranges):
                raise ValueError("Early STOP decision")
        if f["mode"] == "STOP_2S" and any(f["executed"][:2]):
            raise ValueError("Moving during mandatory hold")
    distance = np.r_[
        0.0, np.cumsum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1))
    ]
    passes = crossings(poses, boards)
    pending = {}
    for event in events:
        k = event["step"]
        board = locate(frames[event["evidence_step"]], boards)
        event.update(board=board, crossing=None, status="unresolved")
        if board is None or event["projected_dist_m"] is None:
            continue
        # Do not credit a stop for passing a board on the next lap.
        following = next(
            (
                t
                for t, i in passes
                if i == board and t > k and distance[t] - distance[k] <= 1.6
            ),
            None,
        )
        if following is None:
            event["status"] = (
                "censored" if distance[-1] - distance[k] < 1.6 else "diverged"
            )
        else:
            key = (following, board)
            event.update(
                crossing=int(following),
                status="repeat" if key in pending else "aligned",
            )
            pending[key] = event
    uncovered = [
        t
        for t, i in passes
        if not any(
            e["frames"] == 30
            and e["step"] + 30 <= t
            and e["crossing"] == t
            and e["board"] == i
            for e in events
        )
    ]
    return dict(
        crossings=len(passes),
        covered=len(passes) - len(uncovered),
        early_crossings=sum(distance[t] < 0.95 for t, i in passes),
        early_misses=sum(distance[t] < 0.95 for t in uncovered),
        **{
            k: sum(e["status"] == k for e in events)
            for k in ("aligned", "repeat", "diverged", "censored", "unresolved")
        },
    )

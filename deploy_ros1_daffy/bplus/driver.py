"""B+ ROS1 runner. Camera-only by default. Never auto-select autonomous mode."""

import argparse
import json
import threading
import time

import cv2
import numpy as np
import torch

from controller import Controller, View, MAX_V, MAX_W

FRAME_LIMIT = 0.35
HEARTBEAT = 0.4
HZ = 15


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


class DriveGate:
    def __init__(self):
        self.manual_seen = False
        self.mode = ""
        self.held = -1.0
        self.command = (0.0, 0.0, -1.0)

    def update_mode(self, mode):
        if mode != self.mode:
            self.held = -1.0
            self.command = (0.0, 0.0, -1.0)
        self.mode = mode
        if mode == "NORMAL_JOYSTICK_CONTROL":
            self.manual_seen = True

    def button(self, buttons, now):
        if len(buttons) > 7 and buttons[7] and not buttons[6]:
            self.held = now
        else:
            self.held = -1.0
            self.command = (0.0, 0.0, -1.0)

    def enabled(self, now):
        return (
            self.manual_seen
            and self.mode == "LANE_FOLLOWING"
            and 0 <= now - self.held < HEARTBEAT
        )

    def output(self, now):
        v, w, t = self.command
        if (
            not self.enabled(now)
            or not 0 <= now - t < FRAME_LIMIT
            or not (0 <= v <= MAX_V and abs(w) <= MAX_W)
        ):
            return 0.0, 0.0
        return v, w


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive", action="store_true")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--weights", default="weights/joint/B_31.pt")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    import rospy
    from sensor_msgs.msg import CameraInfo, CompressedImage, Joy
    from duckietown_msgs.msg import Twist2DStamped, FSMState

    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    ctrl = Controller(args.weights)
    rospy.init_node(
        "bplus_route_drive" if args.drive else "bplus_camera_check", anonymous=True
    )
    ns = "/duck1/"
    cam = ns + "camera_node/"
    c = rospy.wait_for_message(cam + "camera_info", CameraInfo, timeout=12)
    view = View(c.width, c.height, c.K, c.D, c.distortion_model)
    emit(
        model=ctrl.key,
        sha256=ctrl.sha,
        camera=view.coverage,
        backend=ctrl.center.backend,
        drive=args.drive,
    )
    latest = [None]

    def receive(m):
        age = (rospy.Time.now() - m.header.stamp).to_sec()
        if 0 <= age < FRAME_LIMIT:
            latest[0] = (time.monotonic() - age, m)

    image_sub = rospy.Subscriber(
        cam + "image/compressed",
        CompressedImage,
        receive,
        queue_size=1,
        buff_size=2**22,
    )
    gate = DriveGate()
    lock = threading.Lock()
    finished = threading.Event()
    pub = None
    if args.drive:

        def mode(m):
            with lock:
                gate.update_mode(m.state)

        def joy(m):
            with lock:
                age = (rospy.Time.now() - m.header.stamp).to_sec()
                gate.button(
                    m.buttons if 0 <= age < HEARTBEAT else [], time.monotonic() - age
                )

        mode_sub = rospy.Subscriber(ns + "fsm_node/mode", FSMState, mode, queue_size=1)
        joy_sub = rospy.Subscriber(ns + "joy", Joy, joy, queue_size=1)
        pub = rospy.Publisher(
            ns + "lane_controller_node/car_cmd", Twist2DStamped, queue_size=1
        )

        def publish(v, w):
            msg = Twist2DStamped()
            msg.header.stamp = rospy.Time.now()
            msg.v = v
            msg.omega = w
            pub.publish(msg)

        def watch():
            while not finished.wait(0.04) and not rospy.is_shutdown():
                with lock:
                    publish(*gate.output(time.monotonic()))

        def stop():
            finished.set()
            with lock:
                gate.command = (0.0, 0.0, -1.0)
                publish(0.0, 0.0)

        rospy.on_shutdown(stop)
        watchdog = threading.Thread(target=watch, daemon=True)
        watchdog.start()

    last = None
    count = 0
    start = time.monotonic()
    work = []
    dropped = 0
    active = False
    try:
        while not rospy.is_shutdown() and (args.drive or count < args.frames):
            t = time.monotonic()
            frame = latest[0]
            if not args.drive and t - start > max(25.0, args.frames * 0.8):
                raise RuntimeError("Not enough fresh images")
            if args.drive:
                with lock:
                    ready = gate.enabled(t)
                if not ready:
                    if active:
                        ctrl.reset()
                        last = None
                        active = False
                    time.sleep(0.025)
                    continue
                active = True
            if frame is None or frame is last or t - frame[0] >= FRAME_LIMIT:
                time.sleep(0.005)
                continue
            dt = 1 / HZ if last is None else frame[0] - last[0]
            if dt <= 0 or dt > FRAME_LIMIT:
                ctrl.reset()
                dt = 1 / HZ
            last = frame
            raw = cv2.imdecode(np.frombuffer(frame[1].data, np.uint8), cv2.IMREAD_COLOR)
            rgb = view.apply(raw, ctrl.step % 3 == 0)
            v, w, info = ctrl.control(rgb, dt)
            elapsed = time.monotonic() - t
            if time.monotonic() - frame[0] >= FRAME_LIMIT:
                dropped += 1
                ctrl.reset()
                if dropped > 8 and count == 0:
                    raise RuntimeError("Frame processing too slow")
                continue
            if args.drive:
                with lock:
                    if gate.enabled(time.monotonic()):
                        gate.command = (v, w, frame[0])
            count += 1
            if count == 1 or count % 15 == 0:
                emit(
                    frame=count,
                    compute_ms=round(elapsed * 1000, 2),
                    proposed_v=round(v, 4),
                    proposed_w=round(w, 4),
                    **info
                )
            if not args.drive:
                work.append(elapsed * 1000)
            time.sleep(max(0, 1 / HZ - (time.monotonic() - t)))
    finally:
        if pub is not None and not rospy.is_shutdown():
            stop()
            time.sleep(0.1)
    if not args.drive:
        if count != args.frames:
            raise RuntimeError("Camera check interrupted")
        emit(
            check="PASS",
            frames=count,
            dropped=dropped,
            command_publisher=False,
            p50_ms=round(float(np.median(work)), 2),
            p95_ms=round(float(np.percentile(work, 95)), 2),
            hz=round(count / (time.monotonic() - start), 2),
        )


if __name__ == "__main__":
    main()

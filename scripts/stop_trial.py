"""Record poses after action selection, separately from visual control."""

import math
from scripts.bplus_camera import WideAudit
from perception.route_stop import RouteStop


class StopTrial(WideAudit):
    def __init__(self, *args, active=True):
        super().__init__(*args)
        self.active = active

    def reset(self, seed):
        super().reset(seed)
        self.control = RouteStop() if self.active else None

    def log(self, sim, rgb, dets, dec, arbiter, act, step):
        super().log(sim, rgb, dets, dec, arbiter, act, step)
        row = self.records[-1]
        if self.control is not None:
            row.update(self.control.info)
        row.update(
            ego=[round(float(x), 5) for x in (*sim.cur_pos[[0, 2]], sim.cur_angle)]
        )
        if step == 0:
            row["boards"] = [
                [float(x) for x in (*obj.pos[[0, 2]], obj.angle - math.radians(8))]
                for obj in sim.objects
                if getattr(obj, "sign_type", None) == "stop"
            ]

    def after_step(self, vec, info):
        self.records[-1].update(
            red_zone=bool(info["gt"]["in_stop_zone"]),
            red_done=bool(info["stop_completed"]),
            red_violation=bool(info["run_stop_line"]),
            executed=[round(float(x), 5) for x in vec],
        )

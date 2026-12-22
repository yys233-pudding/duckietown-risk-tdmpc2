"""Single wide camera and an independent projection audit for the side detections."""

from perception.side_stop import SideStop
from scripts.sign_trials import Audit, projected_tag


class WideAudit(Audit):
    camera_width = SideStop.width

    def driving_view(self, rgb):
        if rgb.shape != (480, self.camera_width, 3):
            raise ValueError(rgb.shape)
        self.full = rgb
        return rgb[:, SideStop.margin : -SideStop.margin]

    def configure(self, detector):
        self.side = SideStop()
        return super().configure(detector)

    def reset(self, seed):
        self.side.reset()
        super().reset(seed)

    def sense(self, sim, frame, dets, step):
        self.native = list(dets)
        self.sampled = False
        self.recovery.retry = []
        self.recovery.extra = []
        result = self.side.supplement(self.full, dets, step)
        self.recovery.source = (
            "native" if any(d.label == "stop" for d in dets) else "none"
        )
        if self.side.accepted:
            self.recovery.source = "side"
        return result

    def log(self, sim, rgb, dets, dec, arbiter, act, step):
        super().log(sim, rgb, dets, dec, arbiter, act, step)
        projections = [
            projected_tag(sim, obj, self.camera_width, 480)
            for obj in sim.objects
            if getattr(obj, "sign_type", None) == "stop"
        ]
        rec = self.records[-1]
        rec.update(
            wide_vis=[v for v in projections if v],
            sampled=step % 3 == 0 and not rec["native"],
            wide=bool(self.side.raw),
        )
        if self.capture and self.side.accepted and rec["hold"] == 1:
            import cv2

            cv2.imwrite(str(self.frames / f"full_{step}.png"), self.full[:, :, ::-1])

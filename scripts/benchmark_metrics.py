"""Operational metrics for the fixed, static ObsTag layouts."""
import numpy as np


def passes(stage, laps, collision, off, violation, red, tag, overtakes, pending):
    return bool(laps >= 1 and not (collision or off or violation or pending)
                and overtakes >= 1 and tag >= 1 and (stage != 3 or red >= 1))


class PassCounter:
    """Track a forward crossing of each obstacle in its lane coordinate frame."""
    def __init__(self, objects):
        self.objects = [obj for obj in objects if hasattr(obj, "_fwd_unit_2d")]
        self.armed = set()
        self.count = 0

    def update(self, pos, angle, collision):
        heading = np.array([np.cos(angle), -np.sin(angle)])
        for i, obj in enumerate(self.objects):
            direction = obj._fwd_unit_2d
            delta = (np.asarray(obj.pos) - pos)[[0, 2]]
            longitudinal = delta @ direction
            lateral = delta @ np.array([-direction[1], direction[0]])
            if collision or heading @ direction < .35 or abs(lateral) > .52 or longitudinal > 1.35:
                self.armed.discard(i)
            elif longitudinal >= .15 and abs(lateral) < .45:
                self.armed.add(i)
            elif longitudinal <= -.15 and i in self.armed:
                self.armed.remove(i)
                self.count += 1
        return self.count

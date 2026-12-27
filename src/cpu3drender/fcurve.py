"""Keyframe curves evaluated like Blender's default (auto-clamped Bezier)."""
from bisect import bisect_right


class KeyframePoint:
    def __init__(self, frame, value, interpolation="BEZIER"):
        self.co = (float(frame), float(value))
        self.interpolation = interpolation


class FCurve:
    def __init__(self, data_path, array_index=0):
        self.data_path = data_path
        self.array_index = array_index
        self.keyframe_points = []

    def insert(self, frame, value):
        frame = float(frame)
        for kp in self.keyframe_points:
            if kp.co[0] == frame:
                kp.co = (frame, float(value))
                return
        self.keyframe_points.append(KeyframePoint(frame, value))
        self.keyframe_points.sort(key=lambda k: k.co[0])

    def _slope(self, xs, ys, i):
        # Auto-clamped handles: flat at extremes, average slope elsewhere.
        if i == 0 or i == len(xs) - 1:
            return 0.0
        da, db = ys[i] - ys[i - 1], ys[i + 1] - ys[i]
        if da * db <= 0.0:
            return 0.0
        return 0.5 * (da / (xs[i] - xs[i - 1]) + db / (xs[i + 1] - xs[i]))

    def evaluate(self, frame):
        ks = self.keyframe_points
        if not ks:
            return 0.0
        xs = [k.co[0] for k in ks]
        ys = [k.co[1] for k in ks]
        if frame <= xs[0]:
            return ys[0]
        if frame >= xs[-1]:
            return ys[-1]
        i = bisect_right(xs, frame) - 1
        x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
        t = (frame - x0) / (x1 - x0)
        mode = ks[i].interpolation
        if mode == "CONSTANT":
            return y0
        if mode == "LINEAR":
            return y0 + (y1 - y0) * t
        dx3 = (x1 - x0) / 3.0
        c1 = y0 + self._slope(xs, ys, i) * dx3
        c2 = y1 - self._slope(xs, ys, i + 1) * dx3
        u = 1.0 - t
        return u ** 3 * y0 + 3 * u * u * t * c1 + 3 * u * t * t * c2 + t ** 3 * y1

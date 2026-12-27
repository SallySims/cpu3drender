"""Minimal stand-in for Blender's `mathutils` (Vector, Euler, Quaternion, Matrix)."""
import math

import numpy as np

_AXES = {"X": 0, "Y": 1, "Z": 2}


def _parse_axis(name: str):
    return _AXES[name[-1]], (-1.0 if name.startswith("-") else 1.0)


def rot_from_euler(a) -> np.ndarray:
    """XYZ Euler -> 3x3 rotation (R = Rz @ Ry @ Rx, as in Blender)."""
    cx, cy, cz = (math.cos(v) for v in a)
    sx, sy, sz = (math.sin(v) for v in a)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def euler_from_rot(R) -> np.ndarray:
    y = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(R[2, 0]) < 1.0 - 1e-9:
        return np.array([math.atan2(R[2, 1], R[2, 2]), y, math.atan2(R[1, 0], R[0, 0])])
    return np.array([math.atan2(-R[1, 2], R[1, 1]), y, 0.0])


def rot_from_quat(q) -> np.ndarray:
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_from_rot(R) -> np.ndarray:
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def _arr(o):
    return o._a if isinstance(o, Vector) else np.asarray(o, np.float64)


def _rot_between(a, b, fallback):
    """Shortest-arc rotation matrix taking unit vector a to unit vector b."""
    axis = np.cross(a, b)
    s, c = np.linalg.norm(axis), float(np.dot(a, b))
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        axis, s, c = fallback / np.linalg.norm(fallback), 1.0, -1.0
        axis = axis * 1.0
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + 2 * (K @ K)
    axis = axis / s
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


class Vector:
    __slots__ = ("_a",)

    def __init__(self, seq=(0.0, 0.0, 0.0)):
        self._a = np.array(seq._a if isinstance(seq, Vector) else list(seq), np.float64)

    x = property(lambda s: float(s._a[0]), lambda s, v: s._a.__setitem__(0, v))
    y = property(lambda s: float(s._a[1]), lambda s, v: s._a.__setitem__(1, v))
    z = property(lambda s: float(s._a[2]), lambda s, v: s._a.__setitem__(2, v))
    length = property(lambda s: float(np.linalg.norm(s._a)))
    length_squared = property(lambda s: float(s._a @ s._a))

    def __len__(self): return len(self._a)
    def __iter__(self): return iter(float(v) for v in self._a)
    def __getitem__(self, i): return float(self._a[i]) if isinstance(i, int) else [float(v) for v in self._a[i]]
    def __setitem__(self, i, v): self._a[i] = v
    def __array__(self, dtype=None, copy=None): return self._a if dtype is None else self._a.astype(dtype)
    def __add__(self, o): return Vector(self._a + _arr(o))
    __radd__ = __add__
    def __sub__(self, o): return Vector(self._a - _arr(o))
    def __rsub__(self, o): return Vector(_arr(o) - self._a)
    def __neg__(self): return Vector(-self._a)
    def __truediv__(self, s): return Vector(self._a / s)
    def __mul__(self, o):
        return float(self._a @ o._a) if isinstance(o, Vector) else Vector(self._a * o)
    __rmul__ = __mul__
    def __repr__(self): return "Vector((%s))" % ", ".join("%.4f" % v for v in self._a)

    def copy(self): return Vector(self)
    def dot(self, o): return float(self._a @ _arr(o))
    def cross(self, o): return Vector(np.cross(self._a, _arr(o)))
    def normalized(self):
        n = np.linalg.norm(self._a)
        return Vector(self._a / n if n > 0 else self._a)
    def normalize(self):
        n = np.linalg.norm(self._a)
        if n > 0:
            self._a /= n
    def to_tuple(self): return tuple(float(v) for v in self._a)

    def to_track_quat(self, track="Y", up="Z"):
        """Quaternion pointing local `track` axis along this vector, `up` axis toward world +Z."""
        t = self.normalized()._a
        if not np.any(t):
            return Quaternion()
        ia, sa = _parse_axis(track)
        iu, su = _parse_axis(up)
        e_track, e_up = np.zeros(3), np.zeros(3)
        e_track[ia], e_up[iu] = sa, su
        u1 = _rot_between(e_track, t, e_up) @ e_up
        world_z = np.array([0.0, 0.0, 1.0])
        u = world_z - np.dot(world_z, t) * t
        u = u1 if np.linalg.norm(u) < 1e-6 else u / np.linalg.norm(u)
        R = np.zeros((3, 3))
        iw = 3 - ia - iu
        R[:, ia], R[:, iu] = sa * t, su * u
        c = np.cross(R[:, ia], R[:, iu])
        R[:, iw] = c if (ia, iu, iw) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)) else -c
        return Quaternion(quat_from_rot(R))


class Euler:
    def __init__(self, angles=(0.0, 0.0, 0.0), order="XYZ"):
        self._a = np.array(list(angles), np.float64)
        self.order = order

    x = property(lambda s: float(s._a[0]), lambda s, v: s._a.__setitem__(0, v))
    y = property(lambda s: float(s._a[1]), lambda s, v: s._a.__setitem__(1, v))
    z = property(lambda s: float(s._a[2]), lambda s, v: s._a.__setitem__(2, v))
    def __len__(self): return 3
    def __iter__(self): return iter(float(v) for v in self._a)
    def __getitem__(self, i): return float(self._a[i])
    def __setitem__(self, i, v): self._a[i] = v
    def __repr__(self): return "Euler((%s), 'XYZ')" % ", ".join("%.4f" % v for v in self._a)
    def copy(self): return Euler(self._a, self.order)
    def to_matrix(self): return Matrix(rot_from_euler(self._a))
    def to_quaternion(self): return Quaternion(quat_from_rot(rot_from_euler(self._a)))


class Quaternion:
    def __init__(self, wxyz=(1.0, 0.0, 0.0, 0.0)):
        self._a = np.array(list(wxyz), np.float64)

    w = property(lambda s: float(s._a[0]), lambda s, v: s._a.__setitem__(0, v))
    x = property(lambda s: float(s._a[1]), lambda s, v: s._a.__setitem__(1, v))
    y = property(lambda s: float(s._a[2]), lambda s, v: s._a.__setitem__(2, v))
    z = property(lambda s: float(s._a[3]), lambda s, v: s._a.__setitem__(3, v))
    def __len__(self): return 4
    def __iter__(self): return iter(float(v) for v in self._a)
    def __getitem__(self, i): return float(self._a[i])
    def __setitem__(self, i, v): self._a[i] = v
    def __repr__(self): return "Quaternion((%s))" % ", ".join("%.4f" % v for v in self._a)
    def copy(self): return Quaternion(self._a)
    def normalized(self): return Quaternion(self._a / np.linalg.norm(self._a))
    def to_matrix(self): return Matrix(rot_from_quat(self._a))
    def to_euler(self, order="XYZ", compat=None): return Euler(euler_from_rot(rot_from_quat(self._a)))


class Matrix:
    def __init__(self, rows=None):
        self._m = np.eye(4) if rows is None else np.array(rows, np.float64)

    def copy(self): return Matrix(self._m)
    def inverted(self): return Matrix(np.linalg.inv(self._m))
    def __matmul__(self, o):
        if isinstance(o, Matrix):
            return Matrix(self._m @ o._m)
        v = _arr(o)
        if self._m.shape[0] == 4 and len(v) == 3:
            return Vector(self._m[:3, :3] @ v + self._m[:3, 3])
        return Vector(self._m @ v)
    def to_translation(self): return Vector(self._m[:3, 3])
    translation = property(to_translation)
    def to_3x3(self): return Matrix(self._m[:3, :3])
    def to_euler(self, order="XYZ", compat=None): return Euler(euler_from_rot(self._m[:3, :3] / self._scale()))
    def to_quaternion(self): return Quaternion(quat_from_rot(self._m[:3, :3] / self._scale()))
    def to_scale(self): return Vector(self._scale())
    def _scale(self):
        s = np.linalg.norm(self._m[:3, :3], axis=0)
        if np.linalg.det(self._m[:3, :3]) < 0:
            s[0] = -s[0]
        return np.where(np.abs(s) < 1e-12, 1.0, s)
    def decompose(self): return self.to_translation(), self.to_quaternion(), self.to_scale()
    def __repr__(self): return "Matrix(%s)" % np.array2string(self._m, precision=4)

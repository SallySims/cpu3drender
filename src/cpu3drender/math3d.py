"""Small 4x4 matrix helpers (column-vector convention, OpenGL-style clip space)."""
from dataclasses import dataclass

import numpy as np


def perspective(fov_y_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / np.tan(np.radians(fov_y_deg) / 2.0)
    m = np.zeros((4, 4), np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    eye, target, up = (np.asarray(v, np.float32) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def rotation_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


def rotation_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    m = np.eye(4, dtype=np.float32)
    m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    return m


def camera_position(view_proj: np.ndarray) -> np.ndarray:
    """World position of a perspective camera, recovered from its view-projection matrix."""
    _, _, vt = np.linalg.svd(np.asarray(view_proj, np.float64)[[0, 1, 3], :])
    e = vt[-1]
    return (e[:3] / e[3]).astype(np.float32)


@dataclass
class Camera:
    view_proj: np.ndarray
    near: float
    position: np.ndarray = None            # world position (needed for highlights and fog)

    def __post_init__(self):
        if self.position is None:
            self.position = camera_position(self.view_proj)


def orthographic(half_size: float, near: float, far: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = m[1, 1] = 1.0 / half_size
    m[2, 2] = -2.0 / (far - near)
    m[2, 3] = -(far + near) / (far - near)
    return m


def fit_camera(radius: float, aspect: float, fov_deg: float = 45.0,
               elevation: float = 0.35) -> Camera:
    """Place a camera so a bounding sphere of `radius` at the origin fills the view.

    Near/far planes are fitted tightly around the sphere, which keeps float32
    depth precision good.
    """
    dist = radius / np.sin(np.radians(fov_deg) / 2.0) * 1.05
    eye = np.array([0.0, dist * np.sin(elevation), dist * np.cos(elevation)], np.float32)
    near = max(0.5 * (dist - radius), 1e-3)
    far = dist + radius * 1.1
    view = look_at(eye, (0.0, 0.0, 0.0))
    proj = perspective(fov_deg, aspect, near, far)
    return Camera(view_proj=(proj @ view).astype(np.float32), near=float(near), position=eye)

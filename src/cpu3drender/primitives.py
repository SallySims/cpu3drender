"""Blender-style primitives, generated in Blender's local space (Z up, right-handed).

All meshes are triangles with counter-clockwise winding seen from outside.
Triangle counts match Blender's: a UV sphere with S segments and R rings has
2*S*(R-1) triangles.
"""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=256)
def uv_sphere(segments: int = 32, rings: int = 16, radius: float = 1.0):
    S, R = int(segments), int(rings)
    theta = np.linspace(0.0, np.pi, R + 1)[1:-1]
    phi = np.arange(S) * (2.0 * np.pi / S)
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    ring = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    verts = np.concatenate([[[0, 0, 1.0]], ring.reshape(-1, 3), [[0, 0, -1.0]]]) * radius
    bot = len(verts) - 1
    rv = lambda r, s: 1 + r * S + (s % S)
    s = np.arange(S)
    faces = [np.stack([np.zeros(S, int), rv(0, s), rv(0, s + 1)], -1),
             np.stack([np.full(S, bot), rv(R - 2, s + 1), rv(R - 2, s)], -1)]
    if R > 2:
        r, ss = np.meshgrid(np.arange(R - 2), s, indexing="ij")
        a, b, c, d = rv(r, ss), rv(r, ss + 1), rv(r + 1, ss + 1), rv(r + 1, ss)
        faces.append(np.stack([a, d, c], -1).reshape(-1, 3))
        faces.append(np.stack([a, c, b], -1).reshape(-1, 3))
    return verts.astype(np.float32), np.concatenate(faces).astype(np.int32)


@lru_cache(maxsize=256)
def cone(vertices: int = 32, radius1: float = 1.0, radius2: float = 0.0, depth: float = 2.0):
    """Blender's cone/cylinder: base at -depth/2 (radius1), top at +depth/2 (radius2)."""
    n = int(vertices)
    ang = np.arange(n) * (2.0 * np.pi / n)
    c, s = np.cos(ang), np.sin(ang)
    h = depth / 2.0
    base = np.stack([radius1 * c, radius1 * s, np.full(n, -h)], -1)
    i, j = np.arange(n), (np.arange(n) + 1) % n
    verts, faces = [base], []
    if radius2 > 1e-9:
        verts.append(np.stack([radius2 * c, radius2 * s, np.full(n, h)], -1))
        faces += [np.stack([i, j, n + j], -1), np.stack([i, n + j, n + i], -1)]
        faces.append(np.stack([np.full(n - 2, n), n + np.arange(1, n - 1),
                               n + np.arange(2, n)], -1))                      # top cap
    else:
        verts.append(np.array([[0.0, 0.0, h]]))
        faces.append(np.stack([i, j, np.full(n, n)], -1))
    if radius1 > 1e-9:
        k = np.arange(1, n - 1)
        faces.append(np.stack([np.zeros(n - 2, int), k + 1, k], -1))           # base cap
    return (np.concatenate(verts).astype(np.float32),
            np.concatenate(faces).astype(np.int32))


def cylinder(vertices: int = 32, radius: float = 1.0, depth: float = 2.0):
    return cone(vertices, radius, radius, depth)


@lru_cache(maxsize=16)
def plane(size: float = 2.0):
    h = size / 2.0
    v = np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]], np.float32)
    return v, np.array([[0, 1, 2], [0, 2, 3]], np.int32)


@lru_cache(maxsize=16)
def cube(size: float = 2.0):
    h = size / 2.0
    v = np.array([[-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
                  [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]], np.float32)
    f = np.array([[4, 5, 6], [4, 6, 7], [1, 0, 3], [1, 3, 2], [5, 1, 2], [5, 2, 6],
                  [0, 4, 7], [0, 7, 3], [3, 7, 6], [3, 6, 2], [0, 1, 5], [0, 5, 4]], np.int32)
    return v, f


def bezier_auto_polyline(points, resolution: int = 12) -> np.ndarray:
    """Sample a Bezier spline whose handles are Blender 'AUTO' handles."""
    P = np.asarray(points, np.float64).reshape(-1, 3)
    n = len(P)
    if n < 2:
        return P
    h1, h2 = P.copy(), P.copy()
    for i in range(n):
        prev = 2 * P[0] - P[1] if i == 0 else P[i - 1]
        nxt = 2 * P[-1] - P[-2] if i == n - 1 else P[i + 1]
        da, db = P[i] - prev, nxt - P[i]
        la, lb = np.linalg.norm(da), np.linalg.norm(db)
        if la < 1e-12 or lb < 1e-12:
            continue
        tv = da / la + db / lb
        ln = np.linalg.norm(tv) * 2.5614
        if ln > 1e-12:
            h1[i], h2[i] = P[i] - tv * la / ln, P[i] + tv * lb / ln
    t = np.linspace(0.0, 1.0, int(resolution) + 1)[:, None]
    out = []
    for i in range(n - 1):
        p0, p1, p2, p3 = P[i], h2[i], h1[i + 1], P[i + 1]
        seg = ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3
        out.append(seg if i == n - 2 else seg[:-1])
    return np.concatenate(out)


def tube(points, radius: float, sides: int = 8):
    """Open tube along a polyline using parallel-transport frames."""
    P = np.asarray(points, np.float64).reshape(-1, 3)
    n = len(P)
    if n < 2 or radius <= 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    helper = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N = np.cross(helper, T[0])
    N /= np.linalg.norm(N)
    frames = np.empty((n, 3))
    for i in range(n):
        N = N - np.dot(N, T[i]) * T[i]
        N /= max(np.linalg.norm(N), 1e-12)
        frames[i] = N
    B = np.cross(T, frames)
    a = np.arange(sides) * (2.0 * np.pi / sides)
    rings = (P[:, None, :] + radius * (np.cos(a)[None, :, None] * frames[:, None, :]
                                       + np.sin(a)[None, :, None] * B[:, None, :]))
    i, k = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij")
    A = i * sides + k
    Bq = i * sides + (k + 1) % sides
    C = (i + 1) * sides + (k + 1) % sides
    D = (i + 1) * sides + k
    faces = np.concatenate([np.stack([A, Bq, C], -1).reshape(-1, 3),
                            np.stack([A, C, D], -1).reshape(-1, 3)])
    return rings.reshape(-1, 3).astype(np.float32), faces.astype(np.int32)


def auto_uv(kind: str, verts, faces) -> np.ndarray:
    """Texture coordinates per face CORNER, shape (M, 3, 2), so seams need no duplicated vertices."""
    v = np.asarray(verts, np.float64)
    tri = v[np.asarray(faces)]                                   # (M, 3, 3)
    M = len(tri)
    uv = np.zeros((M, 3, 2))

    def wrap_u(u):
        bad = (u.max(1) - u.min(1)) > 0.5
        return np.where(bad[:, None] & (u < 0.5), u + 1.0, u)

    if kind == "plane":
        lo, hi = v[:, :2].min(0), v[:, :2].max(0)
        uv = (tri[:, :, :2] - lo) / np.maximum(hi - lo, 1e-9)
    elif kind in ("sphere", "cone", "cylinder"):
        u = np.arctan2(tri[:, :, 1], tri[:, :, 0]) / (2 * np.pi) + 0.5
        on_axis = (tri[:, :, 0] ** 2 + tri[:, :, 1] ** 2) < 1e-10          # poles / cone tip
        for c in range(3):                                                  # their u = mean of the others
            others = [j for j in range(3) if j != c]
            mean_other = u[:, others].mean(1)
            u[:, c] = np.where(on_axis[:, c], mean_other, u[:, c])
        u = wrap_u(u)
        if kind == "sphere":
            r = np.linalg.norm(v, axis=1).max()
            vv = 1.0 - np.arccos(np.clip(tri[:, :, 2] / r, -1, 1)) / np.pi
        else:
            z0, z1 = v[:, 2].min(), v[:, 2].max()
            vv = (tri[:, :, 2] - z0) / max(z1 - z0, 1e-9)
            cap = np.ptp(tri[:, :, 2], axis=1) < 1e-9                       # flat caps: planar mapping
            rad = max(np.abs(v[:, :2]).max(), 1e-9)
            planar = tri[:, :, :2] / (2 * rad) + 0.5
            u = np.where(cap[:, None], planar[:, :, 0], u)
            vv = np.where(cap[:, None], planar[:, :, 1], vv)
        uv = np.stack([u, vv], axis=-1)
    elif kind == "cube":
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        axis = np.abs(n).argmax(1)
        size = max(np.ptp(v, axis=0).max(), 1e-9)
        pick = np.array([[1, 2], [0, 2], [0, 1]])[axis]                      # the two axes kept per face
        for k in range(3):
            uv[:, k, 0] = tri[np.arange(M), k, pick[:, 0]] / size + 0.5
            uv[:, k, 1] = tri[np.arange(M), k, pick[:, 1]] / size + 0.5
    return uv.astype(np.float32)

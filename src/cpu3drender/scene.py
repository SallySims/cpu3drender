"""Scene stored as flat columns (struct-of-arrays), not as objects."""
import numpy as np


def face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0, v1, v2 = (vertices[faces[:, i]] for i in range(3))
    nrm = np.cross(v1 - v0, v2 - v0)
    length = np.linalg.norm(nrm, axis=1, keepdims=True)
    return np.ascontiguousarray(nrm / np.maximum(length, 1e-12), np.float32)


def smooth_vertex_normals(vertices: np.ndarray, faces: np.ndarray, smooth: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals, averaged over the SMOOTH faces only.

    Flat faces keep their own face normal, so a cube stays sharp while a sphere is smooth.
    """
    n = len(vertices)
    out = np.zeros((n, 3), np.float64)
    f = faces[smooth]
    if len(f):
        v0, v1, v2 = vertices[f[:, 0]], vertices[f[:, 1]], vertices[f[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0).astype(np.float64)       # length = 2 x area
        for c in range(3):
            for i in range(3):
                out[:, c] += np.bincount(f[:, i], weights=fn[:, c], minlength=n)
    ln = np.linalg.norm(out, axis=1, keepdims=True)
    return np.ascontiguousarray(out / np.maximum(ln, 1e-12), np.float32)


class Scene:
    """A scene as flat columns (struct-of-arrays).

    Required:  vertices (N,3) float32 | faces (M,3) int32 | colors (M,3) float32 0..1
    Optional per-face columns (all length M):
      emission (M,3)  unlit glow added after shading
      smooth   (M,)   True = smooth shading (interpolated vertex normals)
      spec     (M,3)  shininess, specular strength, metallic
      obj_id   (M,)   which object a face belongs to (used for picking / editing)
      tex_id   (M,)   texture number or -1;  uv (M,3,2) per-corner texture coordinates
    textures (T,S,S,3) uint8 is shared by the whole scene.
    verts_h / face_normals_ / vertex normals are derived once; pass them in to skip that work.
    """

    def __init__(self, vertices, faces, colors, emission=None, verts_h=None,
                 face_normals_=None, smooth=None, spec=None, obj_id=None, uv=None,
                 tex_id=None, textures=None, vertex_normals_=None):
        self.vertices = np.ascontiguousarray(vertices, np.float32)
        self.faces = np.ascontiguousarray(faces, np.int32)
        self.colors = np.ascontiguousarray(colors, np.float32)
        m = len(self.faces)
        self.emission = (None if emission is None
                         else np.ascontiguousarray(emission, np.float32))
        if verts_h is None:
            verts_h = np.ones((len(self.vertices), 4), np.float32)
            verts_h[:, :3] = self.vertices
        self.verts_h = verts_h
        self.face_normals = (face_normals(self.vertices, self.faces)
                             if face_normals_ is None else face_normals_)
        self.smooth = np.zeros(m, bool) if smooth is None else np.ascontiguousarray(smooth, bool)
        self.spec = (np.tile(np.array([32.0, 0.0, 0.0], np.float32), (m, 1)) if spec is None
                     else np.ascontiguousarray(spec, np.float32))
        self.obj_id = np.zeros(m, np.int32) if obj_id is None else np.ascontiguousarray(obj_id, np.int32)
        self.uv = None if uv is None else np.ascontiguousarray(uv, np.float32)
        self.tex_id = np.full(m, -1, np.int16) if tex_id is None else np.ascontiguousarray(tex_id, np.int16)
        self.textures = (np.zeros((1, 1, 1, 3), np.uint8) if textures is None
                         else np.ascontiguousarray(textures, np.uint8))
        self._vn = vertex_normals_

    @property
    def vertex_normals(self) -> np.ndarray:
        if self._vn is None:
            self._vn = smooth_vertex_normals(self.vertices, self.faces, self.smooth)
        return self._vn

    @property
    def uv_array(self) -> np.ndarray:
        return self.uv if self.uv is not None else np.zeros((len(self.faces), 3, 2), np.float32)

    @property
    def n_tris(self) -> int:
        return len(self.faces)

    @property
    def radius(self) -> float:
        return float(np.linalg.norm(self.vertices, axis=1).max())


def _orient_outward(vertices, faces):
    """Flip any face whose normal points toward the origin (convex shapes only)."""
    v0, v1, v2 = (vertices[faces[:, i]] for i in range(3))
    nrm = np.cross(v1 - v0, v2 - v0)
    centroid = (v0 + v1 + v2) / 3.0
    inward = np.einsum("ij,ij->i", nrm, centroid) < 0
    faces = faces.copy()
    faces[inward] = faces[inward][:, ::-1]
    return faces


def make_cube() -> Scene:
    v = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], np.float32)
    f = np.array([[4, 5, 6], [4, 6, 7],      # +Z
                  [1, 0, 3], [1, 3, 2],      # -Z
                  [5, 1, 2], [5, 2, 6],      # +X
                  [0, 4, 7], [0, 7, 3],      # -X
                  [3, 2, 6], [3, 6, 7],      # +Y
                  [0, 1, 5], [0, 5, 4]],     # -Y
                 np.int32)
    side = np.array([[0.90, 0.25, 0.25], [0.25, 0.80, 0.30], [0.25, 0.45, 0.95],
                     [0.95, 0.80, 0.20], [0.80, 0.35, 0.85], [0.25, 0.85, 0.85]], np.float32)
    colors = np.repeat(side, 2, axis=0)
    return Scene(v, _orient_outward(v, f), colors)


def _sphere_arrays(n_lat: int, n_lon: int):
    theta = np.linspace(0.0, np.pi, n_lat + 1, dtype=np.float32)
    phi = np.linspace(0.0, 2.0 * np.pi, n_lon + 1, dtype=np.float32)
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    verts = np.stack([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)],
                     axis=-1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n_lat), np.arange(n_lon), indexing="ij")
    idx = lambda a, b: a * (n_lon + 1) + b
    a, b, c, d = idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)
    faces = np.stack([np.stack([a, b, c], -1), np.stack([a, c, d], -1)], axis=2)
    faces = faces.reshape(-1, 3).astype(np.int32)
    checker = np.repeat(((i + j) % 2).reshape(-1), 2)
    return verts.astype(np.float32), _orient_outward(verts, faces), checker


def make_sphere(n_lat: int = 64, n_lon: int = 128) -> Scene:
    verts, faces, checker = _sphere_arrays(n_lat, n_lon)
    light, dark = np.array([0.95, 0.75, 0.25]), np.array([0.20, 0.35, 0.80])
    colors = np.where(checker[:, None] == 0, light, dark)
    return Scene(verts, faces, colors, smooth=np.ones(len(faces), bool),
                 spec=np.tile(np.array([48.0, 0.35, 0.0], np.float32), (len(faces), 1)))


def make_sphere_field(k: int, n_lat: int, n_lon: int, spacing: float = 2.4) -> Scene:
    """k x k grid of checker spheres: a quick way to scale the triangle count."""
    verts, faces, checker = _sphere_arrays(n_lat, n_lon)
    rng = np.random.default_rng(0)
    all_v, all_f, all_c = [], [], []
    offset = (k - 1) * spacing / 2.0
    for gx in range(k):
        for gz in range(k):
            shift = np.array([gx * spacing - offset, 0.0, gz * spacing - offset], np.float32)
            all_v.append(verts + shift)
            all_f.append(faces + len(verts) * (gx * k + gz))
            base = rng.uniform(0.25, 1.0, 3)
            all_c.append(np.where(checker[:, None] == 0, base, base * 0.45))
    nf = sum(len(f) for f in all_f)
    return Scene(np.concatenate(all_v), np.concatenate(all_f), np.concatenate(all_c), smooth=np.ones(nf, bool),
                 spec=np.tile(np.array([48.0, 0.35, 0.0], np.float32), (nf, 1)))


def build_scene(name: str, res: int = 64, instances: int = 1) -> Scene:
    if name == "cube":
        return make_cube()
    if name == "sphere":
        return make_sphere(res, res * 2)
    if name == "field":
        return make_sphere_field(instances, res, res * 2)
    raise ValueError(f"unknown scene {name!r} (use cube, sphere or field)")

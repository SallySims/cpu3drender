"""Frame pipeline: project -> cull (+ near-plane clip) -> bin -> raster -> shade.

Two quality modes:
  "fast"  one flat colour per triangle (quickest; the original renderer)
  "full"  deferred: a visibility pass records which triangle is at every pixel, then a shading
          pass lights each pixel: smooth normals, textures, specular highlights, many lights,
          shadows from the key sun, fog.  The visibility buffer also makes object picking free.
Both modes can be anti-aliased with ssaa=2 (render at 2x size, average down).
"""
from time import perf_counter

import numpy as np

from .environment import Environment
from .math3d import Camera, look_at, orthographic
from .raster import (bin_triangles, clip_near, cull_mask, rasterize, rasterize_vis, shade)

STAGES = ("project", "cull", "bin", "raster", "shade")


class Renderer:
    def __init__(self, width: int, height: int, tile: int = 16,
                 light=(0.4, 0.8, 0.5), background=(18, 20, 28), cull="numba",
                 exposure: float = 1.0, quality: str = "fast", ssaa: int = 1,
                 env: Environment = None, shadow_size: int = 1024):
        self.cull_mode = cull
        self.W, self.H, self.tile = width, height, tile
        self.quality, self.ssaa = quality, max(1, int(ssaa))
        self.exposure = exposure
        self.shadow_size = shadow_size
        self.bg = tuple(int(c) for c in background)
        self.env = env if env is not None else Environment.default(light)
        self.color = np.zeros((height, width, 3), np.uint8)               # final image
        self._alloc()

    # ------------------------------------------------------------------ buffers
    def _alloc(self):
        s = self.ssaa
        self.iW, self.iH = self.W * s, self.H * s
        self.tiles_x = (self.iW + self.tile - 1) // self.tile
        self.tiles_y = (self.iH + self.tile - 1) // self.tile
        self._icolor = self.color if s == 1 else np.zeros((self.iH, self.iW, 3), np.uint8)
        self.depth = np.empty((self.iH, self.iW), np.float32)
        self.vis = self.vb1 = self.vb2 = None
        self._pick = None

    def _ensure_vis(self):
        if self.vis is None or self.vis.shape != (self.iH, self.iW):
            self.vis = np.zeros((self.iH, self.iW), np.int32)
            self.vb1 = np.zeros((self.iH, self.iW), np.float32)
            self.vb2 = np.zeros((self.iH, self.iW), np.float32)

    def resize(self, width, height, ssaa=None):
        self.W, self.H = width, height
        if ssaa is not None:
            self.ssaa = max(1, int(ssaa))
        self.color = np.zeros((height, width, 3), np.uint8)
        self._alloc()

    # ------------------------------------------------------------------ geometry stage
    def _geometry(self, verts_h, faces, mvp, near, W, H):
        """Project vertices, cull faces, clip at the near plane. Shared by the camera and shadow passes."""
        t0 = perf_counter()
        clip = verts_h @ mvp.T
        w = clip[:, 3]
        vert_ok = w > near
        inv_w = 1.0 / np.where(vert_ok, w, 1.0)
        sx = (clip[:, 0] * inv_w * 0.5 + 0.5) * W
        sy = (0.5 - clip[:, 1] * inv_w * 0.5) * H
        sz = clip[:, 2] * inv_w
        t_project = perf_counter() - t0

        t0 = perf_counter()
        if self.cull_mode == "numba":
            code = cull_mask(sx, sy, faces, vert_ok, W, H)
            idx = np.flatnonzero(code == 1)
            pidx = np.flatnonzero(code == 2)
            fk = faces[idx]
            Xk, Yk, Zk, IWk = sx[fk], sy[fk], sz[fk], inv_w[fk]
        else:
            X, Y, Z = sx[faces], sy[faces], sz[faces]
            x0, x1, x2 = X[:, 0], X[:, 1], X[:, 2]
            y0, y1, y2 = Y[:, 0], Y[:, 1], Y[:, 2]
            area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            n_ok = (vert_ok[faces[:, 0]].astype(np.int8) + vert_ok[faces[:, 1]] + vert_ok[faces[:, 2]])
            # NOTE: reduce column-by-column; X.max(axis=1) on (M, 3) is ~150x slower.
            keep = (n_ok == 3) & (area < -1e-4)
            keep &= np.maximum(np.maximum(x0, x1), x2) > 0
            keep &= np.minimum(np.minimum(x0, x1), x2) < W
            keep &= np.maximum(np.maximum(y0, y1), y2) > 0
            keep &= np.minimum(np.minimum(y0, y1), y2) < H
            idx = np.flatnonzero(keep)
            pidx = np.flatnonzero((n_ok == 1) | (n_ok == 2))
            Xk, Yk, Zk, IWk = X[idx], Y[idx], Z[idx], inv_w[faces[idx]]

        n_main = len(idx)
        if len(pidx):
            cf, cX, cY, cZ, cW, cB = clip_near(clip, faces, pidx, near, W, H)
            fid = np.concatenate([idx, cf]).astype(np.int32)
            Xk, Yk = np.concatenate([Xk, cX]), np.concatenate([Yk, cY])
            Zk, IWk = np.concatenate([Zk, cZ]), np.concatenate([IWk, cW])
        else:
            cB = np.zeros((0, 3, 3), np.float32)
            fid = idx.astype(np.int32)
        t_cull = perf_counter() - t0
        return (fid, np.ascontiguousarray(Xk), np.ascontiguousarray(Yk), np.ascontiguousarray(Zk),
                np.ascontiguousarray(IWk, np.float32), n_main, cB, len(pidx), t_project, t_cull)

    # ------------------------------------------------------------------ shadow map
    def _shadow_map(self, scene, world_vh, P, sun_dir):
        S = self.shadow_size
        step = max(1, len(P) // 20000)
        lo, hi = np.percentile(P[::step], 2, axis=0), np.percentile(P[::step], 98, axis=0)
        center = (lo + hi) / 2.0
        R = float(max(np.linalg.norm(hi - lo) / 2.0 * 1.1, 1e-3))
        d = 2.5 * R
        up = (0.0, 1.0, 0.0) if abs(sun_dir[1]) < 0.95 else (0.0, 0.0, 1.0)
        view = look_at(center + sun_dir * d, center, up)
        near, far = d - 1.5 * R, d + 1.5 * R
        vp = (orthographic(R, near, far) @ view).astype(np.float32)
        g = self._geometry(world_vh, scene.faces, vp, 0.5, S, S)
        fid, Xk, Yk, Zk, IWk, n_main, cB, n_clip, _, _ = g
        offsets, tri_ids = bin_triangles(Xk, Yk, self.tile, (S + self.tile - 1) // self.tile,
                                         (S + self.tile - 1) // self.tile)
        sdepth = np.empty((S, S), np.float32)
        svis = np.zeros((S, S), np.int32)
        sb = np.zeros((S, S), np.float32)
        t = (S + self.tile - 1) // self.tile
        rasterize_vis(Xk, Yk, Zk, IWk, offsets, tri_ids, t, t, self.tile, svis, sb, sb.copy(), sdepth)
        bias = R * 0.002 * 2.0 / (far - near)
        texel = 2.0 * R / S                      # world size of one shadow-map texel
        return sdepth, np.ascontiguousarray(vp[:3, :]), np.float32(bias), np.float32(texel * 1.6)

    # ------------------------------------------------------------------ main entry
    def render(self, scene, model: np.ndarray, camera: Camera, env: Environment = None,
               pick_only: bool = False):
        env = env if env is not None else self.env
        W, H = self.iW, self.iH
        timings = {s: 0.0 for s in STAGES}
        model = np.asarray(model, np.float32)
        identity = np.array_equal(model, np.eye(4, dtype=np.float32))

        mvp = (camera.view_proj @ model).astype(np.float32)
        (fid, Xk, Yk, Zk, IWk, n_main, cB, n_clip, t_proj, t_cull) = self._geometry(
            scene.verts_h, scene.faces, mvp, camera.near, W, H)
        timings["project"], timings["cull"] = t_proj, t_cull

        t0 = perf_counter()
        offsets, tri_ids = bin_triangles(Xk, Yk, self.tile, self.tiles_x, self.tiles_y)
        timings["bin"] = perf_counter() - t0

        if self.quality == "fast" and not pick_only:
            t0 = perf_counter()
            normals = scene.face_normals[fid] @ model[:3, :3].T
            ambient = env.ambient
            lit = np.tile(ambient.astype(np.float32), (len(fid), 1))
            for lt in env.lights:
                if lt.kind == "sun":
                    lit += np.maximum(normals @ lt.vec, 0.0)[:, None] * lt.color[None, :]
            rgb = scene.colors[fid] * lit * self.exposure
            if scene.emission is not None:
                rgb += scene.emission[fid]
            col = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
            timings["cull"] += perf_counter() - t0
            t0 = perf_counter()
            rasterize(Xk, Yk, Zk, col, offsets, tri_ids, self.tiles_x, self.tiles_y, self.tile,
                      self._icolor, self.depth, *self.bg)
            timings["raster"] = perf_counter() - t0
        else:
            self._ensure_vis()
            t0 = perf_counter()
            rasterize_vis(Xk, Yk, Zk, IWk, offsets, tri_ids, self.tiles_x, self.tiles_y, self.tile,
                          self.vis, self.vb1, self.vb2, self.depth)
            timings["raster"] = perf_counter() - t0
            self._pick = (fid, scene.obj_id)
            if not pick_only:
                t0 = perf_counter()
                self._shade(scene, model, identity, camera, env, fid, n_main, cB)
                timings["shade"] = perf_counter() - t0

        if not pick_only:
            t0 = perf_counter()
            if self.ssaa > 1:
                s = self.ssaa
                self.color[:] = (self._icolor.reshape(self.H, s, self.W, s, 3)
                                 .sum(axis=(1, 3), dtype=np.uint32) // (s * s)).astype(np.uint8)
            timings["shade"] += perf_counter() - t0

        stats = {"tris_total": scene.n_tris, "tris_visible": len(fid), "tile_entries": len(tri_ids),
                 "tris_clipped": n_clip}
        return timings, stats

    def _shade(self, scene, model, identity, camera, env, fid, n_main, cB):
        if identity:
            P, VN, FN, vh = scene.vertices, scene.vertex_normals, scene.face_normals, scene.verts_h
        else:
            R, tr = model[:3, :3], model[:3, 3]
            P = (scene.vertices @ R.T + tr).astype(np.float32)
            VN = (scene.vertex_normals @ R.T).astype(np.float32)
            FN = (scene.face_normals @ R.T).astype(np.float32)
            vh = np.ones((len(P), 4), np.float32)
            vh[:, :3] = P
        kind, vec, colr = env.pack()
        sh_on, sdepth, sm, sbias, soff = False, np.zeros((1, 1), np.float32), np.zeros((3, 4), np.float32), np.float32(0), np.float32(0)
        if env.shadows and env.lights and env.lights[0].kind == "sun":
            sdepth, sm, sbias, soff = self._shadow_map(scene, vh, P, env.lights[0].vec.astype(np.float64))
            sh_on = True
        shade(self.vis, self.vb1, self.vb2, n_main, fid, cB,
              scene.faces, P, VN, FN, scene.smooth, scene.colors,
              scene.emission if scene.emission is not None else np.zeros((len(scene.faces), 3), np.float32),
              scene.spec, scene.tex_id, scene.uv_array, scene.textures,
              kind, vec, colr, env.ambient.astype(np.float32), camera.position.astype(np.float32),
              env.fog_color.astype(np.float32), float(env.fog_density), float(self.exposure),
              np.array(self.bg, np.float32), sh_on, sdepth, sm, sbias, soff, self._icolor)

    # ------------------------------------------------------------------ picking
    def pick(self, x: float, y: float) -> int:
        """Object id (Scene.obj_id) under an OUTPUT-image pixel, or -1. Needs a 'full' or pick_only render."""
        if self._pick is None or self.vis is None:
            return -1
        ix = int(min(max(x * self.ssaa, 0), self.iW - 1))
        iy = int(min(max(y * self.ssaa, 0), self.iH - 1))
        k = int(self.vis[iy, ix]) - 1
        if k < 0:
            return -1
        fid, obj_id = self._pick
        return int(obj_id[fid[k]])

    def id_buffer(self) -> np.ndarray:
        """(iH, iW) object id per pixel (-1 = background) from the last full / pick_only render."""
        if self._pick is None or self.vis is None:
            return np.full((self.iH, self.iW), -1, np.int32)
        fid, obj_id = self._pick
        k = self.vis.astype(np.int64) - 1
        return np.where(k >= 0, obj_id[fid[np.maximum(k, 0)]], -1).astype(np.int32)

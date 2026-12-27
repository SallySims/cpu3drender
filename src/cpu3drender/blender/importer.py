"""Run a Blender scene script under the bpy emulator and convert the result into engine data:
a static baked scene, per-frame animated parts, lights, fog and a camera. Also the scene EDITING
API used by the live viewer (select, move, keyframe, recolour, save/load edits)."""
import copy
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from .. import primitives as prim
from ..environment import Environment, Light
from ..fcurve import FCurve
from ..math3d import Camera, perspective
from ..scene import Scene, face_normals, smooth_vertex_normals
from .bpy_shim import Curve, Mesh, Session, build_mathutils_module
from .mathutils_shim import Vector, euler_from_rot, rot_from_euler, rot_from_quat

# Blender world is Z-up; the engine is Y-up.  (x, y, z) -> (x, z, -y)
C_BLENDER_TO_ENGINE = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], np.float64)
TEX_SIZE = 256
AREA_REF_ENERGY = 3200.0          # an area light of this many watts counts as a "full strength" sun
SUN_REF_STRENGTH = 3.0
POINT_SCALE = 1.0 / (4.0 * np.pi ** 2)


def _srgb(c):
    return np.clip(np.asarray(c, np.float64), 0.0, 1.0) ** (1.0 / 2.2)


def _linear(c):
    return np.clip(np.asarray(c, np.float64), 0.0, 1.0) ** 2.2


class MatInfo:
    """What the renderer needs to know about a material."""
    __slots__ = ("color", "emission", "spec", "tex")

    def __init__(self, color, emission, spec, tex):
        self.color, self.emission, self.spec, self.tex = color, emission, spec, tex


class Geo:
    """Local-space triangle mesh with one material."""
    __slots__ = ("verts", "faces", "mat", "smooth", "uv", "vn")

    def __init__(self, verts, faces, mat, smooth, uv=None):
        self.verts, self.faces = np.asarray(verts, np.float64), np.asarray(faces, np.int32)
        self.mat, self.uv = mat, uv
        self.smooth = (np.full(len(self.faces), bool(smooth)) if np.isscalar(smooth)
                       else np.asarray(smooth, bool))
        self.vn = smooth_vertex_normals(self.verts, self.faces, self.smooth)


class WireGeo:
    """Edge chain (e.g. a bowstring) drawn as a thin tube; may carry shape keys."""

    def __init__(self, mesh, radius, mat):
        self.mesh, self.radius, self.mat = mesh, radius, mat


def _chain(edges):
    """Order edge endpoints into one polyline."""
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    start = next((v for v, n in adj.items() if len(n) == 1), edges[0][0])
    out, prev, cur = [start], None, start
    while True:
        nxt = [n for n in adj[cur] if n != prev]
        if not nxt or nxt[0] in out:
            return out
        prev, cur = cur, nxt[0]
        out.append(cur)


class Animation:
    def __init__(self, session, log=print):
        self.s, self.log = session, log
        sc = session.scene
        self.frame_start, self.frame_end = sc.frame_start, sc.frame_end
        self.fps = sc.render.fps
        pct = sc.render.resolution_percentage / 100.0
        self.width = int(sc.render.resolution_x * pct)
        self.height = int(sc.render.resolution_y * pct)
        self.background = tuple(int(v * 255) for v in _srgb(sc.world.color))
        self.light_dir = (0.4, 0.8, 0.5)
        self.exposure = 1.35                      # suggested brightness for the preview look
        self.force_dynamic = set()                # object ids the editor has taken out of the baked scene
        self.edited = set()
        self._color_edits = {}
        self._build()
        self._snapshot()

    # ------------------------------------------------------------ evaluation
    def _channel(self, obj, path, frame):
        v = np.array(list(getattr(obj, path)), np.float64)
        ad = obj.animation_data
        if ad is not None:
            for fc in ad.action.fcurves:
                if fc.data_path == path and fc.keyframe_points:      # an emptied curve must not override
                    v[fc.array_index] = fc.evaluate(frame)
        return v

    def _local(self, obj, frame):
        loc = self._channel(obj, "location", frame)
        sc = self._channel(obj, "scale", frame)
        if obj.rotation_mode == "QUATERNION":
            R = rot_from_quat(self._channel(obj, "rotation_quaternion", frame))
        else:
            R = rot_from_euler(self._channel(obj, "rotation_euler", frame))
        M = np.eye(4)
        M[:3, :3] = R * sc[None, :]
        M[:3, 3] = loc
        return M

    def world(self, obj, frame, cache=None):
        cache = {} if cache is None else cache
        key = id(obj)
        if key in cache:
            return cache[key]
        M = self._local(obj, frame)
        if obj.parent is not None:
            M = self.world(obj.parent, frame, cache) @ M
        for con in obj.constraints:
            if con.type == "TRACK_TO" and con.target is not None:
                tgt = self.world(con.target, frame, cache)[:3, 3]
                scale = np.linalg.norm(M[:3, :3], axis=0)
                track = con.track_axis.replace("TRACK_", "").replace("NEGATIVE_", "-")
                up = con.up_axis.replace("UP_", "")
                R = Vector(tgt - M[:3, 3]).to_track_quat(track, up).to_matrix()._m
                M = M.copy()
                M[:3, :3] = R * scale[None, :]
        cache[key] = M
        return M

    def _is_animated(self, obj):
        while obj is not None:
            if obj.animation_data is not None and obj.animation_data.action.fcurves:
                return True
            if any(k.animation_data for k in getattr(obj.data, "key_blocks", [])):
                return True
            obj = obj.parent
        return False

    # ------------------------------------------------------------ materials & textures
    def _texture_index(self, key, make):
        if key not in self._tex_cache:
            img = make()
            if img is None:
                self._tex_cache[key] = -1
            else:
                self.textures.append(img)
                self._tex_cache[key] = len(self.textures) - 1
        return self._tex_cache[key]

    def _texture_for(self, tree, bs):
        for out_sock, in_sock in tree.links:
            if in_sock.node is bs and in_sock.name == "Base Color":
                node = out_sock.node
                if node.kind == "ShaderNodeTexImage" and node.image is not None:
                    path = node.image.filepath

                    def load():
                        try:
                            from PIL import Image
                            im = Image.open(path).convert("RGB").resize((TEX_SIZE, TEX_SIZE))
                            return np.asarray(im, np.uint8)
                        except Exception:
                            self.s.ignore(f"image not found/readable: {path}")
                            return None
                    return self._texture_index(("img", path), load)
                if node.kind == "ShaderNodeTexChecker":
                    c1 = tuple(node.inputs["Color1"].default_value[:3])
                    c2 = tuple(node.inputs["Color2"].default_value[:3])
                    scale = float(node.inputs["Scale"].default_value)

                    def make():
                        i, j = np.meshgrid(np.arange(TEX_SIZE), np.arange(TEX_SIZE), indexing="ij")
                        chk = ((np.floor(i / TEX_SIZE * scale) + np.floor(j / TEX_SIZE * scale)) % 2) == 0
                        img = np.where(chk[..., None], _srgb(c1), _srgb(c2))
                        return (img * 255).astype(np.uint8)
                    return self._texture_index(("chk", c1, c2, scale), make)
        return -1

    def _material(self, mat):
        key = id(mat)
        if key in self._mat_cache:
            return self._mat_cache[key]
        base, emis, metallic, rough, tex = (0.8, 0.8, 0.8), np.zeros(3), 0.0, 0.5, -1
        if mat is not None:
            base = tuple(mat.diffuse_color[:3])
            bs = mat.node_tree.nodes.get("Principled BSDF") if mat.node_tree else None
            if bs is not None:
                base = tuple(bs.inputs["Base Color"].default_value[:3])
                metallic = float(bs.inputs["Metallic"].default_value)
                rough = float(bs.inputs["Roughness"].default_value)
                strength = float(bs.inputs["Emission Strength"].default_value)
                if strength > 0:
                    x = np.array(bs.inputs["Emission Color"].default_value[:3]) * strength
                    emis = x / (1.0 + x)                       # simple tone-map of the glow
                tex = self._texture_for(mat.node_tree, bs)
        shin = float(np.clip(2.0 / max(rough * rough, 1e-3) - 2.0, 4.0, 512.0))
        ks = float(np.clip((1.0 - rough) * 0.6 + metallic * 0.4, 0.0, 1.0))
        info = MatInfo(_srgb(base), emis, np.array([shin, ks, metallic], np.float32), tex)
        self._mat_cache[key] = info
        return info

    # ------------------------------------------------------------ build
    def _visible_objects(self):
        seen, out = set(), []

        def walk(coll):
            for o in coll.objects:
                if id(o) not in seen:
                    seen.add(id(o))
                    out.append(o)
            for c in coll.children:
                walk(c)
        walk(self.s.scene.collection)
        return out

    def _geometry(self, obj):
        if obj.type not in ("MESH", "CURVE") or obj.display_type in ("WIRE", "BOUNDS"):
            return None                                    # cameras, lights, empties, fog volume box
        mats = obj.data.materials
        mat = self._material(mats[0] if mats else None)
        if isinstance(obj.data, Mesh):
            m = obj.data
            if len(m.faces):
                uv = None
                if mat.tex >= 0 and m.kind:
                    uv = prim.auto_uv(m.kind, m.verts, m.faces)
                return Geo(m.verts, m.faces, mat, m.smooth, uv)
            if m.edges:
                bev = next((mod for mod in obj.modifiers if mod.type == "BEVEL"), None)
                if bev is not None:
                    return WireGeo(m, float(getattr(bev, "width", 0.01)), mat)
            return None
        if isinstance(obj.data, Curve):
            cu, parts_v, parts_f, off = obj.data, [], [], 0
            for sp in cu.splines:
                pts = [np.array(list(bp.co), np.float64) for bp in sp.bezier_points]
                line = prim.bezier_auto_polyline(pts, cu.resolution_u)
                v, f = prim.tube(line, cu.bevel_depth, 2 * cu.bevel_resolution + 4)
                parts_v.append(v)
                parts_f.append(f + off)
                off += len(v)
            if parts_v and off:
                return Geo(np.concatenate(parts_v), np.concatenate(parts_f), mat, True)
        return None

    def _wire_geometry(self, g, frame):
        m = g.mesh
        blocks = m.key_blocks
        pts = np.array([list(p.co) for p in blocks[0].data]) if blocks else m.verts.copy()
        for k in blocks[1:]:
            value = k.value
            if k.animation_data is not None:
                for fc in k.animation_data.action.fcurves:
                    if fc.data_path == "value":
                        value = fc.evaluate(frame)
            pts = pts + value * (np.array([list(p.co) for p in k.data]) - np.array([list(p.co) for p in blocks[0].data]))
        v, f = prim.tube(pts[_chain(m.edges)], g.radius, 6)
        return np.asarray(v, np.float64), f

    def _build(self):
        t0 = perf_counter()
        self.textures, self._tex_cache, self._mat_cache = [], {}, {}
        self.objects, self._geos = [], []
        for obj in self._visible_objects():
            geo = self._geometry(obj)
            if geo is not None:
                self.objects.append(obj)
                self._geos.append(geo)
        self.n_objects = len(self.objects)
        self._by_name = {o.name: i for i, o in enumerate(self.objects)}
        self.tex_array = (np.stack(self.textures) if self.textures else np.zeros((1, 1, 1, 3), np.uint8))
        self._build_environment()
        self._bake()
        self.build_seconds = perf_counter() - t0

    def _object_arrays(self, geo, verts, vn, A, oid):
        """Transform one object to engine world space and gather its per-face columns."""
        M3 = A[:3, :3]
        v = (verts @ M3.T + A[:3, 3]).astype(np.float32)
        try:
            NM = np.linalg.inv(M3).T
        except np.linalg.LinAlgError:
            NM = M3
        n = vn @ NM.T
        n = (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        m = len(geo.faces)
        mat = geo.mat
        face = {"col": np.broadcast_to(mat.color, (m, 3)), "emis": np.broadcast_to(mat.emission, (m, 3)),
                "spec": np.broadcast_to(mat.spec, (m, 3)), "tex": np.full(m, mat.tex, np.int16),
                "oid": np.full(m, oid, np.int32), "smooth": geo.smooth,
                "uv": geo.uv if (geo.uv is not None and mat.tex >= 0) else None}
        return v, n, face

    @staticmethod
    def _join(parts, keys, n_faces, any_uv):
        out = {}
        for k in keys:
            if k == "uv":
                if not any_uv:
                    out[k] = None
                    continue
                out[k] = np.concatenate([p[k] if p[k] is not None else np.zeros((n, 3, 2), np.float32)
                                         for p, n in zip(parts, n_faces)])
            else:
                out[k] = np.concatenate([p[k] for p in parts])
        return out

    def _bake(self):
        """Bake every object that never changes into one set of arrays; the rest stay dynamic."""
        sv, sn, sf, faces_parts, n_faces, off = [], [], [], [], [], 0
        self.dynamic = []
        self._dyn_ids = []
        for oid, (obj, geo) in enumerate(zip(self.objects, self._geos)):
            if oid in self.force_dynamic or self._is_animated(obj) or isinstance(geo, WireGeo):
                self.dynamic.append((obj, geo))
                self._dyn_ids.append(oid)
                continue
            A = C_BLENDER_TO_ENGINE @ self.world(obj, self.frame_start)
            v, n, face = self._object_arrays(geo, geo.verts, geo.vn, A, oid)
            sv.append(v)
            sn.append(n)
            sf.append(geo.faces + off)
            faces_parts.append(face)
            n_faces.append(len(geo.faces))
            off += len(v)
        keys = ("col", "emis", "spec", "tex", "oid", "smooth", "uv")
        any_uv = any(p["uv"] is not None for p in faces_parts)
        if sv:
            self.static_v = np.concatenate(sv)
            self.static_vn = np.concatenate(sn)
            self.static_f = np.concatenate(sf).astype(np.int32)
            j = self._join(faces_parts, keys, n_faces, any_uv)
        else:
            self.static_v = np.zeros((0, 3), np.float32)
            self.static_vn = np.zeros((0, 3), np.float32)
            self.static_f = np.zeros((0, 3), np.int32)
            j = {"col": np.zeros((0, 3)), "emis": np.zeros((0, 3)), "spec": np.zeros((0, 3)),
                 "tex": np.zeros(0, np.int16), "oid": np.zeros(0, np.int32), "smooth": np.zeros(0, bool), "uv": None}
        self.static_c = j["col"].astype(np.float32)
        self.static_e = j["emis"].astype(np.float32)
        self.static_spec = j["spec"].astype(np.float32)
        self.static_tex = j["tex"].astype(np.int16)
        self.static_oid = j["oid"].astype(np.int32)
        self.static_smooth = j["smooth"].astype(bool)
        self.static_uv = None if j["uv"] is None else j["uv"].astype(np.float32)
        self.static_vh = np.ones((len(self.static_v), 4), np.float32)
        self.static_vh[:, :3] = self.static_v
        self.static_n = face_normals(self.static_v, self.static_f)

    # ------------------------------------------------------------ lights, fog, camera
    def _build_environment(self):
        suns, self._points = [], []
        for o in self._visible_objects():
            if o.type != "LIGHT":
                continue
            d = o.data
            colr = _srgb(d.color[:3])
            if d.type in ("AREA", "SUN", "SPOT"):
                R = self.world(o, self.frame_start)[:3, :3]
                to_light = C_BLENDER_TO_ENGINE[:3, :3] @ (R @ np.array([0.0, 0.0, 1.0]))
                strength = d.energy / (SUN_REF_STRENGTH if d.type == "SUN" else AREA_REF_ENERGY)
                suns.append((strength, Light("sun", to_light, colr * strength)))
            elif d.type == "POINT":
                self._points.append((o, colr * d.energy * POINT_SCALE))
        suns.sort(key=lambda t: -t[0])
        self._suns = [lt for _, lt in suns]
        if self._suns:
            self.light_dir = tuple(float(c) for c in self._suns[0].vec)
        world = _srgb(self.s.scene.world.color)
        self._ambient = (0.12 + world * 0.9).astype(np.float32)
        self._fog_color, self._fog_density = np.zeros(3, np.float32), 0.0
        for o in self._visible_objects():
            if o.type != "MESH":
                continue
            for mat in o.data.materials:
                for node in (mat.node_tree.nodes if mat.node_tree else []):
                    if node.kind == "ShaderNodeVolumePrincipled":
                        self._fog_density = float(node.inputs["Density"].default_value)
                        self._fog_color = (_srgb(node.inputs["Color"].default_value[:3]) * 0.45).astype(np.float32)

    def environment(self, frame) -> Environment:
        """Lights (point lights follow their objects), ambient light and fog at a frame."""
        lights = [Light(l.kind, l.vec, l.color) for l in self._suns]
        cache = {}
        for obj, colr in self._points:
            pos = C_BLENDER_TO_ENGINE @ np.append(self.world(obj, frame, cache)[:3, 3], 1.0)
            lights.append(Light("point", pos[:3], colr))
        if not lights:
            return Environment.default(self.light_dir)
        return Environment(lights, ambient=self._ambient.copy(), fog_color=self._fog_color.copy(),
                           fog_density=self._fog_density, shadows=bool(self._suns))

    @property
    def n_static_tris(self):
        return len(self.static_f)

    def camera(self, frame, aspect=None):
        cam = self.s.scene.camera
        aspect = aspect or self.width / self.height
        d = cam.data
        tan_x = d.sensor_width / (2.0 * d.lens)
        tan_y = tan_x / aspect if aspect >= 1.0 else tan_x
        proj = perspective(math.degrees(2.0 * math.atan(tan_y)), aspect, d.clip_start, d.clip_end)
        wc = C_BLENDER_TO_ENGINE @ self.world(cam, frame)
        view = np.linalg.inv(wc)
        return Camera(view_proj=(proj @ view).astype(np.float32), near=float(d.clip_start),
                      position=wc[:3, 3].astype(np.float32))

    # ------------------------------------------------------------ per-frame scene
    def evaluate(self, frame, aspect=None):
        """Return (Scene, Camera) for a frame."""
        cache = {}
        pv, pn, pf, parts, nfs, off = [], [], [], [], [], len(self.static_v)
        for (obj, geo), oid in zip(self.dynamic, self._dyn_ids):
            if isinstance(geo, WireGeo):
                verts, faces = self._wire_geometry(geo, frame)
                g = Geo(verts, faces, geo.mat, True)
            else:
                g = geo
            if not len(g.faces):
                continue
            A = C_BLENDER_TO_ENGINE @ self.world(obj, frame, cache)
            v, n, face = self._object_arrays(g, g.verts, g.vn, A, oid)
            pv.append(v)
            pn.append(n)
            pf.append(g.faces + off)
            parts.append(face)
            nfs.append(len(g.faces))
            off += len(v)
        keys = ("col", "emis", "spec", "tex", "oid", "smooth", "uv")
        S = self.static_uv is not None
        if pv:
            dv, df = np.concatenate(pv), np.concatenate(pf).astype(np.int32)
            j = self._join(parts, keys, nfs, any(p["uv"] is not None for p in parts) or S)
            dvh = np.ones((len(dv), 4), np.float32)
            dvh[:, :3] = dv
            verts = np.concatenate([self.static_v, dv])
            faces = np.concatenate([self.static_f, df])
            uv = None
            if j["uv"] is not None or S:
                su = self.static_uv if S else np.zeros((len(self.static_f), 3, 2), np.float32)
                du = j["uv"] if j["uv"] is not None else np.zeros((len(df), 3, 2), np.float32)
                uv = np.concatenate([su, du.astype(np.float32)])
            scene = Scene(
                verts, faces,
                np.concatenate([self.static_c, j["col"].astype(np.float32)]),
                emission=np.concatenate([self.static_e, j["emis"].astype(np.float32)]),
                verts_h=np.concatenate([self.static_vh, dvh]),
                face_normals_=np.concatenate([self.static_n, face_normals(verts, df)]),
                smooth=np.concatenate([self.static_smooth, j["smooth"].astype(bool)]),
                spec=np.concatenate([self.static_spec, j["spec"].astype(np.float32)]),
                obj_id=np.concatenate([self.static_oid, j["oid"].astype(np.int32)]),
                uv=uv, tex_id=np.concatenate([self.static_tex, j["tex"].astype(np.int16)]),
                textures=self.tex_array,
                vertex_normals_=np.concatenate([self.static_vn, np.concatenate(pn)]))
        else:
            scene = Scene(self.static_v, self.static_f, self.static_c, emission=self.static_e,
                          verts_h=self.static_vh, face_normals_=self.static_n, smooth=self.static_smooth,
                          spec=self.static_spec, obj_id=self.static_oid, uv=self.static_uv,
                          tex_id=self.static_tex, textures=self.tex_array, vertex_normals_=self.static_vn)
        return scene, self.camera(frame, aspect)

    def to_numpy(self, frame):
        """The scene at one frame as plain NumPy arrays (Y-up engine coordinates)."""
        scene, _ = self.evaluate(frame)
        return {"vertices": scene.vertices, "faces": scene.faces,
                "colors": scene.colors, "emission": scene.emission}

    # ------------------------------------------------------------ editing API
    def _snapshot(self):
        self._orig = {i: (list(o.location), list(o.rotation_euler), list(o.scale))
                      for i, o in enumerate(self.objects)}

    def object_name(self, oid):
        return self.objects[oid].name

    def promote(self, oid):
        """Take an object out of the baked scene so it can be changed cheaply."""
        if oid not in self._dyn_ids:
            self.force_dynamic.add(oid)
            self._bake()

    def transform_of(self, oid, frame):
        obj = self.objects[oid]
        return {"location": self._channel(obj, "location", frame),
                "rotation_deg": np.degrees(self._channel(obj, "rotation_euler", frame)),
                "scale": self._channel(obj, "scale", frame)}

    def set_transform(self, oid, frame, location=None, rotation_deg=None, scale=None, autokey=True):
        """Change an object's transform at a frame. Animated channels get a keyframe automatically."""
        self.promote(oid)
        obj = self.objects[oid]
        if location is not None:
            obj.location = tuple(float(x) for x in location)
        if rotation_deg is not None:
            obj.rotation_mode = obj.rotation_mode if obj.rotation_mode != "QUATERNION" else "XYZ"
            obj.rotation_euler = tuple(math.radians(float(x)) for x in rotation_deg)
        if scale is not None:
            obj.scale = tuple(float(x) for x in scale)
        if autokey and obj.animation_data is not None:
            for path, given in (("location", location), ("rotation_euler", rotation_deg), ("scale", scale)):
                if given is not None and any(fc.data_path == path for fc in obj.animation_data.action.fcurves):
                    obj.keyframe_insert(path, frame=frame)
        self.edited.add(oid)

    def insert_keyframe(self, oid, frame):
        self.promote(oid)
        obj = self.objects[oid]
        v = {p: self._channel(obj, p, frame) for p in ("location", "rotation_euler", "scale")}
        obj.location, obj.rotation_euler, obj.scale = v["location"], v["rotation_euler"], v["scale"]
        for path in v:
            obj.keyframe_insert(path, frame=frame)
        self.edited.add(oid)

    def delete_keyframes(self, oid, frame):
        obj = self.objects[oid]
        n = 0
        if obj.animation_data is not None:
            for fc in obj.animation_data.action.fcurves:
                before = len(fc.keyframe_points)
                fc.keyframe_points[:] = [k for k in fc.keyframe_points if k.co[0] != float(frame)]
                n += before - len(fc.keyframe_points)
            obj.animation_data.action.fcurves[:] = [fc for fc in obj.animation_data.action.fcurves
                                                    if fc.keyframe_points]
        self.edited.add(oid)
        return n

    def get_color(self, oid):
        return tuple(float(c) for c in self._geos[oid].mat.color)

    def set_color(self, oid, rgb_display):
        """Give this object its own material with a new base colour (display colour 0..1)."""
        self.promote(oid)
        obj = self.objects[oid]
        rgb = np.clip(np.asarray(rgb_display, np.float64), 0, 1)
        mats = obj.data.materials
        base = mats[0] if mats else None
        if base is None:
            base = self.s.data.materials.new(obj.name + " material")
            base.use_nodes = True
            mats.append(base)
        mat = copy.deepcopy(base)
        mat.name = f"{obj.name} (edited)"
        lin = tuple(float(x) for x in _linear(rgb))
        mat.diffuse_color = (*lin, 1.0)
        bs = mat.node_tree.nodes.get("Principled BSDF") if mat.node_tree else None
        if bs is not None:
            bs.inputs["Base Color"].default_value = (*lin, 1.0)
        mats[0:1] = [mat]
        new_geo = self._geometry(obj)
        self._geos[oid] = new_geo
        for i, (o, _) in enumerate(self.dynamic):
            if o is obj:
                self.dynamic[i] = (o, new_geo)
        self._color_edits[oid] = tuple(float(x) for x in rgb)
        self.edited.add(oid)

    # ------------------------------------------------------------ saving / loading edits
    def collect_edits(self):
        out = {}
        for oid in sorted(self.edited):
            obj = self.objects[oid]
            e = {"location": list(obj.location), "rotation_euler": list(obj.rotation_euler),
                 "scale": list(obj.scale), "keyframes": []}
            if obj.animation_data is not None:
                for fc in obj.animation_data.action.fcurves:
                    e["keyframes"].append({"path": fc.data_path, "index": fc.array_index,
                                           "points": [[k.co[0], k.co[1]] for k in fc.keyframe_points]})
            if oid in self._color_edits:
                e["color"] = list(self._color_edits[oid])
            out[obj.name] = e
        return {"version": 1, "objects": out}

    def apply_edits(self, data):
        applied = 0
        for name, e in data.get("objects", {}).items():
            oid = self._by_name.get(name)
            if oid is None:
                self.s.ignore(f"edit for unknown object: {name}")
                continue
            obj = self.objects[oid]
            self.force_dynamic.add(oid)
            obj.location, obj.rotation_euler, obj.scale = e["location"], e["rotation_euler"], e["scale"]
            if e.get("keyframes"):
                from .bpy_shim import AnimData
                obj.animation_data = AnimData()
                for kf in e["keyframes"]:
                    fc = FCurve(kf["path"], kf["index"])
                    for f, v in kf["points"]:
                        fc.insert(f, v)
                    obj.animation_data.action.fcurves.append(fc)
            self.edited.add(oid)
            if "color" in e:
                self.set_color(oid, e["color"])
            applied += 1
        self._bake()
        return applied

    def save_edits(self, path):
        Path(path).write_text(json.dumps(self.collect_edits(), indent=1), encoding="utf-8")

    def load_edits(self, path):
        return self.apply_edits(json.loads(Path(path).read_text(encoding="utf-8")))

    # ------------------------------------------------------------ report
    def summary(self):
        ign = sorted(self.s.ignored.items(), key=lambda kv: -kv[1])
        lines = [f"frames {self.frame_start}-{self.frame_end} @ {self.fps} fps, {self.width}x{self.height}",
                 f"{self.n_objects} renderable objects: {self.n_static_tris:,} static triangles baked "
                 f"+ {len(self.dynamic)} animated objects",
                 f"lights: {len(self._suns)} sun/area + {len(self._points)} point | fog density {self._fog_density:g}"
                 f" | textures: {len(self.textures)} | smooth-shaded faces: {int(self.static_smooth.sum()):,}",
                 f"built in {self.build_seconds:.2f}s"]
        if ign:
            shown = ", ".join(f"{k}" for k, _ in ign[:8])
            lines.append(f"ignored Blender features ({len(ign)}): {shown}{' ...' if len(ign) > 8 else ''}")
        return "\n".join(lines)


def load_blender_scene(path, log=print) -> Animation:
    """Execute a Blender scene script with a fake `bpy`, return an Animation."""
    session = Session()
    saved = {k: sys.modules.get(k) for k in ("bpy", "mathutils")}
    sys.modules["bpy"] = session.build_module()
    sys.modules["mathutils"] = build_mathutils_module()
    try:
        with open(path, encoding="utf-8") as fh:
            code = compile(fh.read(), path, "exec")
        exec(code, {"__name__": "__main__", "__file__": path})
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return Animation(session, log)

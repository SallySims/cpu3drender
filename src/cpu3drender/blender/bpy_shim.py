"""A small emulator of Blender's `bpy` API: enough to *run* a scene-building script
in plain Python and record what it built (objects, parenting, keyframes, camera,
lights, materials). Anything outside the supported subset is accepted and ignored,
and reported afterwards.
"""
import itertools
import types

import numpy as np

from .. import primitives as prim
from ..fcurve import FCurve
from .mathutils_shim import (Euler, Matrix, Quaternion, Vector, euler_from_rot,
                             rot_from_euler, rot_from_quat)


class Stub:
    """Permissive sink: any attribute, call or item access is accepted and logged."""

    def __init__(self, session, path):
        object.__setattr__(self, "_s", session)
        object.__setattr__(self, "_p", path)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Stub(self._s, f"{self._p}.{name}")

    def __setattr__(self, name, value): self._s.ignore(f"{self._p}.{name}")
    def __call__(self, *a, **k):
        self._s.ignore(f"{self._p}()")
        return Stub(self._s, f"{self._p}()")
    def __getitem__(self, k): return Stub(self._s, f"{self._p}[]")
    def __setitem__(self, k, v): pass
    def __iter__(self): return iter(())
    def __len__(self): return 0
    def __bool__(self): return True


class Base:
    """Unknown attribute reads return a Stub instead of crashing the script."""
    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return Stub(self._s, f"{type(self).__name__}.{name}")


# ---------------------------------------------------------------- animation
class Action:
    def __init__(self): self.fcurves = []


class AnimData:
    def __init__(self): self.action = Action()


class Animatable(Base):
    animation_data = None

    def _values(self, data_path):
        v = getattr(self, data_path)
        return [float(x) for x in v] if hasattr(v, "__len__") else [float(v)]

    def keyframe_insert(self, data_path, index=-1, frame=None, **kw):
        if frame is None:
            frame = self._s.scene.frame_current
        vals = self._values(data_path)
        if self.animation_data is None:
            self.animation_data = AnimData()
        for i in (range(len(vals)) if index < 0 else [index]):
            fc = next((c for c in self.animation_data.action.fcurves
                       if c.data_path == data_path and c.array_index == i), None)
            if fc is None:
                fc = FCurve(data_path, i)
                self.animation_data.action.fcurves.append(fc)
            fc.insert(frame, vals[i])
        return True


# ---------------------------------------------------------------- data blocks
class Point:
    def __init__(self, co): self.co = Vector(co)


class ShapeKey(Animatable):
    def __init__(self, session, name, points):
        self._s = session
        self.name, self.value, self.data = name, 0.0, points


class Material(Base):
    def __init__(self, session, name):
        self._s = session
        self.name = name
        self.diffuse_color = (0.8, 0.8, 0.8, 1.0)
        self._use_nodes = False
        self.node_tree = None

    @property
    def use_nodes(self): return self._use_nodes

    @use_nodes.setter
    def use_nodes(self, v):
        self._use_nodes = bool(v)
        if v and self.node_tree is None:
            self.node_tree = NodeTree()
            self.node_tree.nodes.new("ShaderNodeBsdfPrincipled").name = "Principled BSDF"
            self.node_tree.nodes.new("ShaderNodeOutputMaterial")


class Socket:
    def __init__(self, default, node=None, name=""):
        self.default_value, self.node, self.name = default, node, name


class Sockets(dict):
    _defaults = {"Base Color": (0.8, 0.8, 0.8, 1.0), "Emission Color": (1.0, 1.0, 1.0, 1.0),
                 "Emission Strength": 0.0, "Metallic": 0.0, "Roughness": 0.5,
                 "Color1": (0.8, 0.8, 0.8, 1.0), "Color2": (0.2, 0.2, 0.2, 1.0), "Scale": 5.0,
                 "Density": 0.0, "Color": (0.5, 0.5, 0.5, 1.0)}

    def __init__(self, node=None):
        super().__init__()
        self._node = node

    def __missing__(self, key):
        self[key] = Socket(self._defaults.get(key, 0.0), self._node, key)
        return self[key]


class Node:
    def __init__(self, kind):
        self.kind, self.name = kind, kind
        self.image = None
        self.inputs, self.outputs = Sockets(self), Sockets(self)


class Links(list):
    def new(self, out_socket, in_socket, *a, **k):
        self.append((out_socket, in_socket))
        return None


class Nodes(list):
    def new(self, kind):
        n = Node(kind)
        self.append(n)
        return n

    def get(self, name, default=None):
        return next((n for n in self if n.name == name), default)

    def clear(self): del self[:]


class NodeTree:
    def __init__(self):
        self.nodes = Nodes()
        self.links = Links()


class Image:
    def __init__(self, filepath):
        self.filepath, self.name = str(filepath), str(filepath)


class ImageBlocks:
    def __init__(self, session): self._s = session
    def load(self, filepath, check_existing=False): return Image(filepath)


class _Polygon:
    """One mesh polygon (here: one triangle). Setting use_smooth records smooth shading."""
    def __init__(self, mesh, i):
        self._mesh, self._i = mesh, i

    use_smooth = property(lambda s: bool(s._mesh.smooth[s._i]),
                          lambda s, v: s._mesh.smooth.__setitem__(s._i, bool(v)))


class _Polygons:
    def __init__(self, mesh): self._mesh = mesh
    def __len__(self): return len(self._mesh.faces)
    def __iter__(self): return (_Polygon(self._mesh, i) for i in range(len(self._mesh.faces)))
    def __getitem__(self, i): return _Polygon(self._mesh, i)


class Mesh(Base):
    def __init__(self, session, name):
        self._s = session
        self.name = name
        self.verts = np.zeros((0, 3))
        self.faces = np.zeros((0, 3), np.int32)
        self.smooth = np.zeros(0, bool)
        self.kind = None                                   # "sphere", "cone", ... (for texture coordinates)
        self.edges = []
        self.materials = []
        self.key_blocks = []

    def set_geometry(self, verts, faces, kind=None):
        self.verts, self.faces, self.kind = verts, faces, kind
        self.smooth = np.zeros(len(faces), bool)

    @property
    def polygons(self):
        return _Polygons(self)

    def from_pydata(self, verts, edges, faces):
        self.verts = np.array(verts, np.float64).reshape(-1, 3)
        self.edges = [tuple(e) for e in edges]
        tris = []
        for f in faces:
            tris += [(f[0], f[i], f[i + 1]) for i in range(1, len(f) - 1)]
        self.faces = np.array(tris, np.int32).reshape(-1, 3)
        self.smooth = np.zeros(len(self.faces), bool)

    def update(self): pass


class BezierPoint:
    def __init__(self): self.co = (0.0, 0.0, 0.0)


class BezierPoints(list):
    def add(self, n): self.extend(BezierPoint() for _ in range(n))


class Spline:
    def __init__(self, kind):
        self.type = kind
        self.bezier_points = BezierPoints([BezierPoint()])


class SplineList(list):
    def new(self, kind):
        sp = Spline(kind)
        self.append(sp)
        return sp


class Curve(Base):
    def __init__(self, session, name):
        self._s = session
        self.name = name
        self.splines = SplineList()
        self.materials = []
        self.bevel_depth, self.bevel_resolution, self.resolution_u = 0.0, 4, 12


class CameraData(Base):
    def __init__(self, session, name):
        self._s = session
        self.name, self.lens, self.sensor_width = name, 50.0, 36.0
        self.clip_start, self.clip_end = 0.1, 100.0
        self.dof = Stub(session, "Camera.dof")


class LightData(Base):
    def __init__(self, session, name, kind):
        self._s = session
        self.name, self.type, self.energy, self.color = name, kind, 10.0, (1.0, 1.0, 1.0)


class Modifier:
    def __init__(self, name, kind): self.name, self.type = name, kind


class ModifierList(list):
    def new(self, name, type):
        m = Modifier(name, type)
        self.append(m)
        return m


class Constraint:
    def __init__(self, kind):
        self.type, self.name, self.target = kind, kind, None
        self.track_axis, self.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"


# ---------------------------------------------------------------- objects
class Object(Animatable):
    def __init__(self, session, name, data):
        self._s = session
        self._name = None
        self.name = name
        self.data = data
        self._location = Vector((0, 0, 0))
        self._rotation_euler = Euler((0, 0, 0))
        self._rotation_quaternion = Quaternion()
        self._scale = Vector((1, 1, 1))
        self.rotation_mode = "XYZ"
        self.parent = None
        self.users_collection = []
        self.modifiers = ModifierList()
        self.constraints = ConstraintList()
        self.display_type = "TEXTURED"
        session.objects.append(self)

    # --- name uniqueness, as in Blender (.001, .002 ...)
    @property
    def name(self): return self._name

    @name.setter
    def name(self, new):
        names = self._s.names
        names.discard(self._name)
        final, i = new, 0
        while final in names:
            i += 1
            final = f"{new}.{i:03d}"
        names.add(final)
        self._name = final

    @property
    def type(self):
        return {Mesh: "MESH", Curve: "CURVE", CameraData: "CAMERA", LightData: "LIGHT"}.get(type(self.data), "EMPTY")

    location = property(lambda s: s._location, lambda s, v: setattr(s, "_location", Vector(v)))
    scale = property(lambda s: s._scale, lambda s, v: setattr(s, "_scale", Vector(v)))
    rotation_euler = property(lambda s: s._rotation_euler,
                              lambda s, v: setattr(s, "_rotation_euler", Euler(v)))
    rotation_quaternion = property(lambda s: s._rotation_quaternion,
                                   lambda s, v: setattr(s, "_rotation_quaternion", Quaternion(v)))

    def local_matrix(self):
        """Local transform from the current property values (T @ R @ S)."""
        R = (rot_from_quat(self._rotation_quaternion._a) if self.rotation_mode == "QUATERNION"
             else rot_from_euler(self._rotation_euler._a))
        M = np.eye(4)
        M[:3, :3] = R * self._scale._a[None, :]
        M[:3, 3] = self._location._a
        return M

    @property
    def matrix_world(self):
        M = self.local_matrix()
        return Matrix((self.parent.matrix_world._m @ M) if self.parent else M)

    @matrix_world.setter
    def matrix_world(self, mat):
        local = mat._m if self.parent is None else np.linalg.inv(self.parent.matrix_world._m) @ mat._m
        loc, quat, sc = Matrix(local).decompose()
        self._location, self._scale = loc, sc
        if self.rotation_mode == "QUATERNION":
            self._rotation_quaternion = quat
        else:
            self._rotation_euler = Euler(euler_from_rot(local[:3, :3] / Matrix(local)._scale()))

    def shape_key_add(self, name="Key", from_mix=True):
        pts = [Point(v) for v in self.data.verts]
        key = ShapeKey(self._s, name, pts)
        self.data.key_blocks.append(key)
        return key


class ConstraintList(list):
    def new(self, type):
        c = Constraint(type)
        self.append(c)
        return c


# ---------------------------------------------------------------- collections
class CollObjects:
    def __init__(self, coll):
        self._coll, self._list = coll, []

    def link(self, obj):
        if obj not in self._list:
            self._list.append(obj)
            obj.users_collection.append(self._coll)

    def unlink(self, obj):
        if obj in self._list:
            self._list.remove(obj)
            obj.users_collection.remove(self._coll)

    def __iter__(self): return iter(list(self._list))
    def __len__(self): return len(self._list)
    def __contains__(self, o): return o in self._list


class CollChildren(list):
    def link(self, c): self.append(c)


class Collection:
    def __init__(self, name):
        self.name = name
        self.objects = CollObjects(self)
        self.children = CollChildren()


# ---------------------------------------------------------------- data / scene / ops
class DataBlocks:
    def __init__(self, session, factory):
        self._s, self._factory, self.items = session, factory, []

    def new(self, name, *args):
        item = self._factory(self._s, name, *args)
        self.items.append(item)
        return item

    def get(self, name, default=None):
        return next((i for i in self.items if i.name == name), default)

    def __iter__(self): return iter(list(self.items))
    def __len__(self): return len(self.items)


class ObjectBlocks(DataBlocks):
    def new(self, name, data):
        return Object(self._s, name, data)

    @property
    def items(self): return self._s.objects

    @items.setter
    def items(self, v): pass


class Data(Base):
    def __init__(self, session):
        self._s = session
        self.objects = ObjectBlocks(session, None)
        self.meshes = DataBlocks(session, Mesh)
        self.curves = DataBlocks(session, lambda s, n, kind="CURVE": Curve(s, n))
        self.materials = DataBlocks(session, Material)
        self.cameras = DataBlocks(session, CameraData)
        self.lights = DataBlocks(session, LightData)
        self.collections = DataBlocks(session, lambda s, n: Collection(n))
        self.screens = []
        self.images = ImageBlocks(session)


class Render(Base):
    def __init__(self, session):
        self._s = session
        self.resolution_x, self.resolution_y, self.resolution_percentage = 1920, 1080, 100
        self.fps, self.engine, self.filepath = 24, "BLENDER_EEVEE", ""
        self.use_motion_blur = False
        self.image_settings = Stub(session, "render.image_settings")


class World(Base):
    def __init__(self, session):
        self._s = session
        self.color = (0.05, 0.05, 0.05)


class Scene(Base):
    def __init__(self, session):
        self._s = session
        self.collection = Collection("Scene Collection")
        self.camera = None
        self.frame_start, self.frame_end, self.frame_current = 1, 250, 1
        self.render = Render(session)
        self.world = World(session)
        self.cycles = Stub(session, "scene.cycles")
        self.view_settings = Stub(session, "scene.view_settings")
        self.node_tree = Stub(session, "scene.node_tree")
        self.timeline_markers = Stub(session, "scene.timeline_markers")
        self.use_nodes = False

    def frame_set(self, frame, subframe=0.0): self.frame_current = int(frame)


class Context(Base):
    def __init__(self, session): self._s = session
    scene = property(lambda s: s._s.scene)
    object = property(lambda s: s._s.last_object)


class _Namespace(Base):
    def __init__(self, session, **funcs):
        self._s = session
        self.__dict__.update(funcs)


class Session:
    """Holds all state for one script run (so loading twice never mixes scenes)."""

    def __init__(self):
        self.objects, self.names, self.last_object = [], set(), None
        self.ignored = {}
        self.scene = Scene(self)
        self.data = Data(self)
        self.context = Context(self)

    def ignore(self, path):
        self.ignored[path] = self.ignored.get(path, 0) + 1

    # --- ops
    def _add_mesh(self, default_name, geometry, kw, kind=None):
        mesh = Mesh(self, default_name)
        mesh.set_geometry(*geometry, kind=kind)
        obj = Object(self, default_name, mesh)
        obj.location = Vector(kw.get("location", (0, 0, 0)))
        if "rotation" in kw:
            obj.rotation_euler = Euler(kw["rotation"])
        if "scale" in kw:
            obj.scale = Vector(kw["scale"])
        self.scene.collection.objects.link(obj)
        self.last_object = obj
        return {"FINISHED"}

    def _delete_all(self, **kw):
        for obj in list(self.objects):
            for c in list(obj.users_collection):
                c.objects.unlink(obj)
        self.objects.clear()
        self.names.clear()
        self.last_object = None
        return {"FINISHED"}

    def build_module(self):
        S = self
        mesh_ops = _Namespace(
            S,
            primitive_uv_sphere_add=lambda segments=32, ring_count=16, radius=1.0, **kw:
                S._add_mesh("Sphere", prim.uv_sphere(segments, ring_count, radius), kw, "sphere"),
            primitive_cone_add=lambda vertices=32, radius1=1.0, radius2=0.0, depth=2.0, **kw:
                S._add_mesh("Cone", prim.cone(vertices, radius1, radius2, depth), kw, "cone"),
            primitive_cylinder_add=lambda vertices=32, radius=1.0, depth=2.0, **kw:
                S._add_mesh("Cylinder", prim.cylinder(vertices, radius, depth), kw, "cylinder"),
            primitive_plane_add=lambda size=2.0, **kw: S._add_mesh("Plane", prim.plane(size), kw, "plane"),
            primitive_cube_add=lambda size=2.0, **kw: S._add_mesh("Cube", prim.cube(size), kw, "cube"),
        )
        obj_ops = _Namespace(S, select_all=lambda **kw: {"FINISHED"}, delete=S._delete_all)
        bpy = types.ModuleType("bpy")
        bpy.ops = _Namespace(S, mesh=mesh_ops, object=obj_ops)
        bpy.data, bpy.context = S.data, S.context
        bpy.types = Stub(S, "bpy.types")
        bpy.props = Stub(S, "bpy.props")
        return bpy


def build_mathutils_module():
    mu = types.ModuleType("mathutils")
    mu.Vector, mu.Euler, mu.Quaternion, mu.Matrix = Vector, Euler, Quaternion, Matrix
    return mu

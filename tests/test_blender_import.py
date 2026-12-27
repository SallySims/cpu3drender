import sys
import textwrap

import numpy as np
import pytest

from cpu3drender import Renderer, load_blender_scene

SCRIPT = textwrap.dedent('''
    import bpy, math
    from mathutils import Vector

    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 11
    scene.render.fps = 24
    scene.render.resolution_x, scene.render.resolution_y = 320, 180

    mat = bpy.data.materials.new('red'); mat.use_nodes = True
    bs = mat.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (0.8, 0.1, 0.1, 1)

    # static cube 5 m along Blender +Y (engine: -Z)
    bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 5, 0))
    cube = bpy.context.object; cube.name = 'Cube'; cube.data.materials.append(mat)
    # animated sphere with a child cone
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, location=(0, 5, 3))
    ball = bpy.context.object; ball.name = 'Ball'
    ball.location = (0, 5, 3); ball.keyframe_insert('location', frame=1)
    ball.location = (4, 5, 3); ball.keyframe_insert('location', frame=11)
    bpy.ops.mesh.primitive_cone_add(vertices=8, radius1=0.3, radius2=0, depth=1, location=(0, 5, 3))
    cone = bpy.context.object
    cone.parent = ball

    cam_data = bpy.data.cameras.new('cam'); cam_data.lens = 35
    cam = bpy.data.objects.new('cam', cam_data)
    scene.collection.objects.link(cam); scene.camera = cam
    cam.location = (0, -6, 2)
    target = bpy.data.objects.new('target', None)
    scene.collection.objects.link(target); target.location = (0, 5, 0)
    con = cam.constraints.new(type='TRACK_TO'); con.target = target
    con.track_axis = 'TRACK_NEGATIVE_Z'; con.up_axis = 'UP_Y'

    scene.cycles.samples = 64                 # unsupported: must be ignored, not crash
    scene.render.engine = 'CYCLES'
    cam_data.dof.use_dof = True
''')


@pytest.fixture
def anim(tmp_path):
    path = tmp_path / "scene.py"
    path.write_text(SCRIPT)
    return load_blender_scene(str(path), log=lambda *a: None)


def test_metadata_and_ignored_features_are_reported(anim):
    assert (anim.frame_start, anim.frame_end, anim.fps) == (1, 11, 24)
    assert (anim.width, anim.height) == (320, 180)
    assert any("cycles" in k for k in anim.s.ignored)
    assert "ignored" in anim.summary()


def test_real_bpy_modules_are_not_left_behind_in_sys_modules(anim):
    assert "bpy" not in sys.modules and "mathutils" not in sys.modules


def test_blender_z_up_becomes_engine_y_up(anim):
    arrays = anim.to_numpy(1)
    v = arrays["vertices"]
    cube = v[:8]                                   # the static cube is baked first
    # Blender (0, 5, 0)  ->  engine (0, 0, -5)
    assert np.allclose(cube.mean(0), [0, 0, -5], atol=1e-5)


def test_keyframes_move_the_ball_and_its_child_together(anim):
    n_static = len(anim.static_v)
    a, b = anim.evaluate(1)[0].vertices[n_static:], anim.evaluate(11)[0].vertices[n_static:]
    assert np.allclose(b - a, [4, 0, 0], atol=1e-4)      # +4 m along X, nothing else
    mid = anim.evaluate(6)[0].vertices[n_static:]
    assert np.allclose(mid - a, [2, 0, 0], atol=1e-3)    # symmetric easing hits the midpoint


def test_arrays_have_consistent_shapes(anim):
    d = anim.to_numpy(3)
    n_faces = len(d["faces"])
    assert d["colors"].shape == d["emission"].shape == (n_faces, 3)
    assert d["faces"].max() < len(d["vertices"])


def test_material_colour_is_read_and_converted_to_srgb(anim):
    scene, _ = anim.evaluate(1)
    expected = np.clip(np.array([0.8, 0.1, 0.1]), 0, 1) ** (1 / 2.2)
    assert np.allclose(scene.colors[0], expected, atol=1e-5)   # first face belongs to the cube


def test_track_to_camera_renders_the_cube_in_the_middle(anim):
    r = Renderer(160, 90, background=anim.background, exposure=1.8)
    scene, cam = anim.evaluate(1, 160 / 90)
    r.render(scene, np.eye(4, dtype=np.float32), cam)
    covered = (r.color != np.array(anim.background)).any(axis=2)
    ys, xs = np.nonzero(covered)
    assert covered.any()
    assert abs(xs.mean() - 80) < 30        # camera looks at the cube, so it is near centre

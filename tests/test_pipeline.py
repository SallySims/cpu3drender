import numpy as np
import pytest

from cpu3drender import Renderer, Scene, build_scene, fit_camera, rotation_y
from cpu3drender.math3d import Camera, look_at, perspective

BG = (18, 20, 28)


def render(scene, cam, cull="numba", size=(160, 90)):
    r = Renderer(*size, cull=cull, background=BG)
    r.render(scene, np.eye(4, dtype=np.float32), cam)
    return r.color


def test_cube_is_drawn_and_background_is_untouched_elsewhere():
    scene = build_scene("cube")
    img = render(scene, fit_camera(scene.radius, 160 / 90))
    covered = (img != np.array(BG)).any(axis=2)
    assert 0.05 < covered.mean() < 0.6
    assert (img[0, 0] == BG).all()


def test_numpy_and_numba_cull_paths_agree():
    scene = build_scene("sphere", 24)
    cam = fit_camera(scene.radius, 160 / 90)
    assert np.array_equal(render(scene, cam, "numba"), render(scene, cam, "numpy"))


def test_triangle_crossing_the_camera_plane_is_clipped_not_dropped():
    # A huge ground quad with vertices behind the camera must still show up.
    v = np.array([[-100, -1, -100], [100, -1, -100], [100, -1, 100], [-100, -1, 100]], np.float32)
    f = np.array([[0, 2, 1], [0, 3, 2]], np.int32)       # normal +Y
    scene = Scene(v, f, np.tile([0.2, 0.8, 0.2], (2, 1)))
    view = look_at((0, 1, 0), (0, 1, -1))
    cam = Camera((perspective(60, 160 / 90, 0.1, 500) @ view).astype(np.float32), 0.1)
    img = render(scene, cam)
    bottom = (img[-10:] != np.array(BG)).any(axis=2)
    assert bottom.mean() > 0.95


def test_nearer_surface_hides_farther_one():
    v = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0],
                  [-1, -1, -1], [1, -1, -1], [0, 1, -1]], np.float32)
    f = np.array([[0, 1, 2], [3, 4, 5]], np.int32)       # both face +Z
    colors = np.array([[1, 0, 0], [0, 0, 1]], np.float32)  # near = red, far = blue
    scene = Scene(v, f, colors)
    view = look_at((0, 0, 4), (0, 0, 0))
    cam = Camera((perspective(45, 160 / 90, 0.1, 50) @ view).astype(np.float32), 0.1)
    img = render(scene, cam).astype(int)
    centre = img[45, 80]
    assert centre[0] > centre[2]                           # red wins over blue

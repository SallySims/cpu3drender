"""The 'full' quality mode: smooth shading, highlights, lights, shadows, fog, textures, AA, picking."""
import numpy as np
import pytest

from cpu3drender import Environment, Light, Renderer, Scene
from cpu3drender.math3d import Camera, look_at, perspective
from cpu3drender.scene import make_cube, make_sphere

I4 = np.eye(4, dtype=np.float32)
BG = (30, 40, 60)


def cam(eye=(0, 1.5, 6), target=(0, 0, 0), aspect=16 / 9):
    return Camera((perspective(40, aspect, 0.1, 100) @ look_at(eye, target)).astype(np.float32), 0.1)


def sun_env(color=0.9, ambient=0.1, **kw):
    return Environment([Light("sun", (0.3, 0.9, 0.5), np.full(3, color))],
                       ambient=np.full(3, ambient, np.float32), **kw)


def full(scene, env=None, size=(320, 180), **kw):
    r = Renderer(*size, background=BG, quality="full", env=env or sun_env(), **kw)
    r.render(scene, I4, cam())
    return r


def test_smooth_sphere_is_smoother_than_flat_sphere():
    smooth = make_sphere(24, 48)
    flat = Scene(smooth.vertices, smooth.faces, smooth.colors, smooth=np.zeros(len(smooth.faces), bool))
    def roughness(scene):
        img = full(scene).color.astype(float).mean(axis=2)
        inside = img != np.mean(BG)
        gx = np.abs(np.diff(img, axis=1))[inside[:, 1:] & inside[:, :-1]]
        return np.percentile(gx, 99)                       # biggest brightness steps across the surface
    assert roughness(smooth) < roughness(flat)


def test_specular_highlight_adds_a_bright_spot():
    s = make_sphere(32, 64)
    dull = np.full((len(s.faces), 3), 0.25, np.float32)           # dark base colour: a highlight stands out
    matte = Scene(s.vertices, s.faces, dull, smooth=s.smooth, spec=np.tile([48, 0.0, 0], (len(s.faces), 1)))
    glossy = Scene(s.vertices, s.faces, dull, smooth=s.smooth, spec=np.tile([64, 0.9, 0], (len(s.faces), 1)))
    assert int(full(glossy).color.max()) > int(full(matte).color.max()) + 60


def test_point_light_lights_nearby_surface_more_than_far_surface():
    v = np.array([[-20, 0, -20], [20, 0, -20], [20, 0, 20], [-20, 0, 20]], np.float32)
    ground = Scene(v, np.array([[0, 2, 1], [0, 3, 2]], np.int32), np.full((2, 3), 0.8, np.float32))
    env = Environment([Light("point", (0, 1.0, 0), np.array([2.0, 2.0, 2.0]))], ambient=np.full(3, 0.02, np.float32))
    r = Renderer(320, 180, background=BG, quality="full", env=env)
    r.render(ground, I4, cam((0, 6, 12), (0, 0, 0)))
    img = r.color.astype(float).mean(axis=2)
    ground = img != np.mean(BG)
    near_light = img[ground].max()                      # the bright pool under the light
    far_side = img[150:175, 2:30].mean()                # bottom-left corner: same ground, ~12 m from the light
    assert near_light > far_side * 3


def test_shadow_darkens_the_ground_under_an_object():
    cube, sphere = make_cube(), make_sphere(24, 48)
    v = np.array([[-8, -1, -8], [8, -1, -8], [8, -1, 8], [-8, -1, 8]], np.float32)
    n = len(v)
    verts = np.concatenate([v, sphere.vertices + np.array([0, 0.6, 0], np.float32)])
    faces = np.concatenate([np.array([[0, 2, 1], [0, 3, 2]], np.int32), sphere.faces + n])
    colors = np.full((len(faces), 3), 0.7, np.float32)
    scene = Scene(verts, faces, colors, smooth=np.r_[np.zeros(2, bool), np.ones(len(sphere.faces), bool)])
    lit = full(scene, sun_env(shadows=False), shadow_size=512).color.astype(float)
    shadowed = full(scene, sun_env(shadows=True), shadow_size=512).color.astype(float)
    assert (shadowed.sum(axis=2) < lit.sum(axis=2) - 15).sum() > 200      # a patch of ground got darker
    assert np.abs(shadowed - lit).max() > 20


def test_fog_pulls_distant_pixels_toward_the_fog_colour():
    scene = make_sphere(16, 32)
    env_clear = sun_env()
    env_fog = sun_env(fog_color=np.array([1.0, 1.0, 1.0], np.float32), fog_density=0.5)
    clear, fogged = full(scene, env_clear).color.astype(float), full(scene, env_fog).color.astype(float)
    covered = (clear != np.array(BG)).any(axis=2)
    assert fogged[covered].mean() > clear[covered].mean() + 20


def test_texture_is_sampled_with_uv_coordinates():
    v = np.array([[-2, -1, 0], [2, -1, 0], [2, 1, 0], [-2, 1, 0]], np.float32)
    f = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    tex = np.zeros((1, 64, 64, 3), np.uint8)
    tex[0, :, :32] = (255, 0, 0)          # left half red
    tex[0, :, 32:] = (0, 0, 255)          # right half blue
    uv = np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]]], np.float32)
    scene = Scene(v, f, np.ones((2, 3), np.float32), uv=uv, tex_id=np.zeros(2, np.int16), textures=tex)
    env = Environment([Light("sun", (0, 0, 1), np.full(3, 1.0))], ambient=np.full(3, 0.0, np.float32))
    r = Renderer(320, 180, background=BG, quality="full", env=env)
    r.render(scene, I4, cam((0, 0, 7), (0, 0, 0)))
    left, right = r.color[90, 110].astype(int), r.color[90, 210].astype(int)
    assert left[0] > 150 > left[2] and right[2] > 150 > right[0]


def test_anti_aliasing_softens_edges_without_changing_size():
    scene = make_cube()
    aliased = full(scene, size=(200, 120)).color.astype(float)
    smooth = full(scene, size=(200, 120), ssaa=2).color.astype(float)
    assert aliased.shape == smooth.shape == (120, 200, 3)
    assert len(np.unique(smooth[..., 0])) > len(np.unique(aliased[..., 0]))     # extra in-between shades


def test_picking_returns_the_object_under_a_pixel():
    a, b = make_sphere(16, 32), make_cube()
    verts = np.concatenate([a.vertices + np.array([-2.5, 0, 0], np.float32), b.vertices * 0.9 + np.array([2.5, 0, 0], np.float32)])
    faces = np.concatenate([a.faces, b.faces + len(a.vertices)])
    ids = np.r_[np.full(len(a.faces), 7), np.full(len(b.faces), 9)]
    scene = Scene(verts, faces, np.ones((len(faces), 3), np.float32), obj_id=ids)
    r = Renderer(320, 180, background=BG, quality="fast")
    r.render(scene, I4, cam((0, 0, 9), (0, 0, 0)), pick_only=True)
    assert r.pick(100, 90) == 7 and r.pick(220, 90) == 9 and r.pick(160, 5) == -1
    assert set(np.unique(r.id_buffer())) == {-1, 7, 9}


def test_near_plane_clipping_keeps_texture_and_smooth_normals_valid():
    # a big ground quad passing the camera: clipped triangles must still shade without errors or holes
    v = np.array([[-50, -1, -50], [50, -1, -50], [50, -1, 50], [-50, -1, 50]], np.float32)
    ground = Scene(v, np.array([[0, 2, 1], [0, 3, 2]], np.int32), np.full((2, 3), 0.6, np.float32),
                   smooth=np.ones(2, bool))
    r = Renderer(160, 90, background=BG, quality="full", env=sun_env())
    c = Camera((perspective(60, 16 / 9, 0.1, 500) @ look_at((0, 1, 0), (0, 1, -1))).astype(np.float32), 0.1)
    r.render(ground, I4, c)
    bottom = (r.color[-10:] != np.array(BG)).any(axis=2)
    assert bottom.mean() > 0.95

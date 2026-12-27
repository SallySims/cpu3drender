"""Drive the live viewer / editor with simulated events (no window needed)."""
import contextlib
import io
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from cpu3drender import load_blender_scene
from cpu3drender.viewer import ViewerApp
from scenes import RICH


def _load(tmp_path):
    p = tmp_path / "rich.py"
    p.write_text(RICH)
    return load_blender_scene(str(p), log=lambda *a: None)


@pytest.fixture
def app(tmp_path):
    a = ViewerApp(_load(tmp_path), (640, 360), headless=True, start_scale=1.0, edits_path=tmp_path / "rich.edits.json")
    a.adaptive = False
    a.render()
    return a


def key(app, k, mod=0):
    return app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=k, mod=mod))


def mouse(app, kind, pos, button=1, rel=(0, 0)):
    t = {"down": pygame.MOUSEBUTTONDOWN, "up": pygame.MOUSEBUTTONUP, "move": pygame.MOUSEMOTION}[kind]
    ev = pygame.event.Event(t, pos=pos, button=button, rel=rel, buttons=(0, 0, 0))
    app.handle_event(ev)


def click(app, pos, button=1):
    mouse(app, "down", pos, button)
    mouse(app, "up", pos, button)


def pixel_of(app, name):
    """Window pixel that shows the named object (found through the id buffer)."""
    oid = app.src._by_name[name]
    ys, xs = np.nonzero(app.renderer.id_buffer() == oid)
    assert len(xs), f"{name} is not visible"
    i = len(xs) // 2
    return int(xs[i] * app.size[0] / app.renderer.W), int(ys[i] * app.size[1] / app.renderer.H)


def test_playback_advances_and_wraps(app):
    app.frame, app.playing = 24.0, True
    app.update(2 / 24)
    assert app.cur_frame == 1 or app.cur_frame == app.src.frame_start     # wrapped round to the start
    key(app, pygame.K_SPACE)
    assert app.playing is False


def test_arrow_keys_home_end_and_timeline_scrub(app):
    key(app, pygame.K_END); assert app.cur_frame == app.src.frame_end
    key(app, pygame.K_HOME); assert app.cur_frame == app.src.frame_start
    key(app, pygame.K_RIGHT, pygame.KMOD_SHIFT); assert app.cur_frame == app.src.frame_start + 10
    click(app, (app.size[0] // 2, app.size[1] - 5))                         # click in the middle of the timeline
    assert abs(app.cur_frame - 13) <= 1


def test_click_selects_the_object_under_the_cursor(app):
    click(app, pixel_of(app, "Cube"))
    assert app.src.object_name(app.sel) == "Cube"
    click(app, pixel_of(app, "Ball"))
    assert app.src.object_name(app.sel) == "Ball"


def test_grab_with_axis_lock_moves_only_that_axis_and_enter_accepts(app):
    click(app, pixel_of(app, "Cube"))
    cube = app.src.objects[app.sel]
    before = np.array(cube.location)
    app._mouse = np.array([320.0, 180.0])
    key(app, pygame.K_g); assert app.mode == "grab"
    key(app, pygame.K_x)
    mouse(app, "move", (420, 180))
    key(app, pygame.K_RETURN)
    after = np.array(cube.location)
    assert app.mode is None
    assert abs(after[0] - before[0]) > 0.2 and np.allclose(after[1:], before[1:], atol=1e-9)


def test_escape_cancels_a_transform(app):
    click(app, pixel_of(app, "Cube"))
    cube = app.src.objects[app.sel]
    before = list(cube.location), list(cube.scale)
    app._mouse = np.array([320.0, 180.0])
    key(app, pygame.K_s); mouse(app, "move", (400, 180)); assert list(cube.scale) != before[1]
    key(app, pygame.K_ESCAPE)
    assert app.mode is None and np.allclose(cube.scale, before[1]) and np.allclose(cube.location, before[0])


def test_rotate_changes_rotation_about_z_by_default(app):
    click(app, pixel_of(app, "Cube"))
    cube = app.src.objects[app.sel]
    app._mouse = np.array([320.0, 180.0])
    key(app, pygame.K_r); mouse(app, "move", (380, 180)); key(app, pygame.K_RETURN)
    rx, ry, rz = cube.rotation_euler
    assert abs(rz) > 0.1 and abs(rx) < 1e-6 and abs(ry) < 1e-6


def test_keyframe_insert_then_delete_leaves_the_object_where_it_was(app):
    click(app, pixel_of(app, "Cube"))
    oid = app.sel
    loc = app.src.transform_of(oid, app.cur_frame)["location"].copy()
    key(app, pygame.K_i)
    assert app.src.objects[oid].animation_data is not None
    key(app, pygame.K_i, pygame.KMOD_ALT)
    assert np.allclose(app.src.transform_of(oid, app.cur_frame)["location"], loc)     # no stray empty curve resetting it to 0
    assert not any(not fc.keyframe_points for fc in app.src.objects[oid].animation_data.action.fcurves)


def test_moving_an_animated_object_keys_it_at_the_current_frame(app):
    click(app, pixel_of(app, "Ball"))
    oid = app.sel
    app.frame = 12.0
    app._mouse = np.array([320.0, 180.0])
    key(app, pygame.K_g); key(app, pygame.K_z); mouse(app, "move", (320, 120)); key(app, pygame.K_RETURN)
    z12 = app.src.transform_of(oid, 12)["location"][2]
    z1 = app.src.transform_of(oid, 1)["location"][2]
    assert abs(z1 - 1.0) < 1e-6 and z12 > 2.0                    # frame 1 untouched, frame 12 now moved (autokey)


def test_colour_slider_recolours_only_the_selected_object(app):
    click(app, pixel_of(app, "Cube"))
    ground_before = app.src.get_color(app.src._by_name["Ground"])
    app.render(); app.draw()
    rect = app._panel_rects["sliders"][1]                        # green bar
    click(app, (rect.x + rect.w - 2, rect.y + 5))
    assert app.src.get_color(app.sel)[1] > 0.95
    assert app.src.get_color(app.src._by_name["Ground"]) == ground_before


def test_save_and_reload_edits_roundtrip(app, tmp_path):
    click(app, pixel_of(app, "Cube"))
    app.src.set_transform(app.sel, 1, location=(1.5, 6.0, 1.0), scale=(2, 2, 2))
    app.src.set_color(app.sel, (0.1, 0.9, 0.2))
    key(app, pygame.K_s, pygame.KMOD_CTRL)
    assert (tmp_path / "rich.edits.json").exists()
    fresh = _load(tmp_path)
    assert fresh.load_edits(tmp_path / "rich.edits.json") == 1
    o = fresh.objects[fresh._by_name["Cube"]]
    assert np.allclose(o.location, (1.5, 6.0, 1.0)) and np.allclose(o.scale, (2, 2, 2))
    assert np.allclose(fresh.get_color(fresh._by_name["Cube"]), (0.1, 0.9, 0.2), atol=1e-3)


def test_free_camera_orbit_changes_the_picture_and_tab_toggles(app):
    base = app.renderer.color.copy()
    mouse(app, "down", (300, 150), 3)
    mouse(app, "move", (380, 150), 3, rel=(80, 0))
    mouse(app, "up", (380, 150), 3)
    assert app.free_cam
    app.render()
    assert np.abs(app.renderer.color.astype(int) - base.astype(int)).mean() > 1.0
    key(app, pygame.K_TAB); assert not app.free_cam


def test_draw_shows_panel_and_outline_for_a_selection(app):
    plain = pygame.surfarray.array3d(app.draw()).astype(int)
    click(app, pixel_of(app, "Cube"))
    app.render()
    selected = pygame.surfarray.array3d(app.draw()).astype(int)
    px = app.size[0] - 150, 60                                       # inside the properties panel
    assert tuple(selected[px]) != tuple(plain[px])
    assert ((selected == (255, 170, 0)).all(axis=2)).sum() > 50       # orange outline pixels


def test_quality_toggle_and_resolution_keys(app):
    key(app, pygame.K_q); assert app.quality == "fast"
    app.render(); click(app, pixel_of(app, "Ball")) if False else None
    key(app, pygame.K_q); assert app.quality == "full"
    key(app, pygame.K_3); assert (app.renderer.W, app.renderer.H) == (int(640 * 0.35), int(360 * 0.35))

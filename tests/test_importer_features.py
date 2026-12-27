import numpy as np
import pytest

from cpu3drender import load_blender_scene
from scenes import RICH


@pytest.fixture
def anim(tmp_path):
    p = tmp_path / "rich.py"
    p.write_text(RICH)
    return load_blender_scene(str(p), log=lambda *a: None)


def test_lights_fog_textures_and_smooth_flags_are_imported(anim):
    env = anim.environment(1)
    assert [l.kind for l in env.lights] == ["sun", "point"] and env.shadows
    assert env.fog_density == pytest.approx(0.02)
    assert len(anim.textures) == 1
    scene, _ = anim.evaluate(1)
    ball = anim._by_name["Ball"]
    assert scene.smooth[scene.obj_id == ball].all()
    assert not scene.smooth[scene.obj_id == anim._by_name["Cube"]].any()
    assert (scene.tex_id[scene.obj_id == ball] == 0).all() and (scene.tex_id[scene.obj_id == anim._by_name["Cube"]] == -1).all()


def test_fog_volume_box_is_not_drawn(anim):
    assert "Haze" not in anim._by_name


def test_material_roughness_controls_the_highlight(anim):
    scene, _ = anim.evaluate(1)
    glossy = scene.spec[scene.obj_id == anim._by_name["Ball"]]       # roughness 0.2
    matte = scene.spec[scene.obj_id == anim._by_name["Cube"]]        # roughness 0.5
    assert glossy[0, 0] > matte[0, 0] and glossy[0, 1] > matte[0, 1]


def test_point_light_position_is_in_engine_coordinates(anim):
    p = [l for l in anim.environment(1).lights if l.kind == "point"][0]
    assert np.allclose(p.vec, [0, 1, -2], atol=1e-5)                  # Blender (0, 2, 1) -> engine (x, z, -y)


def test_sun_direction_points_toward_the_light(anim):
    sun = anim.environment(1).lights[0]
    assert sun.vec[1] > 0.5                                           # the light is high above the scene


def test_every_face_has_an_object_id_for_picking(anim):
    scene, _ = anim.evaluate(1)
    assert set(np.unique(scene.obj_id)) == set(range(anim.n_objects))

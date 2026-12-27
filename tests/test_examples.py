"""Every example scene in examples/ must load and render."""
from pathlib import Path

import numpy as np
import pytest

from cpu3drender import Renderer, load_blender_scene

ROOT = Path(__file__).resolve().parents[1]
SCENES = [p for p in sorted((ROOT / "examples").rglob("*.py")) if "import bpy" in p.read_text(encoding="utf-8")]


@pytest.mark.parametrize("script", SCENES, ids=lambda p: p.parent.name)
def test_example_scene_loads_and_renders(script):
    anim = load_blender_scene(str(script), log=lambda *a: None)
    mid = (anim.frame_start + anim.frame_end) // 2
    r = Renderer(160, 90, background=anim.background, exposure=anim.exposure, quality="full", shadow_size=256)
    scene, cam = anim.evaluate(mid, 160 / 90)
    r.render(scene, np.eye(4, dtype=np.float32), cam, env=anim.environment(mid))
    covered = (r.color != np.array(anim.background, np.uint8)).any(axis=2).mean()
    assert covered > 0.02, f"{script.name} rendered an empty picture"


def test_there_are_example_scenes():
    assert len(SCENES) >= 2

import numpy as np
import pytest

from cpu3drender import primitives as prim
from cpu3drender.fcurve import FCurve


def outward_fraction(v, f):
    v0, v1, v2 = (v[f[:, i]] for i in range(3))
    n = np.cross(v1 - v0, v2 - v0)
    c = (v0 + v1 + v2) / 3
    good = np.linalg.norm(n, axis=1) > 1e-9
    return (np.einsum("ij,ij->i", n[good], c[good] - v.mean(0)) > 0).mean()


@pytest.mark.parametrize("seg,rings", [(20, 12), (14, 8), (32, 16)])
def test_uv_sphere_matches_blender_triangle_count_and_faces_outward(seg, rings):
    v, f = prim.uv_sphere(seg, rings)
    assert len(f) == 2 * seg * (rings - 1)
    assert outward_fraction(v, f) == 1.0


@pytest.mark.parametrize("make", [
    lambda: prim.cone(9, 1.0, 0.0, 2.0),
    lambda: prim.cone(9, 1.0, 0.5, 2.0),
    lambda: prim.cylinder(12, 1.0, 3.0),
    lambda: prim.cube(2.0),
])
def test_convex_primitives_face_outward(make):
    v, f = make()
    assert outward_fraction(v, f) == 1.0


def test_tube_faces_point_away_from_centreline():
    line = prim.bezier_auto_polyline([(0, 0, .1), (-.2, 0, .43), (-.15, 0, 1.02), (.02, 0, 1.58)], 24)
    v, f = prim.tube(line, 0.05, 12)
    v0, v1, v2 = (v[f[:, i]] for i in range(3))
    n = np.cross(v1 - v0, v2 - v0)
    c = (v0 + v1 + v2) / 3
    nearest = np.linalg.norm(c[:, None] - line[None], axis=2).argmin(1)
    assert (np.einsum("ij,ij->i", n, c - line[nearest]) > 0).all()


def test_fcurve_holds_ends_and_eases_between_keys():
    fc = FCurve("scale", 0)
    for frame, value in [(1, 0.0), (11, 1.0)]:
        fc.insert(frame, value)
    assert fc.evaluate(-5) == 0.0 and fc.evaluate(99) == 1.0
    assert fc.evaluate(6) == pytest.approx(0.5)
    assert fc.evaluate(2) < 0.1            # ease-in: slower than linear (which would give 0.1)

"""Headless benchmark: per-stage timings, optional PNG and MP4 output."""
import argparse
from time import perf_counter

import numpy as np

from . import Renderer, build_scene, fit_camera, rotation_y
from .pipeline import STAGES


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--scene", default="sphere", choices=["cube", "sphere", "field"])
    p.add_argument("--res", type=int, default=64, help="sphere latitude segments")
    p.add_argument("--instances", type=int, default=1, help="field is k x k spheres")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    p.add_argument("--tile", type=int, default=16)
    p.add_argument("--cull", default="numba", choices=["numba", "numpy"])
    p.add_argument("--quality", default="fast", choices=["fast", "full"], help="full = smooth shading, lights, shadows")
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--save", help="save the last frame as PNG")
    p.add_argument("--video", help="write all frames to this MP4")
    a = p.parse_args(argv)

    scene = build_scene(a.scene, a.res, a.instances)
    cam = fit_camera(scene.radius, a.width / a.height)
    r = Renderer(a.width, a.height, a.tile, cull=a.cull, quality=a.quality)
    print(f"scene={a.scene}  triangles={scene.n_tris:,}  vertices={len(scene.vertices):,}  "
          f"frame={a.width}x{a.height}  tile={a.tile}  cull={a.cull}")

    print("warming up (first run compiles Numba kernels)...")
    t0 = perf_counter()
    for i in range(2):
        r.render(scene, rotation_y(0.0), cam)
    print(f"  warm-up took {perf_counter() - t0:.1f}s")

    writer = None
    if a.video:
        import imageio.v2 as imageio
        writer = imageio.get_writer(a.video, fps=30)

    totals = {s: 0.0 for s in STAGES}
    for i in range(a.frames):
        t, stats = r.render(scene, rotation_y(i * 0.05), cam)
        for s in STAGES:
            totals[s] += t[s]
        if writer:
            writer.append_data(r.color.copy())
    if writer:
        writer.close()

    frame_ms = sum(totals.values()) / a.frames * 1000
    print(f"\nvisible triangles (last frame): {stats['tris_visible']:,} of {stats['tris_total']:,}")
    print(f"tile entries (last frame):      {stats['tile_entries']:,}\n")
    print(f"{'stage':<10}{'ms/frame':>10}{'share':>8}")
    for s in STAGES:
        ms = totals[s] / a.frames * 1000
        print(f"{s:<10}{ms:>10.2f}{ms / frame_ms:>8.0%}")
    print(f"{'total':<10}{frame_ms:>10.2f}   -> {1000 / frame_ms:.1f} FPS")

    if a.save:
        from PIL import Image
        Image.fromarray(r.color).save(a.save)
        print(f"saved {a.save}")


if __name__ == "__main__":
    main()

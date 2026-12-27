"""Render a Blender scene script on the CPU, without Blender.

  cpu3drender-blender scene.py --frame 35 --save f35.png
  cpu3drender-blender scene.py --scale 0.5 --video preview.mp4
  cpu3drender-blender scene.py --frame 35 --export-npz f35.npz
"""
import argparse
from time import perf_counter

import numpy as np

from . import Renderer, load_blender_scene
from .pipeline import STAGES


def parse_frames(spec, anim):
    if spec is None:
        return list(range(anim.frame_start, anim.frame_end + 1))
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(spec)]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("script", help="Blender Python scene script")
    p.add_argument("--scale", type=float, default=0.5, help="fraction of the scene's resolution")
    p.add_argument("--frames", help="e.g. 1-120 (default: the scene's range)")
    p.add_argument("--frame", help="single frame number (shortcut)")
    p.add_argument("--quality", default="full", choices=["fast", "full"],
                   help="full = smooth shading, lights, shadows, fog, textures; fast = flat colours (quickest)")
    p.add_argument("--ssaa", type=int, default=1, help="anti-aliasing: 2 renders at double size and averages (4x slower)")
    p.add_argument("--shadow-size", type=int, default=2048, help="shadow map resolution")
    p.add_argument("--no-shadows", action="store_true")
    p.add_argument("--exposure", type=float, default=None, help="brightness (default: chosen from the scene)")
    p.add_argument("--tile", type=int, default=16)
    p.add_argument("--save", help="PNG for the last rendered frame")
    p.add_argument("--video", help="write all rendered frames to an MP4")
    p.add_argument("--export-npz", help="save the last frame's scene arrays to .npz")
    a = p.parse_args(argv)

    anim = load_blender_scene(a.script, log=print)
    print("\n" + anim.summary())
    W, H = max(16, int(anim.width * a.scale)), max(16, int(anim.height * a.scale))
    frames = parse_frames(a.frame or a.frames, anim)
    print(f"rendering {len(frames)} frame(s) at {W}x{H}\n")

    exposure = a.exposure if a.exposure is not None else (anim.exposure if a.quality == "full" else 1.8)
    r = Renderer(W, H, a.tile, light=anim.light_dir, background=anim.background, exposure=exposure,
                 quality=a.quality, ssaa=a.ssaa, shadow_size=a.shadow_size)

    def draw(f):
        t0 = perf_counter()
        scene, cam = anim.evaluate(f, W / H)
        env = anim.environment(f) if a.quality == "full" else None
        if env is not None and a.no_shadows:
            env.shadows = False
        t_eval = perf_counter() - t0
        t, stats = r.render(scene, np.eye(4, dtype=np.float32), cam, env=env)
        return t, stats, t_eval

    draw(frames[0])                                       # warm-up (compiles kernels)

    writer = None
    if a.video:
        import imageio.v2 as imageio
        writer = imageio.get_writer(a.video, fps=anim.fps, macro_block_size=2)

    totals = {s: 0.0 for s in ("evaluate",) + STAGES}
    t_all = perf_counter()
    for f in frames:
        t, stats, t_eval = draw(f)
        totals["evaluate"] += t_eval
        for s in STAGES:
            totals[s] += t[s]
        if writer:
            writer.append_data(r.color.copy())
    wall = perf_counter() - t_all
    if writer:
        writer.close()

    n = len(frames)
    frame_ms = sum(totals.values()) / n * 1000
    print(f"{'stage':<10}{'ms/frame':>10}{'share':>8}")
    for s, v in totals.items():
        print(f"{s:<10}{v / n * 1000:>10.2f}{v / n * 1000 / frame_ms:>8.0%}")
    print(f"{'total':<10}{frame_ms:>10.2f}   -> {1000 / frame_ms:.1f} FPS")
    print(f"\n{n} frames in {wall:.2f}s wall time "
          f"({n / anim.fps:.1f}s of footage at {anim.fps} fps)"
          f"{'  [includes MP4 encoding]' if writer else ''}")
    print(f"last frame: {stats['tris_visible']:,} of {stats['tris_total']:,} triangles visible, "
          f"{stats['tris_clipped']} clipped at near plane")

    if a.save:
        from PIL import Image
        Image.fromarray(r.color).save(a.save)
        print(f"saved {a.save}")
    if a.export_npz:
        arrays = anim.to_numpy(frames[-1])
        np.savez_compressed(a.export_npz, **{k: v for k, v in arrays.items() if v is not None})
        print(f"saved {a.export_npz}: " + ", ".join(f"{k}{v.shape}" for k, v in arrays.items() if v is not None))


if __name__ == "__main__":
    main()

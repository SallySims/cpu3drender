"""cpu3drender-view: live viewer and scene editor."""
import argparse
from pathlib import Path


def main(argv=None):
    try:
        import pygame  # noqa: F401
    except ImportError:
        raise SystemExit("The live viewer needs pygame: pip install 'cpu3drender[viewer]'")
    p = argparse.ArgumentParser(description="Live viewer and editor for Blender scene scripts and built-in scenes.")
    p.add_argument("script", nargs="?", help="Blender scene script (.py) to play and edit")
    p.add_argument("--scene", default=None, choices=["cube", "sphere", "field"], help="built-in demo scene instead of a script")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--quality", default="full", choices=["fast", "full"])
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--instances", type=int, default=1)
    p.add_argument("--no-shadows", action="store_true")
    p.add_argument("--edits", help="edits file to load/save (default: <script>.edits.json)")
    a = p.parse_args(argv)
    from .viewer import StaticSource, ViewerApp
    if a.script:
        from .blender import load_blender_scene
        src = load_blender_scene(a.script, log=lambda *x: None)
        print(src.summary())
        edits = a.edits or str(Path(a.script).with_suffix(".edits.json"))
    else:
        from .scene import build_scene
        src, edits = StaticSource(build_scene(a.scene or "sphere", a.res, a.instances)), None
    ViewerApp(src, (a.width, a.height), quality=a.quality, edits_path=edits, shadows=not a.no_shadows).run()


if __name__ == "__main__":
    main()

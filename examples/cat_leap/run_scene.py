"""Render scene1.py with the installed cpu3drender package: a PNG, an MP4 (and open the viewer if you like).

Put this file in the SAME folder as scene1.py and run it (VS Code's play button is fine).
The picture and the video are saved next to the script.
"""
from pathlib import Path
import numpy as np
from cpu3drender import load_blender_scene, Renderer

# Folder of this file; if you paste the code into a notebook cell, set the folder yourself, e.g.
#   HERE = Path(r"G:\My Drive\MyProjects\Software\3d&Animations")
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
SCRIPT = HERE / "scene1.py"
PREVIEW_FRAME = 56          # which frame to save as a picture
WIDTH, HEIGHT = 960, 540    # use 1920, 1080 for full HD (slower)
ANTI_ALIAS = 1              # 2 = smoother edges, 4x slower

if not SCRIPT.exists():
    raise FileNotFoundError(f"scene1.py not found in {HERE} - put run_scene.py and scene1.py in the same folder.")

anim = load_blender_scene(str(SCRIPT))               # runs the script under a fake Blender
print(anim.summary())

r = Renderer(WIDTH, HEIGHT, background=anim.background, exposure=anim.exposure,
             quality="full", ssaa=ANTI_ALIAS, shadow_size=2048)
I = np.eye(4, dtype=np.float32)

def render(frame):
    scene, cam = anim.evaluate(frame, WIDTH / HEIGHT)
    r.render(scene, I, cam, env=anim.environment(frame))
    return r.color.copy()

from PIL import Image
Image.fromarray(render(PREVIEW_FRAME)).save(HERE / f"scene1_frame{PREVIEW_FRAME}.png")
print(f"saved scene1_frame{PREVIEW_FRAME}.png")

import imageio.v2 as imageio
with imageio.get_writer(HERE / "scene1.mp4", fps=anim.fps, macro_block_size=2) as w:
    for f in range(anim.frame_start, anim.frame_end + 1):
        w.append_data(render(f))
        if f % 20 == 0:
            print(f"  rendered frame {f}/{anim.frame_end}")
print("saved scene1.mp4")

# To play it live and edit it (click objects, move them, keyframe them), run in a terminal:
#     cpu3drender-view scene1.py

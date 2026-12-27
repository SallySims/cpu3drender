# cpu3drender

[![PyPI](https://img.shields.io/pypi/v/cpu3drender)](https://pypi.org/project/cpu3drender/)
[![tests](https://github.com/SallySims/cpu3drender/actions/workflows/tests.yml/badge.svg)](https://github.com/SallySims/cpu3drender/actions)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

![Flat colours (v0.1) versus the full-quality renderer (v0.2)](https://raw.githubusercontent.com/SallySims/cpu3drender/main/docs/before_after.png)

A CPU-only 3D renderer, live viewer and scene editor written in Python (NumPy + Numba). The scene is stored
as flat columns of numbers (struct-of-arrays), culled and binned into screen tiles, then rasterised in
parallel across all cores. No GPU, no Blender needed.

It can **run Blender-style scene scripts** (`import bpy ...`) under a small `bpy` emulator, play them back
live, let you edit them, and turn them into NumPy arrays, pictures and videos.

## Install
    pip install cpu3drender                # core: numpy + numba
    pip install "cpu3drender[video]"       # + MP4 / PNG output (imageio, ffmpeg, pillow)
    pip install "cpu3drender[viewer]"      # + live viewer and editor window (pygame)
    pip install "cpu3drender[all]"         # everything

The first run is slow because Numba compiles the rendering kernels; later runs are fast.

## Live viewer and editor
    cpu3drender-view my_scene.py           # play, scrub, orbit, select, move, keyframe, recolour, save
    cpu3drender-view --scene sphere        # built-in demo scene

| Input | Action |
|---|---|
| SPACE, LEFT / RIGHT, HOME / END | play / pause, step a frame (SHIFT = 10), jump to start / end |
| drag the timeline | scrub |
| left click | select the object under the cursor (outlined in orange) |
| G / R / S, then X / Y / Z | move / rotate / scale, optionally locked to a Blender axis; click or ENTER accepts, ESC cancels |
| I / ALT+I | insert / delete keyframes at the current frame (moving an animated object keys it automatically) |
| R, G, B bars in the panel | recolour the selected object (it gets its own material) |
| right-drag, middle-drag, wheel | orbit, pan, zoom the free camera (TAB switches back to the scene camera) |
| Q, A, 1-4 | fast / full quality, auto resolution, fixed render scale |
| CTRL+S | save your edits next to the script (`my_scene.edits.json`; they load automatically next time) |

Edits are stored as an overlay, so the original script is never changed.

## Command line
    cpu3drender-blender scene.py --scale 0.5 --video preview.mp4         # full quality (default)
    cpu3drender-blender scene.py --quality fast --video draft.mp4        # flat colours, about 6x faster
    cpu3drender-blender scene.py --ssaa 2 --shadow-size 4096 --save f.png   # anti-aliased, sharper shadows
    cpu3drender-blender scene.py --frame 35 --export-npz f35.npz
    cpu3drender-bench --scene field --instances 4 --res 128 --quality full

## Python
    from cpu3drender import load_blender_scene, Renderer
    import numpy as np

    anim = load_blender_scene("scene.py")        # runs the script under a fake bpy
    arrays = anim.to_numpy(35)                   # vertices, faces, colors, emission (Y-up)

    r = Renderer(960, 540, background=anim.background, exposure=anim.exposure, quality="full", ssaa=2)
    scene, camera = anim.evaluate(35, 960 / 540)
    r.render(scene, np.eye(4, dtype=np.float32), camera, env=anim.environment(35))
    image = r.color                              # (540, 960, 3) uint8

Build a scene by hand, with per-face materials:

    from cpu3drender import Scene, Renderer, Environment, Light
    scene = Scene(vertices, faces, colors,                       # (N,3) float32, (M,3) int32, (M,3) float32
                  smooth=smooth_flags,                           # (M,) bool: smooth shading
                  spec=np.tile([48, 0.4, 0.0], (M, 1)))          # shininess, specular strength, metallic
    env = Environment([Light("sun", (0.4, 0.8, 0.5), (0.9, 0.9, 0.85)),
                       Light("point", (0, 2, 1), (0.1, 0.5, 2.0))],
                      ambient=(0.2, 0.2, 0.25), fog_density=0.01, shadows=True)
    Renderer(960, 540, quality="full", env=env).render(scene, np.eye(4, dtype=np.float32), camera)

## Rendering quality
| | `fast` | `full` |
|---|---|---|
| shading | one flat colour per triangle | per pixel: smooth normals, textures, specular highlights |
| lights | sun lights | any number of sun and point lights |
| extras | - | shadows from the strongest sun, distance fog, object picking |

Both modes support `ssaa=2` anti-aliasing (renders at double size and averages down).

## Supported from Blender
UV sphere / cone / cylinder / plane / cube, location / rotation / scale, parenting, Bezier keyframes,
Bezier curves with bevel and edge chains with shape keys (drawn as tubes), TRACK_TO camera, lens and
sensor field of view, smooth shading, material base colour, emission, metallic and roughness, checker and
image textures on the primitives, area / sun / point lights, a fog volume (as distance fog), world colour.

## Not supported (listed when a script loads)
Cycles / EEVEE settings, depth of field, motion blur, volumetric lighting, compositor effects, normal and
roughness maps, mesh modifiers other than the bowstring bevel, spot-light cones, area-light softness
(area lights act as directional lights). Textures are 256x256 with nearest-pixel sampling. Scripts that use
features the emulator does not know (for example `bmesh`) can fail to load: extend
`src/cpu3drender/blender/bpy_shim.py`.

## Editor limits
Object-level editing only (no mesh, vertex or material-node editing), no undo history beyond cancelling
a transform with ESC, and shadows come only from the strongest sun/area light.

## Examples
| | |
|---|---|
| [`examples/cat_leap`](examples/cat_leap) - a cat leaps across a canyon (built only from spheres, cones and cylinders) | ![cat leap](https://raw.githubusercontent.com/SallySims/cpu3drender/main/docs/cat_leap_preview.png) |
| [`examples/hawkeye`](examples/hawkeye) - an archer shot with lights, fog, a glowing arrow and a moving camera | ![the live viewer and editor](https://raw.githubusercontent.com/SallySims/cpu3drender/main/docs/viewer_editor_screenshot.png) |

Videos rendered by the package: [`docs/cat_leap.mp4`](docs/cat_leap.mp4), [`docs/hawkeye_preview.mp4`](docs/hawkeye_preview.mp4).

## Development
    pip install -e ".[all,dev]"       # editable install from the source folder
    pytest

## License
MIT License. The full text is in the `LICENSE` file of the source distribution.

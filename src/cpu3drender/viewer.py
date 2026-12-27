"""Live viewer + scene editor.

    cpu3drender-view scene.py          play a Blender scene script, edit it, save the edits
    cpu3drender-view --scene sphere    built-in demo scenes (orbit only)

Mouse   left click = select | left drag on the timeline = scrub | right drag = orbit | middle drag = pan | wheel = zoom
Keys    SPACE play/pause | LEFT/RIGHT step frame | HOME/END | TAB scene camera <-> free camera
        G move  R rotate  S scale   (then X / Y / Z to lock an axis, click or ENTER = accept, ESC / right click = cancel)
        I insert keyframe | ALT+I delete keyframes at this frame | drag the R/G/B bars to recolour | F focus selection
        Q fast <-> full quality | A auto resolution | 1-4 render scale | CTRL+S save edits | H help | ESC quit
The class has no hidden state outside itself and takes plain events, so it can also be driven from tests.
"""
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pygame

from .blender.importer import C_BLENDER_TO_ENGINE
from .blender.mathutils_shim import euler_from_rot, rot_from_euler
from .environment import Environment
from .math3d import Camera, look_at, perspective
from .pipeline import STAGES, Renderer

C3 = C_BLENDER_TO_ENGINE[:3, :3]
SCALES = (1.0, 0.75, 0.5, 0.35, 0.25)
PANEL_W, TIMELINE_H = 270, 34
HELP = ["SPACE play/pause    LEFT/RIGHT frame    HOME/END    TAB free camera",
        "Click select   G move   R rotate   S scale   then X/Y/Z lock axis",
        "ENTER/click accept    ESC/right-click cancel    I keyframe    ALT+I delete keys",
        "Drag R/G/B bars = colour    F focus    Right-drag orbit    Wheel zoom",
        "Q fast/full    A auto-resolution    1-4 scale    CTRL+S save    H help"]


class StaticSource:
    """Adapter so built-in scenes (cube, sphere...) can be shown by the same viewer."""
    frame_start = frame_end = 1
    fps = 24
    objects = []
    exposure = 1.0

    def __init__(self, scene, background=(18, 20, 28)):
        self.scene, self.background = scene, background
        self.width, self.height = 1280, 720

    def evaluate(self, frame, aspect=None):
        from .math3d import fit_camera
        return self.scene, fit_camera(self.scene.radius, aspect or 16 / 9)

    def environment(self, frame):
        return Environment.default()

    def camera(self, frame, aspect=None):
        return self.evaluate(frame, aspect)[1]


class ViewerApp:
    def __init__(self, source, size=(1280, 720), quality="full", edits_path=None, headless=False,
                 shadows=True, start_scale=0.5):
        self.src = source
        self.is_anim = hasattr(source, "world")
        self.size = size
        self.quality, self.shadows = quality, shadows
        self.headless = headless
        pygame.font.init()
        self.font = pygame.font.Font(None, 20)
        self.font_small = pygame.font.Font(None, 17)
        self.frame = float(source.frame_start)
        self.playing = False
        self.speed = 1.0
        self.scale_idx = SCALES.index(start_scale) if start_scale in SCALES else 2
        self.adaptive = True
        self.sel = -1
        self.mode = None                      # None | "grab" | "rotate" | "scale"
        self.axis = None                      # None | 0 | 1 | 2  (Blender X, Y, Z)
        self._mode_start = None
        self.free_cam = not self.is_anim
        self.orbit = {"target": np.zeros(3), "yaw": 0.6, "pitch": 0.35, "dist": 6.0}
        self.fov_y = 40.0
        self.show_help = False
        self.message, self._message_until = "", 0.0
        self.edits_path = Path(edits_path) if edits_path else None
        self.renderer = None
        self._ema = 0.05
        self._drag = None
        self._cam_world = np.eye(4)           # camera-to-world (engine coordinates) of the last render
        self._vp = np.eye(4)
        self._last_stats = {}
        self._panel_rects = {}
        if self.is_anim and self.edits_path and self.edits_path.exists():
            n = source.load_edits(self.edits_path)
            self.notify(f"loaded edits for {n} objects")
        self._make_renderer()
        if not self.is_anim:
            self._reset_orbit(source.scene)
        self.window = None

    # ------------------------------------------------------------------ basics
    def notify(self, text, seconds=3.0):
        self.message, self._message_until = text, perf_counter() + seconds

    @property
    def n_frames(self):
        return self.src.frame_end - self.src.frame_start + 1

    @property
    def cur_frame(self):
        return int(round(self.frame))

    def _make_renderer(self):
        s = SCALES[self.scale_idx]
        w, h = max(64, int(self.size[0] * s)), max(36, int(self.size[1] * s))
        bg, exposure = self.src.background, getattr(self.src, "exposure", 1.0)
        if self.renderer is None:
            self.renderer = Renderer(w, h, background=bg, exposure=exposure, quality=self.quality, shadow_size=1024)
        else:
            self.renderer.resize(w, h, 1)
            self.renderer.quality = self.quality

    def _reset_orbit(self, scene):
        c = scene.vertices.mean(0)
        self.orbit.update(target=np.asarray(c, np.float64), dist=max(scene.radius * 2.6, 2.0))

    def _init_orbit_from_scene_camera(self):
        if not self.is_anim:
            return
        wc = C_BLENDER_TO_ENGINE @ self.src.world(self.src.s.scene.camera, self.cur_frame)
        pos, fwd = wc[:3, 3], -wc[:3, 2]
        dist = 8.0
        if self.sel >= 0:
            dist = float(np.linalg.norm(self._obj_pos_engine(self.sel) - pos)) or dist
        target = pos + fwd * dist
        d = pos - target
        self.orbit.update(target=target, dist=dist, yaw=math.atan2(d[0], d[2]),
                          pitch=math.asin(np.clip(d[1] / max(np.linalg.norm(d), 1e-9), -1, 1)))
        d_ = self.src.s.scene.camera.data
        self.fov_y = math.degrees(2 * math.atan(d_.sensor_width / (2 * d_.lens) / (self.size[0] / self.size[1])))

    def _orbit_camera(self, aspect):
        o = self.orbit
        eye = o["target"] + o["dist"] * np.array([math.cos(o["pitch"]) * math.sin(o["yaw"]), math.sin(o["pitch"]),
                                                   math.cos(o["pitch"]) * math.cos(o["yaw"])])
        view = look_at(eye, o["target"], (0, 1, 0))
        near, far = max(o["dist"] * 0.01, 0.05), max(o["dist"] * 200, 300.0)
        vp = (perspective(self.fov_y, aspect, near, far) @ view).astype(np.float32)
        self._cam_world = np.linalg.inv(view.astype(np.float64))
        return Camera(vp, near, eye.astype(np.float32))

    # ------------------------------------------------------------------ rendering
    def render(self):
        t0 = perf_counter()
        r = self.renderer
        aspect = r.W / r.H
        scene, cam = self.src.evaluate(self.cur_frame, aspect)
        if self.free_cam:
            cam = self._orbit_camera(aspect)
        elif self.is_anim:
            self._cam_world = C_BLENDER_TO_ENGINE @ self.src.world(self.src.s.scene.camera, self.cur_frame)
        self._vp = cam.view_proj.astype(np.float64)
        env = self.src.environment(self.cur_frame)
        env.shadows = env.shadows and self.shadows and self.quality == "full"
        timings, stats = r.render(scene, np.eye(4, dtype=np.float32), cam, env=env)
        if self.sel >= 0 and self.quality == "fast":
            r.render(scene, np.eye(4, dtype=np.float32), cam, env=env, pick_only=True)   # ids for the outline
            r.render(scene, np.eye(4, dtype=np.float32), cam, env=env)
        self._last_stats = stats
        dt = perf_counter() - t0
        self._ema = 0.85 * self._ema + 0.15 * dt
        self._adapt()
        return dt

    def _adapt(self):
        if not self.adaptive:
            return
        if self._ema > 0.07 and self.scale_idx < len(SCALES) - 1:
            self.scale_idx += 1
            self._ema = 0.05
            self._make_renderer()
        elif self._ema < 0.022 and self.scale_idx > 0 and SCALES[self.scale_idx - 1] <= 0.75:
            self.scale_idx -= 1
            self._ema = 0.05
            self._make_renderer()

    # ------------------------------------------------------------------ geometry helpers (Blender coordinates for objects)
    def _obj_pos_blender(self, oid):
        return self.src.world(self.src.objects[oid], self.cur_frame)[:3, 3]

    def _obj_pos_engine(self, oid):
        return C3 @ self._obj_pos_blender(oid)

    def _screen(self, p_blender):
        """Blender world point -> window pixel (x, y), or None if behind the camera."""
        pe = np.append(C3 @ np.asarray(p_blender, np.float64), 1.0)
        c = self._vp @ pe
        if c[3] <= 1e-6:
            return None
        return np.array([(c[0] / c[3] * 0.5 + 0.5) * self.size[0], (0.5 - c[1] / c[3] * 0.5) * self.size[1]])

    def _cam_axes_blender(self):
        right = C3.T @ self._cam_world[:3, 0]
        up = C3.T @ self._cam_world[:3, 1]
        return right, up

    def _pixels_per_unit(self, p, direction):
        a, b = self._screen(p), self._screen(p + direction)
        if a is None or b is None:
            return None, None
        d = b - a
        n = float(np.linalg.norm(d))
        return (d / n if n > 1e-9 else None), n

    # ------------------------------------------------------------------ selection
    def select_at(self, wx, wy):
        r = self.renderer
        sx, sy = wx / self.size[0] * r.W, wy / self.size[1] * r.H
        if r.vis is None or self.quality == "fast":
            scene, cam = self.src.evaluate(self.cur_frame, r.W / r.H)
            if self.free_cam:
                cam = self._orbit_camera(r.W / r.H)
            r.render(scene, np.eye(4, dtype=np.float32), cam, env=self.src.environment(self.cur_frame), pick_only=True)
        oid = r.pick(sx, sy)
        self.sel = oid if (oid is not None and oid >= 0) else -1
        self.notify(f"selected: {self.src.object_name(self.sel)}" if self.sel >= 0 else "nothing selected")
        return self.sel

    # ------------------------------------------------------------------ transform modes
    def _start_mode(self, mode):
        if self.sel < 0 or not self.is_anim:
            self.notify("select an object first (left click)")
            return
        self.playing = False
        t = self.src.transform_of(self.sel, self.cur_frame)
        self.mode, self.axis = mode, None
        self._mode_start = {"mouse": self._mouse.copy(),
                            "t": t, "pos": self._obj_pos_blender(self.sel), "vp": self._vp.copy(),
                            "axes": self._cam_axes_blender()}
        self.notify({"grab": "MOVE", "rotate": "ROTATE", "scale": "SCALE"}[mode] + ": move the mouse, X/Y/Z lock axis, click accepts, ESC cancels")

    def _apply_mode(self, mouse):
        st, m = self._mode_start, self.mode
        d = np.asarray(mouse, float) - st["mouse"]
        t, pos = st["t"], st["pos"]
        if m == "grab":
            loc = t["location"].copy()
            if self.axis is not None:
                axv = np.zeros(3)
                axv[self.axis] = 1.0
                dirn, ppu = self._pixels_per_unit(pos, axv)
                if dirn is not None and ppu:
                    loc[self.axis] += float(d @ dirn) / ppu
            else:
                right, up = st["axes"]
                for vec, sign, comp in ((right, 1.0, d[0]), (up, -1.0, d[1])):
                    _, ppu = self._pixels_per_unit(pos, vec)
                    if ppu:
                        loc = loc + vec * (sign * comp / ppu)
            self.src.set_transform(self.sel, self.cur_frame, location=loc)
        elif m == "rotate":
            ang = math.radians(d[0] * 0.5)
            ax = 2 if self.axis is None else self.axis
            axv = np.zeros(3)
            axv[ax] = 1.0
            K = np.array([[0, -axv[2], axv[1]], [axv[2], 0, -axv[0]], [-axv[1], axv[0], 0]])
            Rm = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)
            R0 = rot_from_euler(np.radians(t["rotation_deg"]))
            self.src.set_transform(self.sel, self.cur_frame, rotation_deg=np.degrees(euler_from_rot(Rm @ R0)))
        elif m == "scale":
            f = max(0.01, 1.0 + d[0] * 0.01)
            s = t["scale"].copy()
            if self.axis is None:
                s = s * f
            else:
                s[self.axis] *= f
            self.src.set_transform(self.sel, self.cur_frame, scale=s)

    def _end_mode(self, accept):
        if self.mode is None:
            return
        if not accept:
            t = self._mode_start["t"]
            self.src.set_transform(self.sel, self.cur_frame, location=t["location"], rotation_deg=t["rotation_deg"],
                                   scale=t["scale"])
            self.notify("cancelled")
        else:
            self.notify("applied" + (" (keyframe updated)" if self._selected_has_keys() else ""))
        self.mode = self.axis = self._mode_start = None

    def _selected_has_keys(self):
        o = self.src.objects[self.sel]
        return o.animation_data is not None and bool(o.animation_data.action.fcurves)

    # ------------------------------------------------------------------ colour sliders
    def _set_color_from_slider(self, channel, x):
        rect = self._panel_rects.get("sliders", {}).get(channel)
        if rect is None or self.sel < 0:
            return
        v = float(np.clip((x - rect.x) / rect.w, 0, 1))
        c = list(self.src.get_color(self.sel))
        c[channel] = v
        self.src.set_color(self.sel, c)

    # ------------------------------------------------------------------ events
    _mouse = np.zeros(2)

    def handle_event(self, ev):
        """Feed one pygame event. Returns False when the user asked to quit."""
        t = ev.type
        if t == pygame.QUIT:
            return False
        if t == pygame.KEYDOWN:
            return self._key(ev.key, getattr(ev, "mod", 0))
        if t == pygame.MOUSEBUTTONDOWN:
            if ev.button in (4, 5):
                self._wheel(1 if ev.button == 4 else -1)
            else:
                self._mouse_down(ev.pos, ev.button)
        elif t == pygame.MOUSEWHEEL:
            self._wheel(ev.y)
        elif t == pygame.MOUSEBUTTONUP:
            self._mouse_up(ev.pos, ev.button)
        elif t == pygame.MOUSEMOTION:
            self._mouse_move(ev.pos, getattr(ev, "rel", (0, 0)), getattr(ev, "buttons", (0, 0, 0)))
        return True

    def _key(self, key, mod):
        ctrl, alt = bool(mod & pygame.KMOD_CTRL), bool(mod & pygame.KMOD_ALT)
        if self.mode:
            if key in (pygame.K_x, pygame.K_y, pygame.K_z):
                self.axis = {pygame.K_x: 0, pygame.K_y: 1, pygame.K_z: 2}[key]
                self._apply_mode(self._mouse)
                self.notify("axis " + "XYZ"[self.axis])
            elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self._end_mode(True)
            elif key == pygame.K_ESCAPE:
                self._end_mode(False)
            return True
        if key == pygame.K_ESCAPE:
            return False
        if key == pygame.K_s and ctrl:
            self.save()
        elif key == pygame.K_SPACE:
            self.playing = not self.playing
        elif key == pygame.K_LEFT:
            self.frame = max(self.src.frame_start, self.frame - (10 if mod & pygame.KMOD_SHIFT else 1)); self.playing = False
        elif key == pygame.K_RIGHT:
            self.frame = min(self.src.frame_end, self.frame + (10 if mod & pygame.KMOD_SHIFT else 1)); self.playing = False
        elif key == pygame.K_HOME:
            self.frame = float(self.src.frame_start)
        elif key == pygame.K_END:
            self.frame = float(self.src.frame_end)
        elif key == pygame.K_TAB and self.is_anim:
            if not self.free_cam:
                self._init_orbit_from_scene_camera()
            self.free_cam = not self.free_cam
            self.notify("free camera" if self.free_cam else "scene camera")
        elif key == pygame.K_g:
            self._start_mode("grab")
        elif key == pygame.K_r:
            self._start_mode("rotate")
        elif key == pygame.K_s:
            self._start_mode("scale")
        elif key == pygame.K_i and self.sel >= 0 and self.is_anim:
            if alt:
                n = self.src.delete_keyframes(self.sel, self.cur_frame)
                self.notify(f"deleted {n} keyframe values at frame {self.cur_frame}")
            else:
                self.src.insert_keyframe(self.sel, self.cur_frame)
                self.notify(f"keyframe inserted at frame {self.cur_frame}")
        elif key == pygame.K_f and self.sel >= 0:
            self.orbit.update(target=self._obj_pos_engine(self.sel), dist=4.0)
            self.free_cam = True
        elif key == pygame.K_q:
            self.quality = "fast" if self.quality == "full" else "full"
            self.renderer.quality = self.quality
            self.notify("quality: " + self.quality)
        elif key == pygame.K_a:
            self.adaptive = not self.adaptive
            self.notify("auto resolution " + ("on" if self.adaptive else "off"))
        elif key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
            self.adaptive = False
            self.scale_idx = {pygame.K_1: 0, pygame.K_2: 2, pygame.K_3: 3, pygame.K_4: 4}[key]
            self._make_renderer()
            self.notify(f"render scale {SCALES[self.scale_idx]:.0%}")
        elif key == pygame.K_h:
            self.show_help = not self.show_help
        return True

    def _mouse_down(self, pos, button):
        self._mouse = np.array(pos, float)
        if self.mode:
            self._end_mode(button == 1)
            return
        x, y = pos
        if button == 1:
            for ch, rect in self._panel_rects.get("sliders", {}).items():
                if rect.inflate(0, 10).collidepoint(pos) and self.sel >= 0:
                    self._drag = ("slider", ch)
                    self._set_color_from_slider(ch, x)
                    return
            if y >= self.size[1] - TIMELINE_H:
                self._drag = ("timeline",)
                self._scrub(x)
                return
            self._drag = ("click", pos)
        elif button in (2, 3):
            self._drag = ("orbit" if button == 3 else "pan",)
            if not self.free_cam and self.is_anim:
                self._init_orbit_from_scene_camera()
                self.free_cam = True

    def _mouse_move(self, pos, rel, buttons):
        self._mouse = np.array(pos, float)
        if self.mode:
            self._apply_mode(pos)
            return
        d = self._drag
        if not d:
            return
        if d[0] == "slider":
            self._set_color_from_slider(d[1], pos[0])
        elif d[0] == "timeline":
            self._scrub(pos[0])
        elif d[0] == "orbit":
            self.orbit["yaw"] -= rel[0] * 0.008
            self.orbit["pitch"] = float(np.clip(self.orbit["pitch"] + rel[1] * 0.008, -1.5, 1.5))
        elif d[0] == "pan":
            right, up = self._cam_world[:3, 0], self._cam_world[:3, 1]
            k = self.orbit["dist"] * 0.0016
            self.orbit["target"] = self.orbit["target"] - right * rel[0] * k + up * rel[1] * k

    def _mouse_up(self, pos, button):
        d, self._drag = self._drag, None
        if d and d[0] == "click" and button == 1 and np.linalg.norm(np.array(pos) - np.array(d[1])) < 5:
            self.select_at(*pos)

    def _wheel(self, dy):
        if not self.free_cam and self.is_anim:
            self._init_orbit_from_scene_camera()
            self.free_cam = True
        self.orbit["dist"] = float(np.clip(self.orbit["dist"] * (0.9 ** dy), 0.2, 500))

    def _scrub(self, x):
        t = np.clip((x - 8) / max(self.size[0] - 16, 1), 0, 1)
        self.frame = self.src.frame_start + t * (self.src.frame_end - self.src.frame_start)
        self.playing = False

    def save(self):
        if not self.is_anim:
            return
        path = self.edits_path or Path("scene.edits.json")
        self.src.save_edits(path)
        self.notify(f"saved edits to {path}")

    def update(self, dt):
        if self.playing and self.n_frames > 1:
            self.frame += dt * self.src.fps * self.speed
            if self.frame > self.src.frame_end:
                self.frame = float(self.src.frame_start)

    # ------------------------------------------------------------------ drawing
    def draw(self):
        """Compose the window image (render + outline + panel + timeline + HUD)."""
        surf = pygame.Surface(self.size)
        r = self.renderer
        img = r.color
        if self.sel >= 0 and r.vis is not None:
            ids = r.id_buffer() if r.ssaa == 1 else None
            if ids is not None:
                m = ids == self.sel
                edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
                img = img.copy()
                img[edge] = (255, 170, 0)
        small = pygame.image.frombuffer(np.ascontiguousarray(img), (r.W, r.H), "RGB")
        surf.blit(pygame.transform.scale(small, self.size), (0, 0))
        self._draw_timeline(surf)
        self._draw_hud(surf)
        if self.sel >= 0 and self.is_anim:
            self._draw_panel(surf)
        if self.show_help:
            self._draw_help(surf)
        return surf

    def _text(self, surf, s, pos, color=(235, 235, 235), small=False, bg=True):
        t = (self.font_small if small else self.font).render(s, True, color)
        if bg:
            surf.fill((0, 0, 0), t.get_rect(topleft=pos).inflate(6, 2))
        surf.blit(t, pos)

    def _draw_hud(self, surf):
        r, fps = self.renderer, 1.0 / max(self._ema, 1e-4)
        extra = f" | {self.mode.upper()}" + (f" {'XYZ'[self.axis]}" if self.axis is not None else "") if self.mode else ""
        self._text(surf, f"frame {self.cur_frame}/{self.src.frame_end}   {r.W}x{r.H} ({SCALES[self.scale_idx]:.0%}{' auto' if self.adaptive else ''})   "
                         f"{self.quality}   {fps:4.0f} fps   {'FREE CAM' if self.free_cam else 'scene camera'}{extra}", (8, 6))
        if perf_counter() < self._message_until:
            self._text(surf, self.message, (8, 28), (255, 215, 120))
        if not self.is_anim:
            self._text(surf, "built-in scene: right-drag orbit, wheel zoom (load a Blender script to edit and animate)", (8, 50), small=True)

    def _draw_timeline(self, surf):
        W, H = self.size
        y0 = H - TIMELINE_H
        surf.fill((18, 18, 22), (0, y0, W, TIMELINE_H))
        a, b = self.src.frame_start, self.src.frame_end
        span = max(b - a, 1)
        x_of = lambda f: 8 + (f - a) / span * (W - 16)
        for f in range(a, b + 1, 10 if span > 40 else 5):
            surf.fill((70, 70, 80), (int(x_of(f)), y0 + 6, 1, 8))
            if (f - a) % 20 == 0 or span <= 40:
                self._text(surf, str(f), (int(x_of(f)) + 2, y0 + 14), (130, 130, 140), small=True, bg=False)
        if self.sel >= 0 and self.is_anim:
            o = self.src.objects[self.sel]
            frames = sorted({int(k.co[0]) for fc in (o.animation_data.action.fcurves if o.animation_data else [])
                             for k in fc.keyframe_points})
            for f in frames:
                cx = int(x_of(f))
                pygame.draw.polygon(surf, (255, 200, 60), [(cx, y0 + 3), (cx + 4, y0 + 7), (cx, y0 + 11), (cx - 4, y0 + 7)])
        px = int(x_of(self.frame))
        surf.fill((255, 90, 90), (px - 1, y0, 3, TIMELINE_H))

    def _draw_panel(self, surf):
        x0 = self.size[0] - PANEL_W - 8
        surf.fill((14, 14, 18), (x0, 40, PANEL_W, 250))
        pygame.draw.rect(surf, (80, 80, 95), (x0, 40, PANEL_W, 250), 1)
        o = self.src.objects[self.sel]
        t = self.src.transform_of(self.sel, self.cur_frame)
        self._text(surf, o.name[:30], (x0 + 8, 46), (255, 200, 90), bg=False)
        rows = [("location", t["location"], "m"), ("rotation", t["rotation_deg"], "deg"), ("scale", t["scale"], "")]
        for i, (lab, v, unit) in enumerate(rows):
            self._text(surf, f"{lab:9s}" + "  ".join(f"{x:7.2f}" for x in v), (x0 + 8, 72 + i * 22), bg=False)
        nkeys = sum(len(fc.keyframe_points) for fc in (o.animation_data.action.fcurves if o.animation_data else []))
        self._text(surf, f"keyframes: {nkeys}   (I inserts, ALT+I deletes)", (x0 + 8, 142), (170, 170, 180), small=True, bg=False)
        self._text(surf, "colour (drag the bars)", (x0 + 8, 166), (170, 170, 180), small=True, bg=False)
        col = self.src.get_color(self.sel)
        self._panel_rects["sliders"] = {}
        for ch, (lab, tint) in enumerate((("R", (230, 70, 70)), ("G", (70, 200, 80)), ("B", (80, 120, 240)))):
            rect = pygame.Rect(x0 + 30, 188 + ch * 24, PANEL_W - 70, 12)
            self._panel_rects["sliders"][ch] = rect
            pygame.draw.rect(surf, (45, 45, 55), rect)
            pygame.draw.rect(surf, tint, (rect.x, rect.y, int(rect.w * col[ch]), rect.h))
            self._text(surf, lab, (x0 + 10, 186 + ch * 24), tint, bg=False)
            self._text(surf, f"{col[ch]:.2f}", (rect.right + 6, 186 + ch * 24), small=True, bg=False)
        pygame.draw.rect(surf, tuple(int(c * 255) for c in col), (x0 + 8, 262, PANEL_W - 16, 18))

    def _draw_help(self, surf):
        surf.fill((0, 0, 0), (60, 80, self.size[0] - 120, 24 + 24 * len(HELP)))
        for i, line in enumerate(HELP):
            self._text(surf, line, (76, 92 + i * 24), (220, 220, 230), bg=False)

    # ------------------------------------------------------------------ main loop
    def run(self):
        pygame.init()
        self.window = pygame.display.set_mode(self.size, pygame.RESIZABLE)
        pygame.display.set_caption("cpu3drender viewer  (H = help)")
        clock, last, running = pygame.time.Clock(), perf_counter(), True
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.VIDEORESIZE:
                    self.size = (max(320, ev.w), max(240, ev.h))
                    self.window = pygame.display.set_mode(self.size, pygame.RESIZABLE)
                    self._make_renderer()
                    continue
                running = self.handle_event(ev) and running
            self._mouse = np.array(pygame.mouse.get_pos(), float)
            now = perf_counter()
            self.update(now - last)
            last = now
            self.render()
            self.window.blit(self.draw(), (0, 0))
            pygame.display.flip()
            clock.tick(60)
        pygame.quit()

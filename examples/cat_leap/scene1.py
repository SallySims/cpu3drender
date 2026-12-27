"""Scene 1 - THE LEAP: a cat sprints along a cliff top, gathers itself, and jumps across the canyon
to a lower ledge, while the camera follows. (5 seconds, 120 frames at 24 fps)

A Blender-style script for cpu3drender. Blender conventions: Z is UP, units are metres.
Change the numbers in the SETTINGS block to re-stage the scene (jump distance, height, cat colour...).
"""
import bpy, math, random
from mathutils import Vector

# ============================== SETTINGS (edit these) ====================================
CLIFF_TOP = 6.0          # height of the cliff the cat jumps from (m)
LEDGE_TOP = 3.2          # height of the ledge it lands on (m)  - lower than the cliff
LEDGE_START_X = 6.5      # the canyon is between x = 0 (cliff edge) and this
START_X = -9.0           # where the cat starts running
TAKEOFF_X = -0.35        # where the paws leave the ground
LAND_X = 7.2             # where the paws touch down
ARC_HEIGHT = 1.7         # how high above the straight line the cat rises
CAT_SCALE = 0.6          # size of the cat
FUR = (0.80, 0.40, 0.10) # orange tabby (r, g, b 0-1)
random.seed(7)
# =========================================================================================

bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete(use_global=False)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 120
scene.render.fps = 24
scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
scene.world.color = (0.24, 0.12, 0.06)                 # hazy dusk sky

# ------------------------------------------------------------------ helpers
def mat(name, color, metallic=0.0, rough=0.7, emission=None, strength=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bs = m.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (*color, 1)
    bs.inputs['Metallic'].default_value = metallic
    bs.inputs['Roughness'].default_value = rough
    if emission:
        bs.inputs['Emission Color'].default_value = (*emission, 1)
        bs.inputs['Emission Strength'].default_value = strength
    return m

def smooth(o):
    for p in o.data.polygons: p.use_smooth = True

def finish(o, name, material, parent=None, smooth_it=True):
    o.name = name; o.data.materials.append(material)
    if smooth_it: smooth(o)
    if parent is not None: o.parent = parent
    return o

def ball(name, loc, scale, material, parent=None, seg=24, ring=12):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=ring, radius=1, location=loc)
    o = bpy.context.object; o.scale = scale; return finish(o, name, material, parent)

def post(name, loc, radius, depth, material, parent=None, rot=(0, 0, 0), verts=16):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc)
    o = bpy.context.object; o.rotation_euler = rot; return finish(o, name, material, parent)

def spike(name, loc, radius, depth, material, parent=None, rot=(0, 0, 0), verts=16):
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=radius, radius2=0, depth=depth, location=loc)
    o = bpy.context.object; o.rotation_euler = rot; return finish(o, name, material, parent)

def block(name, center, half, material):
    bpy.ops.mesh.primitive_cube_add(size=2, location=center)
    o = bpy.context.object; o.scale = half; return finish(o, name, material, None, smooth_it=False)

def empty(name, loc, parent=None):
    o = bpy.data.objects.new(name, None); scene.collection.objects.link(o)
    o.location = loc
    if parent is not None: o.parent = parent
    return o

# ------------------------------------------------------------------ the landscape
rock = mat('Cliff rock', (0.20, 0.11, 0.075), rough=0.95)
rock_dark = mat('Rock strata', (0.15, 0.07, 0.045), rough=0.95)
grass = mat('Grass', (0.10, 0.15, 0.04), rough=0.95)
water = mat('Canyon water', (0.03, 0.10, 0.16), rough=0.12, metallic=0.2)

DEPTH = 3.0                                              # half-depth (y) of the cliffs
FLOOR = -14.0
for tag, x0, x1, top in (('Cliff', -22.0, 0.0, CLIFF_TOP), ('Ledge', LEDGE_START_X, 24.0, LEDGE_TOP)):
    cx, hx = (x0 + x1) / 2, (x1 - x0) / 2
    block(f'{tag} rock', (cx, 0, (FLOOR + top - 0.3) / 2), (hx, DEPTH, (top - 0.3 - FLOOR) / 2), rock)
    block(f'{tag} grass', (cx, 0, top - 0.15), (hx, DEPTH, 0.15), grass)
    for k in range(1, 6):                                # darker rock layers on the front face
        z = top - 0.3 - k * 1.7
        block(f'{tag} strata {k}', (cx, -DEPTH - 0.03, z), (hx, 0.04, 0.12), rock_dark)
    for k in range(9):                                   # lumps of rock sticking out of the front face
        x = random.uniform(x0 + 1, x1 - 1); z = random.uniform(FLOOR + 2, top - 1)
        ball(f'{tag} lump {k}', (x, -DEPTH, z), (random.uniform(.5, 1.1), .4, random.uniform(.4, .9)), rock)

bpy.ops.mesh.primitive_plane_add(size=300, location=(0, 0, -11.0))
sea = bpy.context.object; sea.name = 'Canyon water'; sea.data.materials.append(water)

stone = mat('Stone', (0.30, 0.28, 0.27), rough=0.9)
for k, (x, y) in enumerate([(-3.2, 1.6), (-5.5, -1.8), (-1.0, 2.2), (-12, 0.8), (-7.5, 2.4), (8.8, 1.0), (10.5, -1.5)]):
    top = CLIFF_TOP if x < 0 else LEDGE_TOP
    ball(f'Stone {k}', (x, y, top + 0.12), (random.uniform(.18, .4),) * 2 + (0.2,), stone)

bush = mat('Bush', (0.05, 0.13, 0.04), rough=0.95)
for k, (x, y) in enumerate([(-14, 2.0), (-11, 2.3), (-16, 1.2), (12, 1.7), (15, 2.0), (-6, 2.4)]):
    top = CLIFF_TOP if x < 0 else LEDGE_TOP
    ball(f'Bush {k}', (x, y, top + 0.3), (0.7, 0.6, 0.42), bush)

bark, leaf = mat('Bark', (0.13, 0.07, 0.04)), mat('Pine', (0.03, 0.16, 0.08))
for k, (x, y) in enumerate([(-17, 2.2), (-15.5, -2.2), (18, 2.0), (21, -1.0)]):
    top = CLIFF_TOP if x < 0 else LEDGE_TOP
    post(f'Trunk {k}', (x, y, top + 1.3), 0.16, 2.6, bark)
    spike(f'Crown {k}', (x, y, top + 3.4), 1.0, 3.2, leaf)

mount = mat('Far mountains', (0.07, 0.09, 0.22), rough=1.0)
for k in range(9):                                       # distant mountain range
    spike(f'Mountain {k}', (-70 + k * 17, 70 + 9 * (k % 3), 1), 11 + 4 * (k % 2), 17 + 6 * (k % 4), mount, verts=7)
ball('Setting sun', (28, 80, 15), (6, 1, 6), mat('Sun', (1, .4, .08), emission=(1.0, 0.33, 0.05), strength=4.0), seg=32, ring=16)

# ------------------------------------------------------------------ the cat
fur, fur_dark = mat('Fur', FUR, rough=0.9), mat('Fur stripes', (FUR[0] * .45, FUR[1] * .35, FUR[2] * .3), rough=0.9)
cream, pink = mat('Cream fur', (0.90, 0.80, 0.62), rough=0.9), mat('Pink', (0.85, 0.40, 0.45), rough=0.6)
eye_mat = mat('Eye', (0.25, 0.8, 0.2), rough=0.2, emission=(0.2, 0.9, 0.2), strength=0.8)

cat = empty('CAT', (START_X, 0, CLIFF_TOP + 0.5 * CAT_SCALE))
cat.scale = (CAT_SCALE,) * 3
ball('Cat body', (0, 0, 0), (0.55, 0.26, 0.26), fur, cat)
ball('Cat chest', (0.40, 0, -0.04), (0.22, 0.2, 0.2), cream, cat)
for i, x in enumerate((-0.35, -0.18, 0.0, 0.18, 0.34)):  # tabby stripes along the back
    ball(f'Cat stripe {i}', (x, 0, 0.26 * math.sqrt(max(0.0, 1 - (x / 0.55) ** 2)) - 0.012), (0.03, 0.12, 0.022), fur_dark, cat)

neck = empty('Cat head pivot', (0.52, 0, 0.1), cat)
ball('Cat head', (0.12, 0, 0.05), (0.2, 0.19, 0.17), fur, neck)
ball('Cat muzzle', (0.28, 0, 0.0), (0.09, 0.1, 0.07), cream, neck)
ball('Cat nose', (0.36, 0, 0.03), (0.03, 0.04, 0.03), pink, neck)
for side, tag in ((1, 'L'), (-1, 'R')):
    spike(f'Cat ear {tag}', (0.06, side * 0.11, 0.24), 0.075, 0.17, fur, neck, rot=(side * -0.25, -0.1, 0), verts=12)
    ball(f'Cat eye {tag}', (0.27, side * 0.085, 0.1), (0.035, 0.03, 0.04), eye_mat, neck, seg=12, ring=8)

legs = {}
for tag, (hx, hy) in {'FL': (0.36, 0.14), 'FR': (0.36, -0.14), 'BL': (-0.36, 0.14), 'BR': (-0.36, -0.14)}.items():
    piv = empty(f'Cat leg pivot {tag}', (hx, hy, -0.12), cat)
    post(f'Cat leg {tag}', (0, 0, -0.19), 0.065, 0.38, fur, piv, verts=12)
    ball(f'Cat paw {tag}', (0.025, 0, -0.38), (0.09, 0.07, 0.05), cream, piv, seg=12, ring=8)
    legs[tag] = piv

tail_pivot = empty('Cat tail pivot', (-0.52, 0, 0.06), cat)
cu = bpy.data.curves.new('Cat tail', 'CURVE'); cu.dimensions = '3D'; cu.resolution_u = 12
cu.bevel_depth = 0.05; cu.bevel_resolution = 3
sp = cu.splines.new('BEZIER'); pts = [(0, 0, 0), (-0.3, 0, 0.02), (-0.6, 0, 0.18), (-0.78, 0, 0.45), (-0.74, 0, 0.7)]
sp.bezier_points.add(len(pts) - 1)
for bp, pt in zip(sp.bezier_points, pts): bp.co = pt
tail = bpy.data.objects.new('Cat tail', cu); scene.collection.objects.link(tail); tail.parent = tail_pivot
tail.data.materials.append(fur)

# ------------------------------------------------------------------ lights, fog, camera
def area(name, loc, target, power, color):
    d = bpy.data.lights.new(name, 'AREA'); o = bpy.data.objects.new(name, d); scene.collection.objects.link(o)
    o.location = loc; d.energy = power; d.color = color
    o.rotation_euler = (Vector(target) - o.location).to_track_quat('-Z', 'Y').to_euler()
area('Low sun', (26, 24, 9), (3, 0, 4), 2500, (1.0, 0.66, 0.38))        # warm light from behind the canyon
area('Sky fill', (-14, -16, 18), (3, 0, 4), 1700, (0.55, 0.65, 1.0))    # cool light from above-left

fogmat = bpy.data.materials.new('Dusk haze'); fogmat.use_nodes = True
nodes = fogmat.node_tree.nodes; nodes.clear()
out, vol = nodes.new('ShaderNodeOutputMaterial'), nodes.new('ShaderNodeVolumePrincipled')
vol.inputs['Color'].default_value = (1.0, 0.69, 0.40, 1); vol.inputs['Density'].default_value = 0.0065
bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 5)); fog = bpy.context.object
fog.name = 'Haze volume'; fog.scale = (60, 40, 12); fog.data.materials.append(fogmat); fog.display_type = 'WIRE'

# ------------------------------------------------------------------ the performance (keyframes)
def ease(t): t = max(0.0, min(1.0, t)); return t * t * (3 - 2 * t)
def lerp(a, b, t): return a + (b - a) * t

def cat_pose(f):
    """Everything the cat does at frame f: position, tilt, leg / tail / head angles."""
    z_stand_c, z_stand_l = CLIFF_TOP + 0.5 * CAT_SCALE, LEDGE_TOP + 0.5 * CAT_SCALE
    P = dict(x=0.0, z=z_stand_c, pitch=0.0, FL=0.0, FR=0.0, BL=0.0, BR=0.0, tail_p=-0.5, tail_y=0.0, head_p=0.0, head_y=0.0)
    gait = lambda ph, amp=0.85: amp * math.sin(ph)
    if f <= 30:                                                   # 1) gallop toward the edge
        s = (f - 1) / 29.0; ph = 2 * math.pi * (f - 1) / 8.0
        P.update(x=lerp(START_X, -1.6, s), z=z_stand_c + 0.05 * abs(math.sin(ph)), pitch=0.05 * math.sin(2 * ph),
                 FL=gait(ph), BR=gait(ph), FR=gait(ph + math.pi), BL=gait(ph + math.pi), tail_p=-0.9, tail_y=0.15 * math.sin(ph))
    elif f <= 40:                                                 # 2) gather and crouch at the edge
        s = (f - 30) / 10.0; ph = 2 * math.pi * 29 / 8.0
        g = lambda ph0: lerp(gait(ph0), 0.0, ease(s * 1.6))
        crouch = 0.11 * math.sin(math.pi * min(1.0, s * 1.15)) * CAT_SCALE / 0.6
        P.update(x=lerp(-1.6, TAKEOFF_X, s), z=z_stand_c - crouch, pitch=lerp(0.0, -0.3, ease(s)),
                 FL=g(ph) + lerp(0, -1.0, ease(s)), FR=g(ph + math.pi) + lerp(0, -1.0, ease(s)),
                 BL=g(ph + math.pi) + lerp(0, 1.1, ease(s)), BR=g(ph) + lerp(0, 1.1, ease(s)),
                 tail_p=lerp(-0.9, -0.2, s), head_p=lerp(0, -0.25, s))
    elif f <= 88:                                                 # 3) the leap
        s = (f - 40) / 48.0
        x = lerp(TAKEOFF_X, LAND_X, s)
        dz = (z_stand_l - z_stand_c) + ARC_HEIGHT * 4 * (1 - 2 * s)
        slope = dz / (LAND_X - TAKEOFF_X)
        P.update(x=x, z=z_stand_c + (z_stand_l - z_stand_c) * s + ARC_HEIGHT * 4 * s * (1 - s),
                 pitch=max(-0.7, min(0.9, -math.atan(slope))),
                 FL=lerp(-1.1, -0.45, ease(s)), FR=lerp(-1.0, -0.4, ease(s)),
                 BL=lerp(1.2, 0.5, ease(s)), BR=lerp(1.1, 0.45, ease(s)),
                 tail_p=lerp(-0.2, -0.9, ease(s)), tail_y=0.12 * math.sin(s * 14), head_p=lerp(-0.25, 0.35, ease(s)))
    elif f <= 100:                                                # 4) landing: absorb the impact
        s = (f - 88) / 12.0
        P.update(x=lerp(LAND_X, LAND_X + 0.35, ease(s)), z=z_stand_l - 0.12 * CAT_SCALE / 0.6 * math.sin(math.pi * min(1, s * 1.3)),
                 pitch=lerp(0.25, 0.0, ease(s)), FL=lerp(-0.45, 0.0, ease(s)), FR=lerp(-0.4, 0.0, ease(s)),
                 BL=lerp(0.5, 0.0, ease(s)), BR=lerp(0.45, 0.0, ease(s)),
                 tail_p=lerp(-0.9, -0.5, s), head_p=lerp(0.35, 0.0, s))
    else:                                                         # 5) safe: look around, tail swishes
        s = (f - 100) / 20.0
        P.update(x=LAND_X + 0.35, z=z_stand_l, tail_p=-0.45 + 0.1 * math.sin(s * 9), tail_y=0.35 * math.sin(s * 9),
                 head_y=-1.0 * ease(min(1.0, s * 1.6)), head_p=-0.08 * ease(s))
    return P

key_frames = sorted(set(list(range(1, 121, 2)) + [30, 38, 40, 88, 100, 120]))
for f in key_frames:
    P = cat_pose(f)
    cat.location = (P['x'], 0, P['z']); cat.rotation_euler = (0, P['pitch'], 0)
    cat.keyframe_insert('location', frame=f); cat.keyframe_insert('rotation_euler', frame=f)
    for tag, piv in legs.items():
        piv.rotation_euler = (0, P[tag], 0); piv.keyframe_insert('rotation_euler', frame=f)
    tail_pivot.rotation_euler = (0, P['tail_p'], P['tail_y']); tail_pivot.keyframe_insert('rotation_euler', frame=f)
    neck.rotation_euler = (0, P['head_p'], P['head_y']); neck.keyframe_insert('rotation_euler', frame=f)

# dust puffs: one at take-off, one at landing
dust = mat('Dust', (0.55, 0.42, 0.30), rough=1.0)
def puff(name, loc, start, drift):
    o = ball(name, loc, (0.0, 0.0, 0.0), dust, seg=12, ring=8)
    for dt, k, dx in ((0, 0.0, 0.0), (3, 1.0, 0.4), (9, 0.0, 1.0)):
        o.scale = (0.17 * k,) * 3; o.location = (loc[0] + drift * dx, loc[1], loc[2] + 0.5 * dx)
        o.keyframe_insert('scale', frame=start + dt); o.keyframe_insert('location', frame=start + dt)
puff('Dust take-off A', (TAKEOFF_X - 0.5, 0.15, CLIFF_TOP + 0.12), 39, -0.5)
puff('Dust take-off B', (TAKEOFF_X - 0.2, -0.2, CLIFF_TOP + 0.1), 41, -0.3)
puff('Dust landing A', (LAND_X - 0.2, 0.15, LEDGE_TOP + 0.12), 88, -0.5)
puff('Dust landing B', (LAND_X + 0.1, -0.2, LEDGE_TOP + 0.1), 89, 0.3)

# camera: follows the run, pulls back for the leap, drops down to follow the landing
cam_d = bpy.data.cameras.new('Camera'); cam_d.lens = 38; cam_d.clip_end = 400
cam = bpy.data.objects.new('Camera', cam_d); scene.collection.objects.link(cam); scene.camera = cam
target = empty('Camera target', (START_X, 0, CLIFF_TOP + 0.5))
for f in key_frames:
    P = cat_pose(f); target.location = (P['x'] + (0.8 if f < 60 else 0.0), 0, P['z'] + 0.25)
    target.keyframe_insert('location', frame=f)
for f, loc in ((1, (-7.5, -6.0, CLIFF_TOP + 0.9)), (30, (-3.6, -6.6, CLIFF_TOP + 0.8)), (42, (-0.3, -7.6, CLIFF_TOP + 0.6)),
               (66, (3.4, -9.0, CLIFF_TOP - 0.3)), (90, (6.6, -8.0, LEDGE_TOP + 1.3)), (120, (7.6, -4.6, LEDGE_TOP + 0.8))):
    cam.location = loc; cam.keyframe_insert('location', frame=f)
c = cam.constraints.new(type='TRACK_TO'); c.target = target
c.track_axis = 'TRACK_NEGATIVE_Z'; c.up_axis = 'UP_Y'

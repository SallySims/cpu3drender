# Hawkeye Scene 1A — detailed tactical archer, articulated release and follow-through
# Run in Blender: Scripting > Open > this file > Run Script.
# Creates an editable 5-second scene (24 fps, 1920x1080).
import bpy, math, random
from mathutils import Vector, Euler

random.seed(18)
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
for datablocks in (bpy.data.curves, bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
    pass

scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 120
scene.render.engine = 'CYCLES'
scene.cycles.samples = 32
scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
scene.render.resolution_percentage = 100
scene.render.fps = 24
scene.world.color = (0.008, 0.014, 0.035)
scene.view_settings.view_transform = 'AgX'

def mat(name, color, metallic=0.0, rough=0.65, emission=None, strength=0.0):
    m=bpy.data.materials.new(name); m.diffuse_color=(*color,1); m.use_nodes=True
    bs=m.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(*color,1)
    bs.inputs['Metallic'].default_value=metallic
    bs.inputs['Roughness'].default_value=rough
    if emission:
        bs.inputs['Emission Color'].default_value=(*emission,1)
        bs.inputs['Emission Strength'].default_value=strength
    return m

bark=mat('Forest | deep charcoal bark',(0.055,0.045,0.04))
leaf=mat('Forest | midnight foliage',(0.012,0.055,0.042))
leaf2=mat('Forest | blue spruce foliage',(0.018,0.075,0.075))
rockmat=mat('Ridge | slate',(0.075,0.09,0.12),rough=.92)
cloth=mat('Archer | graphite tactical fabric',(0.018,0.025,0.038),rough=.82)
armour=mat('Archer | dark armour',(0.045,0.06,0.08),metallic=.25)
skin=mat('Archer | skin',(0.36,0.20,0.13))
metal=mat('Bow | gunmetal',(0.09,0.13,0.17),metallic=.8,rough=.24)
stringmat=mat('Bowstring | pale fibre',(0.5,0.58,0.65))
blue=mat('Arrow | energized blue',(0.01,0.3,1.0),metallic=.2,emission=(0.015,0.22,1.0),strength=7)
groundmat=mat('Clearing | dark earth',(0.018,0.028,0.026))

def assign(obj, material):
    if material: obj.data.materials.append(material)
    return obj
def smooth(obj):
    if obj.type=='MESH':
        for p in obj.data.polygons: p.use_smooth=True
    return obj
def uv(name, loc, scale, material, seg=20, rings=12):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=rings, location=loc)
    o=bpy.context.object; o.name=name; o.scale=scale; assign(o,material); smooth(o); return o
def cyl(name, a, b, radius, material, vertices=12, radius2=None):
    mid=(Vector(a)+Vector(b))/2; d=Vector(b)-Vector(a)
    bpy.ops.mesh.primitive_cone_add(vertices=vertices, radius1=radius, radius2=radius if radius2 is None else radius2, depth=d.length, location=mid)
    o=bpy.context.object; o.name=name; o.rotation_mode='QUATERNION'; o.rotation_quaternion=d.to_track_quat('Z','Y'); assign(o,material); smooth(o); return o
def beam(name,a,b,r,material):
    return cyl(name,a,b,r,material,10)
def cone(name, loc, radius, depth, material, vertices=9):
    bpy.ops.mesh.primitive_cone_add(vertices=vertices, radius1=radius, radius2=0, depth=depth, location=loc)
    o=bpy.context.object; o.name=name; assign(o,material); return o
def key(obj, frame, loc=None, rot=None):
    if loc is not None: obj.location=loc; obj.keyframe_insert('location',frame=frame)
    if rot is not None: obj.rotation_euler=rot; obj.keyframe_insert('rotation_euler',frame=frame)

# Environment collections
def collection(name):
    c=bpy.data.collections.new(name); scene.collection.children.link(c); return c
env=collection('ENVIRONMENT | forest, ridge and clearing')
arch=collection('CHARACTER | archer and equipment')
fx=collection('FX | arrow glow and atmosphere')
# move newly created object into a collection
def move_to(obj, coll):
    for c in list(obj.users_collection): c.objects.unlink(obj)
    coll.objects.link(obj)
    return obj

# Ground and clearing
bpy.ops.mesh.primitive_plane_add(size=200, location=(0,0,-1.25))
ground=move_to(bpy.context.object,env); ground.name='Forest floor'; assign(ground,groundmat)
# distant clearing subtle ring of terrain
bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=13, depth=.18, location=(0,13,-1.18))
clear=move_to(bpy.context.object,env); clear.name='Open clearing'; assign(clear,mat('Clearing earth',(0.025,.034,.03),rough=1))

# Ridge under archer: irregular cluster of slate boulders
for i in range(18):
    x=random.uniform(-5,3); y=random.uniform(-3,1); z=random.uniform(-.4,.35)
    o=uv('Ridge rock %02d'%i,(x,y,z),(random.uniform(.7,1.8),random.uniform(.6,1.4),random.uniform(.35,.9)),rockmat,14,8)
    o.rotation_euler=(random.random()*.5,random.random()*.5,random.random()*math.tau); move_to(o,env)

# Forest: layered trunks and conifer crowns, with an open corridor toward clearing
for i in range(115):
    x=random.uniform(-34,34); y=random.uniform(-25,42)
    if -8<x<8 and 3<y<22: continue
    h=random.uniform(5.5,11)
    trunk=cyl('Pine trunk',(x,y,-1.2),(x,y,h*.48),random.uniform(.16,.34),bark,9)
    move_to(trunk,env)
    for j in range(3):
        dep=h*(.48-j*.105); rad=(h*.19)*(1-j*.22)
        crown=cone('Pine crown',(x,y,dep+rad*.45),rad,rad*1.9,leaf if j%2 else leaf2,9)
        move_to(crown,env)
# foreground branch silhouettes
for i in range(18):
    x=random.choice([-1,1])*random.uniform(8,24); y=random.uniform(-12,5)
    h=random.uniform(6,10)
    t=cyl('Foreground tree',(x,y,-1),(x,y,h),.25,bark,9); move_to(t,env)
    for j in range(3):
        c=cone('Foreground foliage',(x,y,h*.72-j*1.1),2.2-j*.35,4.2,leaf,8); move_to(c,env)

# Character: stylised but articulated cinematic archer, facing camera (+Y)
cx,cy=-1.0,-.8
# legs and boots
for side in [-1,1]:
    x=cx+side*.23
    hip=(x,cy,.15); knee=(x+side*.04,cy+.08,-.48); ankle=(x+side*.03,cy+.12,-1.02)
    move_to(beam('Tactical trouser thigh',hip,knee,.16,cloth),arch)
    move_to(beam('Tactical trouser shin',knee,ankle,.13,cloth),arch)
    boot=uv('Archer boot',(ankle[0],ankle[1]+.16,-1.08),(.17,.31,.12),armour); move_to(boot,arch)
    move_to(uv('Knee guard',(knee[0],knee[1]-.11,knee[2]),(.17,.12,.17),armour),arch)
# torso and pelvis
move_to(uv('Pelvis',(cx,cy,.18),(.38,.23,.30),cloth),arch)
move_to(uv('Armoured torso',(cx,cy,.78),(.43,.25,.58),cloth),arch)
move_to(uv('Chest armour',(cx,cy+.19,.82),(.39,.10,.42),armour),arch)
# shoulder plates
for s in [-1,1]:
    move_to(uv('Shoulder guard',(cx+s*.48,cy,.99),(.22,.25,.19),armour),arch)
# neck/head
move_to(cyl('Neck',(cx,cy,1.18),(cx,cy,1.37),.12,skin),arch)
head=uv('Archer head',(cx,cy,1.58),(.23,.22,.31),skin); move_to(head,arch)
# hair/cowl
hair=uv('Dark hair',(cx,cy+.015,1.78),(.24,.22,.16),cloth); move_to(hair,arch)
# face mask/eye band
mask=uv('Lower face tactical mask',(cx,cy+.19,1.49),(.19,.055,.12),cloth); move_to(mask,arch)
# CHARACTER DETAIL PASS | layered tactical silhouette and more believable anatomy
# These are separate editable meshes so the costume can be adjusted independently.
leather=mat('Archer | worn dark leather',(0.035,0.028,0.026),rough=.88)
seam=mat('Archer | muted seam and stitching',(0.12,0.13,0.15),rough=.9)
strapmat=mat('Archer | charcoal webbing',(0.075,0.085,0.095),rough=.9)
steel=mat('Archer | brushed hardware',(0.16,0.19,0.22),metallic=.72,rough=.32)

# Tailored chest panels sit over the torso, rather than one featureless chest shape.
for side in [-1,1]:
    panel=uv('Chest | sculpted armour panel',(cx+side*.19,cy+.245,.84),(.19,.045,.31),armour,24,16)
    move_to(panel,arch)
    # Shoulder-to-waist webbing, with small metal anchor studs.
    strap=beam('Chest harness | diagonal webbing',
               (cx+side*.34,cy+.275,1.13),(cx-side*.17,cy+.285,.48),.035,strapmat)
    move_to(strap,arch)
    stud=uv('Harness | metal anchor',(cx+side*.34,cy+.31,1.13),(.055,.025,.055),steel,16,8)
    move_to(stud,arch)
# Raised collar and neck guard.
move_to(uv('Armour | raised collar',(cx,cy+.17,1.19),(.25,.12,.11),armour),arch)
# Broad utility belt, buckle and compact equipment pouches.
belt=uv('Utility belt',(cx,cy,.36),(.39,.255,.085),leather); move_to(belt,arch)
buckle=uv('Utility belt | metal buckle',(cx,cy+.255,.36),(.095,.025,.065),steel); move_to(buckle,arch)
for side in [-1,1]:
    pouch=uv('Utility belt | equipment pouch',(cx+side*.34,cy+.12,.34),(.105,.10,.13),leather)
    move_to(pouch,arch)
    flap=uv('Pouch | reinforced flap',(cx+side*.34,cy+.205,.39),(.09,.025,.055),armour)
    move_to(flap,arch)
# Articulated forearm bracers and elbow caps add readable archer equipment.
for side, point in [(-1,(cx-.46,cy+.40,.96)),(1,(cx+.27,cy-.02,1.17))]:
    bracer=uv('Forearm | reinforced bracer',(point[0],point[1]+.015,point[2]),(.125,.14,.19),armour)
    move_to(bracer,arch)
    cuff=beam('Bracer | wrist cuff',(point[0],point[1],point[2]-.16),
              (point[0],point[1],point[2]-.10),.13,leather)
    move_to(cuff,arch)
# Knee and shin reinforcement, boot soles and laces.
for side in [-1,1]:
    x=cx+side*.23
    sole=uv('Boot | thick sole',(x,cy+.18,-1.16),(.18,.32,.045),leather)
    move_to(sole,arch)
    for j in range(3):
        lace=beam('Boot | lace',(x-.075,cy+.02+j*.065,-1.02+j*.018),
                  (x+.075,cy+.02+j*.065,-1.02+j*.018),.012,seam)
        move_to(lace,arch)
# Hair is broken into locks to avoid a smooth helmet-like silhouette.
for i in range(7):
    xx=cx+(i-3)*.055
    lock=uv('Hair | swept lock',(xx,cy-.005,1.83-abs(i-3)*.009),(.045,.16,.085),cloth,16,10)
    lock.rotation_euler[1]=(i-3)*-.10
    move_to(lock,arch)
# Ear and subtle facial structure on the downrange-facing side.
for side in [-1,1]:
    ear=uv('Head | ear',(cx+side*.225,cy+.015,1.57),(.055,.075,.09),skin,16,10)
    move_to(ear,arch)
    brow=uv('Face | brow',(cx+side*.105,cy+.205,1.665),(.075,.025,.025),leather,16,8)
    move_to(brow,arch)
    eye=uv('Face | eye',(cx+side*.105,cy+.222,1.625),(.035,.018,.022),steel,16,8)
    move_to(eye,arch)
# A narrow nose bridge and cheek forms make the visible profile less mask-like.
nose=uv('Face | nose bridge',(cx,cy+.235,1.57),(.045,.07,.09),skin,16,10)
move_to(nose,arch)
for side in [-1,1]:
    cheek=uv('Face | cheek',(cx+side*.12,cy+.19,1.535),(.09,.055,.075),skin,16,10)
    move_to(cheek,arch)
# Small fabric seams on the torso and shoulder edges.
for z in [.60,.72,1.00]:
    seamline=beam('Armour | horizontal panel seam',(cx-.30,cy+.30,z),(cx+.30,cy+.30,z),.009,seam)
    move_to(seamline,arch)

# ARCHERY ACTION | planted stance, full draw, finger release and follow-through
# Hawkeye faces downrange (+Y). The left arm stays extended; the right hand draws
# the string/nock to the jawline, then relaxes backwards as the arrow leaves.

bow_x = cx - 0.18
bow_y = cy + 0.82
draw_y = cy + 0.04
arrow_z = 1.02

# Quiver and spare arrows remain on the archer's back.
move_to(cyl('Quiver',(cx+.30,cy-.22,.55),(cx+.55,cy-.30,1.55),.17,armour,12,.12),arch)
for i in range(5):
    x=cx+.42+i*.045
    move_to(beam('Spare arrow shaft',(x,cy-.31,1.22),(x+.08,cy-.34,1.95),.018,metal),arch)

# Bow limbs and grip. The bow stays upright and planted in the left hand.
def curve_obj(name, points, bevel, material, coll):
    cu=bpy.data.curves.new(name,'CURVE'); cu.dimensions='3D'; cu.resolution_u=24
    sp=cu.splines.new('BEZIER'); sp.bezier_points.add(len(points)-1)
    for bp,pt in zip(sp.bezier_points,points):
        bp.co=pt; bp.handle_left_type='AUTO'; bp.handle_right_type='AUTO'
    cu.bevel_depth=bevel; cu.bevel_resolution=4
    ob=bpy.data.objects.new(name,cu); coll.objects.link(ob); assign(ob,material); return ob

bow_pts=[
    (bow_x+.02,bow_y,.10),
    (bow_x-.20,bow_y,.43),
    (bow_x-.15,bow_y,1.02),
    (bow_x+.02,bow_y,1.58),
    (bow_x+.10,bow_y,1.92)
]
bow=curve_obj('Recurve bow | held steady in left hand',bow_pts,.045,metal,arch)
grip=uv('Bow grip',(bow_x,bow_y,arrow_z),(.10,.12,.20),armour)
move_to(grip,arch)

# Bowstring is a real bevelled mesh polyline with a shape key.
# Its centre is pulled back to the archer at full draw, then springs to the bow plane.
string_top=(bow_x+.10,bow_y,1.92)
string_bottom=(bow_x+.02,bow_y,.10)
string_draw=(bow_x+.02,draw_y,arrow_z)
mesh=bpy.data.meshes.new('Bowstring mesh')
mesh.from_pydata([string_top,string_draw,string_bottom],[(0,1),(1,2)],[])
mesh.update()
string_obj=bpy.data.objects.new('Bowstring | flexes under full draw',mesh)
arch.objects.link(string_obj); assign(string_obj,stringmat)
bev=string_obj.modifiers.new('Fine bowstring thickness','BEVEL')
bev.width=.012; bev.segments=3
basis=string_obj.shape_key_add(name='Rest | string at bow')
drawn=string_obj.shape_key_add(name='Full draw | string pulled to face')
drawn.data[1].co=string_draw
basis.data[1].co=(bow_x+.02,bow_y,arrow_z)
drawn.value=1.0
drawn.keyframe_insert('value',frame=1)
drawn.keyframe_insert('value',frame=35)
drawn.value=0.0
drawn.keyframe_insert('value',frame=37)
drawn.keyframe_insert('value',frame=120)

# Arrow is nocked at the string, shaft aligned directly downrange (+Y).
arrow_tail=Vector((bow_x+.02,draw_y,arrow_z))
arrow_tip=Vector((bow_x+.02,cy+1.78,arrow_z))
arrow_root=bpy.data.objects.new('ARROW ROOT | nocked then released',None)
fx.objects.link(arrow_root)
arrow_root.empty_display_type='PLAIN_AXES'
arrow_root.location=arrow_tail

shaft=cyl('Cedar arrow shaft',arrow_tail,arrow_tip,.022,metal,12)
move_to(shaft,fx)
tip=uv('Arrowhead | blue energy',arrow_tip,(.075,.14,.075),blue)
move_to(tip,fx)
headcone=cone('Arrow point',(arrow_tip.x,arrow_tip.y+.17,arrow_tip.z),.08,.32,blue,8)
headcone.rotation_euler[0]=-math.pi/2
move_to(headcone,fx)
# Two small fletchings at the nock end.
for side in [-1,1]:
    fin=uv('Arrow fletching',(arrow_tail.x+side*.045,arrow_tail.y+.17,arrow_tail.z),
           (.014,.12,.035),mat('Fletching | dark blue',(0.055,.085,.14)))
    move_to(fin,fx)

# Parent all arrow components without changing their visible world positions.
for ob in [shaft,tip,headcone]+[o for o in fx.objects if o.name.startswith('Arrow fletching')]:
    world_matrix=ob.matrix_world.copy()
    ob.parent=arrow_root
    ob.matrix_world=world_matrix

# Stance and arms: square shoulders, planted legs, extended bow arm.
left_sh=(cx-.43,cy,.99)
left_el=(cx-.46,cy+.40,.96)
left_hand=(bow_x,bow_y,arrow_z)
right_sh=(cx+.43,cy,1.00)
right_el=(cx+.27,cy-.02,1.17)
right_hand=(bow_x+.08,draw_y-.02,1.10)

# Bow arm is deliberately static through release and follow-through.
for a,b,r in [(left_sh,left_el,.13),(left_el,left_hand,.105)]:
    move_to(beam('Bow arm | steady extension',a,b,r,cloth),arch)
bow_glove=uv('Bow hand | gripping riser',left_hand,(.13,.13,.13),armour)
move_to(bow_glove,arch)

# Drawing arm reaches the string. The forearm and glove are grouped around the elbow
# so the hand can complete a small, natural rearward follow-through after release.
upper=beam('Drawing upper arm',right_sh,right_el,.13,cloth); move_to(upper,arch)
forearm=beam('Drawing forearm | release hand',right_el,right_hand,.105,cloth); move_to(forearm,arch)
glove=uv('Drawing fingers | on bowstring',right_hand,(.12,.12,.12),armour); move_to(glove,arch)

# Animate the drawing forearm as a linked assembly around the elbow.
# Parenting at the elbow makes the hand and forearm rotate together, rather
# than allowing the glove to slide independently through the arm.
draw_pivot=bpy.data.objects.new('RIG | drawing elbow pivot',None)
arch.objects.link(draw_pivot)
draw_pivot.empty_display_type='SPHERE'; draw_pivot.empty_display_size=.09
draw_pivot.location=right_el
for part in (forearm,glove):
    world=part.matrix_world.copy()
    part.parent=draw_pivot
    part.matrix_world=world
# Hold the full-draw anchor, then let the drawing hand travel back naturally.
draw_pivot.rotation_mode='XYZ'
draw_pivot.rotation_euler=(0,0,0)
draw_pivot.keyframe_insert('rotation_euler',frame=1)
draw_pivot.keyframe_insert('rotation_euler',frame=35)
draw_pivot.rotation_euler=(math.radians(2),0,math.radians(22))
draw_pivot.keyframe_insert('rotation_euler',frame=38)
draw_pivot.rotation_euler=(math.radians(1),0,math.radians(15))
draw_pivot.keyframe_insert('rotation_euler',frame=43)
draw_pivot.keyframe_insert('rotation_euler',frame=120)
# Tiny breathing/settling motion in the torso; feet and planted stance stay fixed.
torso=bpy.data.objects.get('Armoured torso')
if torso:
    base_scale=torso.scale.copy()
    for f, factor in [(1,1.0),(18,1.012),(34,1.006),(38,1.0),(120,1.0)]:
        torso.scale=base_scale*factor
        torso.keyframe_insert('scale',frame=f)

# Arrow release: it remains nocked until frame 35, then accelerates straight forward.
arrow_root.location=arrow_tail
arrow_root.keyframe_insert('location',frame=1)
arrow_root.keyframe_insert('location',frame=35)
arrow_root.location=arrow_tail+Vector((0,2.8,0.02))
arrow_root.keyframe_insert('location',frame=40)
arrow_root.location=arrow_tail+Vector((0,19,.35))
arrow_root.keyframe_insert('location',frame=75)
arrow_root.location=arrow_tail+Vector((0,48,1.0))
arrow_root.keyframe_insert('location',frame=120)

# Blue energy trail is parented to the arrow, so it travels with the projectile.
# Its local negative-Y direction leaves a visible luminous wake behind the arrowhead.
trail=curve_obj('Blue arrow trail | travelling wake',[
    (0,-.25,0), (0,-1.25,0), (0,-2.8,0)
],.035,blue,fx)
trail.parent=arrow_root
trail.location=(0,0,0)
trail.scale=(0,0,0); trail.keyframe_insert('scale',frame=36)
trail.scale=(1,1,1); trail.keyframe_insert('scale',frame=43)
trail.scale=(.65,.65,.65); trail.keyframe_insert('scale',frame=82)

# Camera: composed archer close-up, then a smooth forward pursuit of the arrow.
cam_data=bpy.data.cameras.new('35mm anamorphic camera'); cam=bpy.data.objects.new('CAMERA | archer-to-arrow tracking move',cam_data); scene.collection.objects.link(cam)
cam_data.lens=42; cam_data.sensor_width=36
scene.camera=cam
def aim(obj, target):
    obj.rotation_euler=(Vector(target)-obj.location).to_track_quat('-Z','Y').to_euler()
# A moving target empty allows the camera to pan naturally from the archer to the arrow.
cam_target=bpy.data.objects.new('CAMERA TARGET | archer then arrow',None)
scene.collection.objects.link(cam_target); cam_target.empty_display_type='SPHERE'; cam_target.empty_display_size=.12
cam_target.location=(-.9,1.0,1.05); cam_target.keyframe_insert('location',frame=1)
cam_target.location=(-.9,2.5,1.05); cam_target.keyframe_insert('location',frame=34)
cam_target.location=(arrow_tail.x,arrow_tail.y+3.0,arrow_tail.z); cam_target.keyframe_insert('location',frame=43)
cam_target.location=(arrow_tail.x,arrow_tail.y+15.0,arrow_tail.z+.25); cam_target.keyframe_insert('location',frame=75)
cam_target.location=(arrow_tail.x,arrow_tail.y+44.0,arrow_tail.z+.9); cam_target.keyframe_insert('location',frame=120)
track=cam.constraints.new(type='TRACK_TO'); track.name='Track shot subject'; track.target=cam_target
track.track_axis='TRACK_NEGATIVE_Z'; track.up_axis='UP_Y'
cam.location=(-2.0,-7.8,2.15); cam.keyframe_insert('location',frame=1)
cam.location=(-1.35,-4.8,1.75); cam.keyframe_insert('location',frame=34)
cam.location=(arrow_tail.x,-1.5,arrow_tail.z+.35); cam.keyframe_insert('location',frame=43)
cam.location=(arrow_tail.x,arrow_tail.y+9.0,arrow_tail.z+.6); cam.keyframe_insert('location',frame=75)
cam.location=(arrow_tail.x,arrow_tail.y+36.0,arrow_tail.z+1.0); cam.keyframe_insert('location',frame=120)

# Lighting: cool moon key, soft fill, blue rim
def area(name, loc, target, power, color, size):
    d=bpy.data.lights.new(name,'AREA'); o=bpy.data.objects.new(name,d); scene.collection.objects.link(o)
    o.location=loc; d.energy=power; d.color=color; d.shape='DISK'; d.size=size; aim(o,target); return o
area('Moonlight | cool overhead',(-8,-2,13),(0,5,0),1800,(.40,.58,1.0),9)
area('Blue forest rim',(7,8,9),(0,0,1),1200,(.12,.32,1.0),7)
area('Soft archer fill',(1,-8,4),(-1,0,1),450,(.48,.60,1.0),5)
# point glow at arrowhead
ld=bpy.data.lights.new('Arrow blue spill','POINT'); lo=bpy.data.objects.new('Arrow blue spill',ld); scene.collection.objects.link(lo)
ld.energy=90; ld.color=(.02,.2,1); ld.shadow_soft_size=1
lo.location=arrow_tip; lo.parent=arrow_root

# Low fog volume for blue-hour depth
fogmat=bpy.data.materials.new('Atmosphere | subtle blue mist'); fogmat.use_nodes=True
nodes=fogmat.node_tree.nodes; nodes.clear()
out=nodes.new('ShaderNodeOutputMaterial'); vol=nodes.new('ShaderNodeVolumePrincipled')
vol.inputs['Color'].default_value=(.18,.27,.42,1); vol.inputs['Density'].default_value=.012
fogmat.node_tree.links.new(vol.outputs['Volume'],out.inputs['Volume'])
bpy.ops.mesh.primitive_cube_add(size=2, location=(0,10,4))
fog=bpy.context.object; fog.name='Atmospheric haze volume'; fog.scale=(45,55,18); assign(fog,fogmat); move_to(fog,fx)
# Hide volume in viewport wire display
fog.display_type='WIRE'

# Compositor: gentle glow around blue arrow and anamorphic streak
scene.use_nodes=True
nt=scene.node_tree; nt.nodes.clear()
rl=nt.nodes.new('CompositorNodeRLayers')
gl=nt.nodes.new('CompositorNodeGlare'); gl.glare_type='FOG_GLOW'; gl.quality='HIGH'; gl.threshold=1.5; gl.size=8
comp=nt.nodes.new('CompositorNodeComposite')
nt.links.new(rl.outputs['Image'],gl.inputs['Image']); nt.links.new(gl.outputs['Image'],comp.inputs['Image'])

# Camera depth of field: focus shifts from the archer to the arrow after release.
cam_data.dof.use_dof=True
cam_data.dof.focus_object=None
cam_data.dof.focus_distance=9.0
cam_data.dof.keyframe_insert('focus_distance',frame=1)
cam_data.dof.focus_distance=7.0
cam_data.dof.keyframe_insert('focus_distance',frame=34)
cam_data.dof.focus_distance=5.0
cam_data.dof.keyframe_insert('focus_distance',frame=43)
cam_data.dof.focus_distance=12.0
cam_data.dof.keyframe_insert('focus_distance',frame=75)
cam_data.dof.focus_distance=18.0
cam_data.dof.keyframe_insert('focus_distance',frame=120)
cam_data.dof.aperture_fstop=3.5
cam_data.dof.aperture_blades=7
# Enable motion blur for the fast projectile and the forward-moving camera.
scene.render.use_motion_blur=True
# Linear keyframe interpolation for intentional camera/arrow timing
for ob in [cam,cam_target,arrow_root,trail,string_obj]:
    if ob.animation_data and ob.animation_data.action:
        for fc in ob.animation_data.action.fcurves:
            for kp in fc.keyframe_points: kp.interpolation='BEZIER'
# Bowstring snaps forward sharply at release; drawing arm follows through.
for animated in (string_obj, draw_pivot):
    if animated.animation_data and animated.animation_data.action:
        for fc in animated.animation_data.action.fcurves:
            for kp in fc.keyframe_points: kp.interpolation='BEZIER'
if torso and torso.animation_data and torso.animation_data.action:
    for fc in torso.animation_data.action.fcurves:
        for kp in fc.keyframe_points: kp.interpolation='BEZIER'
# Timeline markers
for frame,label in [(1,'Archer settles into stance'),(18,'Full draw and steady aim'),(35,'Finger release'),(38,'Drawing arm follow-through'),(40,'Arrow clears bow'),(43,'Camera acquires arrow'),(75,'Arrow pursuit through forest'),(120,'Arrow through forest')]:
    scene.timeline_markers.new(label,frame=frame)
scene.frame_set(1)
# Set viewport to camera view and save render settings
for screen in bpy.data.screens:
    for ar in screen.areas:
        if ar.type=='VIEW_3D':
            ar.spaces.active.region_3d.view_perspective='CAMERA'
scene.render.image_settings.file_format='PNG'
scene.render.filepath='//hawkeye_scene1A_'
print('Scene 1A created. Press Space to preview; render frames 1–120.')

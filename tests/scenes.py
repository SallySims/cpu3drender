"""A small but feature-rich Blender-style scene used by the importer / viewer tests."""
import textwrap

RICH = textwrap.dedent('''
    import bpy, math
    from mathutils import Vector
    bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 25
    scene.render.fps = 24
    scene.render.resolution_x, scene.render.resolution_y = 640, 360
    scene.world.color = (0.02, 0.03, 0.06)

    def mat(name, color, metallic=0.0, rough=0.5):
        m = bpy.data.materials.new(name); m.use_nodes = True
        bs = m.node_tree.nodes.get('Principled BSDF')
        bs.inputs['Base Color'].default_value = (*color, 1)
        bs.inputs['Metallic'].default_value = metallic; bs.inputs['Roughness'].default_value = rough
        return m, bs

    # flat cube in the middle
    bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 5, 1))
    cube = bpy.context.object; cube.name = 'Cube'; cube.data.materials.append(mat('red', (.8, .1, .1))[0])
    # smooth glossy sphere with a checker texture
    m, bs = mat('checker', (1, 1, 1), rough=0.2)
    t = m.node_tree.nodes.new('ShaderNodeTexChecker'); t.inputs['Scale'].default_value = 8
    m.node_tree.links.new(t.outputs['Color'], bs.inputs['Base Color'])
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, location=(3.2, 5, 1))
    ball = bpy.context.object; ball.name = 'Ball'; ball.data.materials.append(m)
    for p in ball.data.polygons: p.use_smooth = True
    ball.location = (3.2, 5, 1); ball.keyframe_insert('location', frame=1)
    ball.location = (3.2, 5, 3); ball.keyframe_insert('location', frame=25)
    # ground
    bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 5, 0))
    bpy.context.object.name = 'Ground'; bpy.context.object.data.materials.append(mat('grey', (.4, .4, .4))[0])

    # lights
    d = bpy.data.lights.new('Sun', 'AREA'); o = bpy.data.objects.new('Sun', d); scene.collection.objects.link(o)
    o.location = (-4, -2, 9); d.energy = 3000; d.color = (1, .95, .9)
    o.rotation_euler = (Vector((0, 5, 0)) - o.location).to_track_quat('-Z', 'Y').to_euler()
    p = bpy.data.lights.new('Glow', 'POINT'); po = bpy.data.objects.new('Glow', p); scene.collection.objects.link(po)
    po.location = (0, 2, 1); p.energy = 150; p.color = (.1, .3, 1)
    # fog volume box
    fm = bpy.data.materials.new('haze'); fm.use_nodes = True
    nodes = fm.node_tree.nodes; nodes.clear(); out = nodes.new('ShaderNodeOutputMaterial'); vol = nodes.new('ShaderNodeVolumePrincipled')
    vol.inputs['Color'].default_value = (.2, .3, .5, 1); vol.inputs['Density'].default_value = 0.02
    bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 5, 2)); fog = bpy.context.object; fog.name = 'Haze'
    fog.data.materials.append(fm); fog.display_type = 'WIRE'

    cam_d = bpy.data.cameras.new('cam'); cam_d.lens = 35
    cam = bpy.data.objects.new('cam', cam_d); scene.collection.objects.link(cam); scene.camera = cam
    cam.location = (0, -6, 2.5)
    tg = bpy.data.objects.new('target', None); scene.collection.objects.link(tg); tg.location = (1.5, 5, 1)
    c = cam.constraints.new(type='TRACK_TO'); c.target = tg; c.track_axis = 'TRACK_NEGATIVE_Z'; c.up_axis = 'UP_Y'
''')

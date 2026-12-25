import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_uv_sphere_add()
bpy.ops.object.light_add(type='SUN', location=(3,-3,5))
cam_data = bpy.data.cameras.new("Cam"); cam = bpy.data.objects.new("Cam", cam_data)
bpy.context.collection.objects.link(cam); bpy.context.scene.camera = cam
cam.location = (0,-5,0); cam.rotation_euler = (1.5708,0,0)
sc = bpy.context.scene
sc.render.engine = 'BLENDER_EEVEE'
sc.render.resolution_x = 256; sc.render.resolution_y = 256
sc.render.filepath = r"D:/Projects/SkyrimToHD2/_work/_vrc_inspect/test_eevee.png"
try:
    bpy.ops.render.render(write_still=True)
    print("EEVEE OK")
except Exception as e:
    print("EEVEE FAIL", e)

import bpy, sys, json
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
fbx = argv[0]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=fbx)

print("=== OBJECTS ===")
for o in bpy.data.objects:
    print(o.type, repr(o.name), "parent=", o.parent.name if o.parent else None)
    if o.type == 'MESH':
        me = o.data
        tris = sum(len(p.vertices) - 2 for p in me.polygons)
        bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
        mn = Vector((min(v.x for v in bb), min(v.y for v in bb), min(v.z for v in bb)))
        mx = Vector((max(v.x for v in bb), max(v.y for v in bb), max(v.z for v in bb)))
        sk = len(me.shape_keys.key_blocks) if me.shape_keys else 0
        print(f"   verts={len(me.vertices)} tris={tris} mats={[m.name if m else None for m in me.materials]} vgroups={len(o.vertex_groups)} shapekeys={sk}")
        print(f"   bbox min=({mn.x:.3f},{mn.y:.3f},{mn.z:.3f}) max=({mx.x:.3f},{mx.y:.3f},{mx.z:.3f}) scale={tuple(round(x,4) for x in o.scale)}")
        if sk:
            print("   shapekey names:", [k.name for k in me.shape_keys.key_blocks][:40])

print("=== ARMATURES ===")
for o in bpy.data.objects:
    if o.type == 'ARMATURE':
        arm = o.data
        bones = arm.bones
        print("armature", o.name, "bones", len(bones), "scale", tuple(round(x,4) for x in o.scale), "rot", tuple(round(x,3) for x in o.rotation_euler))
        # print hierarchy
        def walk(b, d=0):
            head = o.matrix_world @ b.head_local
            tail = o.matrix_world @ b.tail_local
            print("  "*d + f"{b.name} head=({head.x:.3f},{head.y:.3f},{head.z:.3f}) tail=({tail.x:.3f},{tail.y:.3f},{tail.z:.3f})")
            for c in b.children:
                walk(c, d+1)
        for b in bones:
            if b.parent is None:
                walk(b)

print("=== MATERIALS ===")
for m in bpy.data.materials:
    print("mat", m.name, "use_nodes", m.use_nodes)
    if m.use_nodes:
        for n in m.node_tree.nodes:
            if n.type == 'TEX_IMAGE' and n.image:
                print("   tex", n.image.name, n.image.size[:])

print("=== ACTIONS ===")
for a in bpy.data.actions:
    print("action", a.name)

import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath="Milltina.fbx")
for o in bpy.data.objects:
    if o.type=='MESH' and o.name in ('Milltina_body','Body','Milltina_cloth_skirt'):
        me=o.data
        print(o.name,'uvs',[u.name for u in me.uv_layers],'colors',[c.name for c in me.color_attributes],'vg',[g.name for g in o.vertex_groups][:20])
        # check max influences per vertex
        mx=max(len([g for g in v.groups if g.weight>0]) for v in me.vertices)
        print('  max influences', mx, 'polys quads/tris', sum(1 for p in me.polygons if len(p.vertices)==4), sum(1 for p in me.polygons if len(p.vertices)==3))
# armature pose check: arms along X -> T-pose; check root scale
arm=[o for o in bpy.data.objects if o.type=='ARMATURE'][0]
print('arm matrix scale', tuple(round(x,4) for x in arm.matrix_world.to_scale()), 'loc', tuple(round(x,3) for x in arm.matrix_world.translation))
names=[b.name for b in arm.data.bones]
import collections
pref=collections.Counter(n.split('_')[0] for n in names)
print('bone prefixes', pref.most_common(25))

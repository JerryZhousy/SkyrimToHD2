import bpy, sys, os

argv = sys.argv[sys.argv.index("--") + 1:]
src_fbx, out_fbx = argv[0], argv[1]
keep_prefixes = ("Milltina_body", "Body", "Milltina_hair_")

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src_fbx)

removed, kept = [], []
for ob in list(bpy.data.objects):
    if ob.type == "MESH":
        if ob.name in ("Milltina_body", "Body") or ob.name.startswith("Milltina_hair_"):
            kept.append(ob.name)
        else:
            removed.append(ob.name)
            bpy.data.objects.remove(ob, do_unlink=True)

print("KEPT:", kept)
print("REMOVED:", len(removed), removed)

bpy.ops.export_scene.fbx(
    filepath=out_fbx,
    use_selection=False,
    object_types={"ARMATURE", "MESH"},
    path_mode="AUTO",
    embed_textures=False,
    add_leaf_bones=False,
    use_mesh_modifiers=True,
)
print("EXPORTED", out_fbx)

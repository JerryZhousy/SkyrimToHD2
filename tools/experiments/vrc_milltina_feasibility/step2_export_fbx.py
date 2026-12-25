import bpy, sys, json
from pathlib import Path
import numpy as np
from mathutils import Vector

OUT = Path(r"D:/Projects/SkyrimToHD2/_work/_vrc_inspect")
FBX = OUT / "Milltina.fbx"

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(FBX))

arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
dg = bpy.context.evaluated_depsgraph_get()

def world_verts(obj):
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    M = np.array(ev.matrix_world)
    w = co @ M[:3, :3].T + M[:3, 3]
    faces = [tuple(p.vertices) for p in me.polygons]
    # UV per loop + polygon loop start/total
    uv_layer = me.uv_layers.active
    uvs = None
    if uv_layer:
        uvs = np.empty(len(me.loops) * 2, dtype=np.float32)
        uv_layer.data.foreach_get("uv", uvs)
        uvs = uvs.reshape(-1, 2)
    loop_verts = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", loop_verts)
    loop_total = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("loop_total", loop_total)
    loop_start = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("loop_start", loop_start)
    mat_idx = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", mat_idx)
    mats = [m.name if m else "" for m in me.materials]
    ev.to_mesh_clear()
    return w.astype(np.float32), loop_verts, loop_total, loop_start, uvs, mat_idx, mats

want = ["Milltina_body", "Body", "Milltina_hair_base", "Milltina_hair_front", "Milltina_hair_front_side",
        "Milltina_hair_side", "Milltina_hair_twintail"]
for name in want:
    obj = bpy.data.objects.get(name)
    if obj is None:
        print("MISSING", name); continue
    w, lv, lt, ls, uvs, mi, mats = world_verts(obj)
    np.savez_compressed(
        OUT / f"fbx_{name}.npz", pts=w, loop_verts=lv, loop_total=lt, loop_start=ls,
        uvs=uvs if uvs is not None else np.zeros((0, 2), np.float32), mat_idx=mi, mats=np.array(mats, dtype=object),
    )
    print(name, "verts", len(w), "loops", len(lv), "mats", mats)

# bone head positions (world)
bones = {}
for b in arm.data.bones:
    h = arm.matrix_world @ b.head_local
    bones[b.name] = [float(h.x), float(h.y), float(h.z)]
(OUT / "vrc_bones.json").write_text(json.dumps(bones, ensure_ascii=False, indent=1), encoding="utf-8")
print("bones", len(bones))
key = ["Hips", "Spine", "Chest", "Neck", "Head", "Shoulder_L", "Upper_arm_L", "Lower_arm_L", "Hand_L",
       "Shoulder_R", "Upper_arm_R", "Lower_arm_R", "Hand_R", "Upper_leg_L", "lower_leg_L", "Foot_L", "Toe_L",
       "Upper_leg_R", "lower_leg_R", "Foot_R", "Toe_R"]
for k in key:
    print(k, np.round(bones.get(k, [0, 0, 0]), 4))

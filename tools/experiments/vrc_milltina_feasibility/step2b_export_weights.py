import bpy, sys
from pathlib import Path
import numpy as np

OUT = Path(r"D:/Projects/SkyrimToHD2/_work/_vrc_inspect")
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(OUT / "Milltina.fbx"))

obj = bpy.data.objects["Milltina_body"]
me = obj.data
vg_names = [g.name for g in obj.vertex_groups]
print("vgroups", len(vg_names), vg_names)
# per-vertex top weights (name index -> weights)
n = len(me.vertices)
rows = []
maxinf = 0
for v in me.vertices:
    gs = sorted([(g.group, g.weight) for g in v.groups if g.weight > 0], key=lambda x: -x[1])
    maxinf = max(maxinf, len(gs))
    rows.append(gs)
print("max influences", maxinf)
# histogram of influence count
import collections
print(collections.Counter(len(r) for r in rows))
# weight sum stats
sums = np.array([sum(w for _, w in r) for r in rows])
print("weight sum min/median/max", sums.min(), np.median(sums), sums.max())
# count weights by bone
cnt = collections.Counter()
for r in rows:
    for gi, w in r:
        if w > 0.01:
            cnt[vg_names[gi]] += 1
for k, v in cnt.most_common():
    print(f"  {k}: {v}")
# save weights as arrays: bone index per (vert, slot) up to 4
W = np.zeros((n, 8), dtype=np.float32)
I = np.zeros((n, 8), dtype=np.int32)
for vi, r in enumerate(rows):
    for k, (gi, w) in enumerate(r[:8]):
        W[vi, k] = w
        I[vi, k] = gi
np.savez_compressed(OUT / "fbx_body_weights.npz", W=W, I=I, names=np.array(vg_names, dtype=object))

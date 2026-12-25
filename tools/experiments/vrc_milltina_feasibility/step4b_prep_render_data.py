import json
from pathlib import Path
import numpy as np

OUT = Path(r"D:/Projects/SkyrimToHD2/_work/_vrc_inspect")
hd2 = json.loads((OUT / "hd2_bones.json").read_text(encoding="utf-8"))
vrc = json.loads((OUT / "vrc_bones.json").read_text(encoding="utf-8"))
sim = np.load(OUT / "align_sim.npz")
s, R, t = float(sim["s"]), sim["R"], sim["t"]

def V(k): return np.array(vrc[k], dtype=np.float64)
def H(k): return np.array(hd2[k], dtype=np.float64)
def align(p): return (s * R @ np.asarray(p, dtype=np.float64).T).T + t

def rot_between(u, v):
    u = u / np.linalg.norm(u); v = v / np.linalg.norm(v)
    c = float(np.clip(u @ v, -1, 1)); ax = np.cross(u, v); sn = np.linalg.norm(ax)
    if sn < 1e-8: return np.eye(3)
    ax /= sn; ang = np.arctan2(sn, c)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)

# Head transform = chain Neck->Head
hs = align(V("Neck")); hd = H("neck")
R_head = rot_between(align(V("Head")) - hs, H("head") - hd)
hs_head = align(V("Head")); hd_head = H("head")

for name in ("Body",):
    d = np.load(OUT / f"fbx_{name}.npz", allow_pickle=True)
    pts = align(d["pts"])
    out = (pts - hs_head) @ R_head.T + hd_head
    np.savez_compressed(OUT / "vrc_face_warped.npz",
                        pts=out.astype(np.float32), loop_verts=d["loop_verts"], loop_total=d["loop_total"],
                        loop_start=d["loop_start"], uvs=d["uvs"], mat_idx=d["mat_idx"])
    print(name, "warped", len(out), "bbox", np.round(out.min(0), 3), np.round(out.max(0), 3))

# body tri list + per-loop uv for Blender textured render
b = np.load(OUT / "fbx_Milltina_body.npz", allow_pickle=True)
lv, lt, ls, uvs = b["loop_verts"], b["loop_total"], b["loop_start"], b["uvs"]
w = np.load(OUT / "vrc_body_warped.npz")
pts = w["pts"]
tris, tri_uv = [], []
for st, tt in zip(ls, lt):
    if tt == 3:
        tris.append(lv[st:st + 3]); tri_uv.append(uvs[st:st + 3])
    elif tt == 4:
        a, bb, c, dd = lv[st:st + 4]
        tris.append((a, bb, c)); tri_uv.append(uvs[[st, st + 1, st + 2]])
        tris.append((a, c, dd)); tri_uv.append(uvs[[st, st + 2, st + 3]])
np.savez_compressed(OUT / "vrc_body_render.npz", pts=pts, tris=np.array(tris, np.int64), tri_uv=np.array(tri_uv, np.float32))
print("body render tris", len(tris))

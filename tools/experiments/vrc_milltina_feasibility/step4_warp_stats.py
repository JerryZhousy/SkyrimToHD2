import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

OUT = Path(r"D:/Projects/SkyrimToHD2/_work/_vrc_inspect")
hd2 = json.loads((OUT / "hd2_bones.json").read_text(encoding="utf-8"))
vrc = json.loads((OUT / "vrc_bones.json").read_text(encoding="utf-8"))
sim = np.load(OUT / "align_sim.npz")
s, R, t = float(sim["s"]), sim["R"], sim["t"]

def V(k):
    return np.array(vrc[k], dtype=np.float64)

def H(k):
    return np.array(hd2[k], dtype=np.float64)

def align(p):
    return (s * R @ np.asarray(p, dtype=np.float64).T).T + t

def rot_between(u, v):
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    c = float(np.clip(u @ v, -1, 1))
    ax = np.cross(u, v)
    sn = np.linalg.norm(ax)
    if sn < 1e-8:
        return np.eye(3)
    ax /= sn
    ang = np.arctan2(sn, c)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)

# (vrc_bone, hd2_bone, vrc_child_or_None, hd2_child_or_None)
chain_def = [
    ("Hips", "hips", "Spine", "spine2"),
    ("Spine", "spine2", "Chest", "chest"),
    ("Chest", "chest", "Neck", "neck"),
    ("Neck", "neck", "Head", "head"),
    ("Head", "head", None, None),
]
for sv, sh in (("L", "l"), ("R", "r")):
    chain_def += [
        (f"Shoulder_{sv}", f"{sh}_clavicle", f"Upper_arm_{sv}", f"{sh}_shoulder"),
        (f"Upper_arm_{sv}", f"{sh}_shoulder", f"Lower_arm_{sv}", f"{sh}_elbow"),
        (f"Lower_arm_{sv}", f"{sh}_elbow", f"Hand_{sv}", f"{sh}_hand"),
        (f"Hand_{sv}", f"{sh}_hand", None, None),
        (f"Upper_leg_{sv}", f"{sh}_thigh", f"lower_leg_{sv}", f"{sh}_knee"),
        (f"lower_leg_{sv}", f"{sh}_knee", f"Foot_{sv}", f"{sh}_foot"),
        (f"Foot_{sv}", f"{sh}_foot", f"Toe_{sv}", f"{sh}_toe"),
        (f"Toe_{sv}", f"{sh}_toe", None, None),
    ]

# per-bone (R_b, head_src_aligned, head_dst)
bone_xf = {}
for vb, hb, vc, hc in chain_def:
    hs = align(V(vb))
    hd = H(hb)
    if vc is not None and vc in vrc and hc is not None and hc in hd2:
        R_b = rot_between(align(V(vc)) - hs, H(hc) - hd)
    elif vb == "Head":
        R_b = bone_xf["Neck"][0]
    elif vb.startswith("Hand_"):
        R_b = bone_xf["Lower_arm_" + vb[-1]][0]
    elif vb.startswith("Toe_"):
        R_b = bone_xf["Foot_" + vb[-1]][0]
    else:
        R_b = np.eye(3)
    bone_xf[vb] = (R_b, hs, hd)

# aliases
for sv in ("L", "R"):
    for f in ("Thumb", "Index", "Middle", "Ring", "Little"):
        for seg in ("Proximal", "Intermediate", "Distal"):
            bone_xf[f"{f} {seg}_{sv}"] = bone_xf[f"Hand_{sv}"]
    bone_xf[f"Upper_arm_Twist_{sv}"] = bone_xf[f"Upper_arm_{sv}"]
    bone_xf[f"Lower_arm_Twist_{sv}"] = bone_xf[f"Lower_arm_{sv}"]
    bone_xf[f"Breast_{sv}"] = bone_xf["Chest"]
    bone_xf[f"Breast_{sv}.001"] = bone_xf["Chest"]
    bone_xf[f"Butt_{sv}"] = bone_xf["Hips"]

for k in sorted(bone_xf):
    if k in ("Hips", "Chest", "Upper_arm_L", "Lower_arm_L", "Upper_leg_L", "lower_leg_L", "Foot_L"):
        ang = np.degrees(np.arccos(np.clip((np.trace(bone_xf[k][0]) - 1) / 2, -1, 1)))
        print(f"{k:16s} rot={ang:5.1f} deg  head_dst={np.round(bone_xf[k][2],3)}")

body = np.load(OUT / "fbx_Milltina_body.npz", allow_pickle=True)
pts = body["pts"].astype(np.float64)
w = np.load(OUT / "fbx_body_weights.npz", allow_pickle=True)
W, I, names = w["W"], w["I"], [str(x) for x in w["names"]]

unmapped = sorted({names[i] for i in I[W > 0] if names[i] not in bone_xf})
print("unmapped weighted bones:", unmapped)

# LBS warp
pts_a = align(pts)
out = np.zeros_like(pts_a)
wsum = np.zeros(len(pts))
for k in range(W.shape[1]):
    wk = W[:, k].astype(np.float64)
    idx = I[:, k]
    mask = wk > 0
    if not mask.any():
        continue
    for gi in np.unique(idx[mask]):
        bn = names[gi]
        sel = mask & (idx == gi)
        if bn not in bone_xf:
            continue
        R_b, hs, hd = bone_xf[bn]
        out[sel] += wk[sel, None] * ((pts_a[sel] - hs) @ R_b.T + hd)
        wsum[sel] += wk[sel]
ok = wsum > 1e-6
out[ok] /= wsum[ok, None]
out[~ok] = pts_a[~ok]
print("warped verts", ok.sum(), "fallback", (~ok).sum())

np.savez_compressed(OUT / "vrc_body_warped.npz", pts=out.astype(np.float32),
                    pts_global=align(pts).astype(np.float32), pts_raw=pts.astype(np.float32))

# HD2 body surface (units 0..4 = arms L/R, torso, legs L/R)
hd2_v, hd2_t = [], []
offset = 0
for i in range(5):
    d = np.load(OUT / f"hd2_mesh_{i}.npz")
    hd2_v.append(d["pts"].astype(np.float64))
    hd2_t.append(d["tris"].astype(np.int64) + offset)
    offset += len(d["pts"])
hd2_v = np.vstack(hd2_v)
hd2_t = np.vstack(hd2_t)
print("HD2 body verts", len(hd2_v), "tris", len(hd2_t), "bbox", np.round(hd2_v.min(0), 3), np.round(hd2_v.max(0), 3))

def sample_surface(v, tris, n_per_tri=6, seed=0):
    rng = np.random.default_rng(seed)
    tri = v[tris]
    a = rng.random((len(tris), n_per_tri, 2))
    flip = a.sum(-1) > 1
    a[flip] = 1 - a[flip]
    p = tri[:, None, 0] + a[..., :1] * (tri[:, None, 1] - tri[:, None, 0]) + a[..., 1:] * (tri[:, None, 2] - tri[:, None, 0])
    return np.vstack([v, p.reshape(-1, 3)])

hd2_surf = sample_surface(hd2_v, hd2_t, 4)
hd2_tree = cKDTree(hd2_surf)

# VRC warped surface
vrc_pts = out
# use body npz loops to triangulate
lv, lt, ls = body["loop_verts"], body["loop_total"], body["loop_start"]
tris = []
for st, tt in zip(ls, lt):
    if tt == 3:
        tris.append(lv[st:st + 3])
    elif tt == 4:
        a, b, c, d = lv[st:st + 4]
        tris.append((a, b, c)); tris.append((a, c, d))
tris = np.array(tris, dtype=np.int64)
print("VRC body tris", len(tris))
vrc_surf = sample_surface(vrc_pts, tris, 4)
vrc_tree = cKDTree(vrc_surf)

def report(tag, query_pts, tree):
    d, _ = tree.query(query_pts)
    q = np.percentile(d, [50, 75, 90, 95, 99]) * 1000
    print(f"{tag}: mean={d.mean()*1000:.1f}mm median={q[0]:.1f} p75={q[1]:.1f} p90={q[2]:.1f} p95={q[3]:.1f} p99={q[4]:.1f} max={d.max()*1000:.1f}mm | <=10mm {100*(d<=0.010).mean():.1f}% <=20mm {100*(d<=0.020).mean():.1f}% <=30mm {100*(d<=0.030).mean():.1f}%")
    return d

print("\n=== surface distance (VRC body -> HD2 body surface) ===")
d_g = report("global-sim only", align(pts), hd2_tree)
d_w = report("skeleton-conformed LBS", out, hd2_tree)
print("\n=== reverse (HD2 body verts -> VRC warped surface) ===")
report("skeleton-conformed LBS", hd2_v, vrc_tree)

# region breakdown for warped: by height / arms
z = out[:, 2]
regions = {
    "torso/chest (z 1.15-1.50, |x|<0.25)": (z > 1.15) & (z < 1.50) & (np.abs(out[:, 0]) < 0.25),
    "arms (|x|>=0.25)": np.abs(out[:, 0]) >= 0.25,
    "legs (z 0.15-0.85)": (z > 0.15) & (z < 0.85),
    "feet (z<=0.15)": z <= 0.15,
    "neck/head (z>=1.50)": z >= 1.50,
}
for name, m in regions.items():
    if m.any():
        d = d_w[m]
        print(f"  {name:36s} n={m.sum():5d} mean={d.mean()*1000:5.1f}mm p50={np.median(d)*1000:5.1f} p90={np.percentile(d,90)*1000:5.1f} <=20mm={100*(d<=0.02).mean():5.1f}%")

np.savez_compressed(OUT / "dist_stats.npz", d_w=d_w.astype(np.float32), d_g=d_g.astype(np.float32))

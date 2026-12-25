import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r"D:/Projects/SkyrimToHD2")
from skyrim_to_hd2 import vrc_pipeline as vp
from scipy.spatial import cKDTree

d = np.load(r"D:/Projects/SkyrimToHD2/out/vrc_milltina_cat_walker/_work/vrc_fit_debug.npz", allow_pickle=True)
bp = d["body_pts"]; bt = d["body_tris"]; bidx = d["body_bone_idx"]; bw = d["body_bone_w"]
bone_names = [str(x) for x in d["bone_names"]]
ov = d["outfit_pts"]; ot = d["outfit_tris"]; onames = [str(x) for x in d["outfit_names"]]
ref_v = d["ref_pts"]; ref_t = d["ref_tris"]; protect = d["protect"]
print("body verts", len(bp), "outfit parts", onames, "ref", len(ref_v))

# Build outfit surface with part ids
ps, ns, pids = [], [], []
for i, name in enumerate(onames):
    pass
# need per-part tris: reconstruct offsets from original parts? debug didn't save part offsets; derive by re-running measure? Instead compute per-part separately not possible; skip part breakdown for now.

def nearest_outfit(pts):
    P, N = [], []
    for i in range(0, len(ot), 1):
        pass
    sp, sn = vp.sample_surface_with_normals(ov, ot, n_per_tri=4)
    tree = cKDTree(sp)
    dist, idx = tree.query(pts)
    return dist, sp[idx], sn[idx]

for clr in (2.5, 4.0, 6.0):
    fitted = vp.fit_body_to_reference(bp, bt, ref_v, ref_t, protect, clearance_mm=clr, smooth_iters=12)
    dist, q, n = nearest_outfit(fitted)
    near = dist <= 25.0 / 25.4
    dot = np.einsum("ij,ij->i", fitted - q, n)
    outside = near & (dot > 1.0 / 25.4)
    print(f"clearance {clr}mm: outside_of_near={outside.sum()/near.sum():.3f} near={near.sum()} outside={outside.sum()}")

# Analyze with 2.5mm
fitted = vp.fit_body_to_reference(bp, bt, ref_v, ref_t, protect, clearance_mm=2.5, smooth_iters=12)
dist, q, n = nearest_outfit(fitted)
near = dist <= 25.0 / 25.4
dot = np.einsum("ij,ij->i", fitted - q, n)
outside = near & (dot > 1.0 / 25.4)
print("outside by protect bucket:")
for lo, hi in ((0, 0.05), (0.05, 0.3), (0.3, 0.6), (0.6, 0.95), (0.95, 1.01)):
    m = near & (protect >= lo) & (protect < hi)
    if m.sum():
        print(f"  protect [{lo},{hi}): n={m.sum():5d} outside={outside[m].mean():.2f}")
# dominant bone of outside verts
dom = bidx[np.arange(len(bidx)), np.argmax(bw, axis=1)]
print("outside by dominant bone:")
for bi in np.unique(dom[outside]):
    m = outside & (dom == bi)
    print(f"  {bone_names[int(bi)]:36s} n={m.sum():5d} mean_out_mm={dot[m].mean()*25.4:6.1f} max={dot[m].max()*25.4:6.1f}")
# height histogram of outside
z = fitted[:, 2]
print("outside by z (in):")
for lo in np.arange(20, 70, 5):
    m = near & (z >= lo) & (z < lo + 5)
    if m.sum():
        print(f"  z [{lo},{lo+5}): n={m.sum():5d} outside={outside[m].mean():.2f}")
# distance to reference surface residual
sp_ref, sn_ref = vp.sample_surface_with_normals(ref_v, ref_t, n_per_tri=4)
tree_ref = cKDTree(sp_ref)
dr, ir = tree_ref.query(fitted)
signed = np.einsum("ij,ij->i", fitted - sp_ref[ir], sn_ref[ir]) * 25.4
print("signed distance to ref surface (mm): mean %.2f p50 %.2f p90 %.2f p99 %.2f min %.1f max %.1f" % (
    signed.mean(), np.median(signed), np.percentile(signed, 90), np.percentile(signed, 99), signed.min(), signed.max()))
m_out = outside
print("outside verts signed-to-ref (mm): mean %.2f p90 %.2f" % (signed[m_out].mean(), np.percentile(signed[m_out], 90)))

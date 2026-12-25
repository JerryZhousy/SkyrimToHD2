import sys
import numpy as np
sys.path.insert(0, r"D:/Projects/SkyrimToHD2")
from skyrim_to_hd2 import vrc_pipeline as vp
from scipy.spatial import cKDTree

d = np.load(r"D:/Projects/SkyrimToHD2/out/vrc_milltina_cat_walker/_work/vrc_fit_debug.npz", allow_pickle=True)
bp = d["body_pts"]; bt = d["body_tris"]; protect = d["protect"]
ov = d["outfit_pts"]; ot = d["outfit_tris"]
ref_v = d["ref_pts"]; ref_t = d["ref_tris"]

sp_o, sn_o = vp.sample_surface_with_normals(ov, ot, n_per_tri=4)
tree_o = cKDTree(sp_o)
dst, src = vp._mesh_neighbor_arrays(bt)
n = len(bp)
mm = 1.0 / 25.4

def metrics(v):
    dist, idx = tree_o.query(v)
    q = sp_o[idx]; nrm = sn_o[idx]
    near = dist <= 25.0 * mm
    dot = np.einsum("ij,ij->i", v - q, nrm)
    outside = near & (dot > 1.0 * mm)
    return dist, q, nrm, near, dot, outside

def push_inside(v, clearance_mm=2.0, near_mm=22.0, iters=5, smooth=4, taper_lo=6.0):
    for it in range(iters):
        dist, idx = tree_o.query(v)
        q = sp_o[idx]; nrm = sn_o[idx]
        signed_mm = np.einsum("ij,ij->i", v - q, nrm) / mm
        dist_mm = dist / mm
        need = (dist_mm <= near_mm) & (signed_mm > -clearance_mm)
        # taper push near the edge of the influence radius
        w = np.clip((near_mm - dist_mm) / max(near_mm - taper_lo, 1e-6), 0.0, 1.0)
        push_mm = np.where(need, -(signed_mm + clearance_mm) * w, 0.0)
        disp = (push_mm * mm)[:, None] * nrm * protect[:, None]
        disp = vp._laplacian_smooth_field(disp, dst, src, n, smooth, 0.5)
        disp *= protect[:, None]
        v = v + disp
    return v

v_ref = vp.fit_body_to_reference(bp, bt, ref_v, ref_t, protect, clearance_mm=2.5, smooth_iters=12)
dist, q, nrm, near, dot, outside = metrics(v_ref)
print("after ref-fit: outside_of_near=%.3f (near=%d out=%d)" % (outside.sum() / near.sum(), near.sum(), outside.sum()))

for clr in (1.5, 2.5, 4.0):
    v = push_inside(v_ref.copy(), clearance_mm=clr)
    dist, q, nrm, near, dot, outside = metrics(v)
    disp = np.linalg.norm(v - v_ref, axis=1) / mm
    print("push clr=%.1f: outside_of_near=%.3f out=%d | move mean %.1f p90 %.1f max %.1f mm" % (
        clr, outside.sum() / near.sum(), outside.sum(), disp.mean(), np.percentile(disp, 90), disp.max()))

# check signed distance to ref surface after push (should stay close)
sp_r, sn_r = vp.sample_surface_with_normals(ref_v, ref_t, n_per_tri=4)
tr = cKDTree(sp_r)
v = push_inside(v_ref.copy(), clearance_mm=2.0)
dr, ir = tr.query(v)
signed = np.einsum("ij,ij->i", v - sp_r[ir], sn_r[ir]) / mm
print("signed to ref after push: mean %.2f p50 %.2f p90 %.2f p99 %.2f min %.1f" % (
    signed.mean(), np.median(signed), np.percentile(signed, 90), np.percentile(signed, 99), signed.min()))
np.savez_compressed(r"D:/Projects/SkyrimToHD2/out/vrc_milltina_cat_walker/_work/vrc_fit_after_push.npz", pts=v.astype(np.float32))

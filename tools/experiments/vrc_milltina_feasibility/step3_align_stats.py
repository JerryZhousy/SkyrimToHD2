import json, sys
from pathlib import Path
import numpy as np

OUT = Path(r"D:/Projects/SkyrimToHD2/_work/_vrc_inspect")
hd2 = json.loads((OUT / "hd2_bones.json").read_text(encoding="utf-8"))
vrc = json.loads((OUT / "vrc_bones.json").read_text(encoding="utf-8"))

def P(d, k):
    return np.array(d[k], dtype=np.float64)

# torso + legs + head correspondences (exclude arms: VRC is pure T-pose, HD2 is A-pose)
pairs = [
    ("Hips", "hips"), ("Spine", "spine2"), ("Chest", "chest"), ("Neck", "neck"), ("Head", "head"),
    ("Upper_leg_L", "l_thigh"), ("Upper_leg_R", "r_thigh"),
    ("lower_leg_L", "l_knee"), ("lower_leg_R", "r_knee"),
    ("Foot_L", "l_foot"), ("Foot_R", "r_foot"),
    ("Toe_L", "l_toe"), ("Toe_R", "r_toe"),
]
A = np.stack([P(vrc, a) for a, _ in pairs])   # source (VRC)
B = np.stack([P(hd2, b) for _, b in pairs])   # target (HD2)

def umeyama(src, dst, with_scale=True):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    H = xd.T @ xs / len(src)
    U, S, Vt = np.linalg.svd(H)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    if with_scale:
        var_s = (xs ** 2).sum() / len(src)
        s = np.trace(np.diag(S) @ D) / var_s
    else:
        s = 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t

s, R, t = umeyama(A, B, True)
print("scale", round(s, 5))
print("R=\n", np.round(R, 4))
print("t=", np.round(t, 4))
ang = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
print("yaw deg", round(ang, 2))
pred = (A @ R.T) * s + t
err = np.linalg.norm(pred - B, axis=1)
for (a, b), e, pv, bv in zip(pairs, err, pred, B):
    print(f"  {a:14s}->{b:8s} err={e*1000:7.1f} mm   vrc->{np.round(pv,3)} hd2={np.round(bv,3)}")

# arm direction comparison (after transform)
for side_v, side_h in (("L", "l"), ("R", "r")):
    sh = s * R @ P(vrc, f"Upper_arm_{side_v}") + t
    el = s * R @ P(vrc, f"Lower_arm_{side_v}") + t
    hd = s * R @ P(vrc, f"Hand_{side_v}") + t
    d_src = el - sh
    d_hd2 = P(hd2, f"{side_h}_elbow") - P(hd2, f"{side_h}_shoulder")
    cosang = d_src @ d_hd2 / (np.linalg.norm(d_src) * np.linalg.norm(d_hd2))
    print(f"arm {side_v}: VRC upper-arm dir {np.round(d_src/np.linalg.norm(d_src),3)}  HD2 {np.round(d_hd2/np.linalg.norm(d_hd2),3)}  angle={np.degrees(np.arccos(np.clip(cosang,-1,1))):.1f} deg")
    print(f"   shoulder vrc->{np.round(sh,3)} hd2={np.round(P(hd2, f'{side_h}_shoulder'),3)}; elbow vrc->{np.round(el,3)} hd2={np.round(P(hd2, f'{side_h}_elbow'),3)}; hand vrc->{np.round(hd,3)} hd2={np.round(P(hd2, f'{side_h}_hand'),3)}")

# arm span / height
print("VRC height (head top approx from bbox later), HD2 hips z", hd2["hips"][2], "VRC hips z", vrc["Hips"][2])
np.savez(OUT / "align_sim.npz", s=s, R=R, t=t)

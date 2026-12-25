import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(r"D:/Projects/SkyrimToHD2")
sys.path.insert(0, str(ROOT))
OUT = ROOT / "_work" / "_vrc_inspect"

from skyrim_to_hd2.config import ProjectConfig
from skyrim_to_hd2.hd2_base_mod import (
    resolve_hd2_base_mod,
    extract_world_lod0_meshes_from_patch,
    _extract_hd2_bone_positions,
)

cfg = ProjectConfig()
spec = "milltina lune eclipse 替换dp-8 换弹中_AR693388"
base = resolve_hd2_base_mod(cfg, spec)
print("base:", base.display_name, base.body_patch_path)
print("units: visual", len(base.visual_body_units), "helmet", len(base.helmet_units), "spare", len(base.spare_units))
for u in base.visual_body_units:
    print(f"  unit 0x{u.unit_hex} slot={u.slot} bt={u.body_type} pt={u.piece_type} v={u.num_vertices} bones={u.total_bones} z=[{u.min_z_world:.3f},{u.max_z_world:.3f}]")

meshes = extract_world_lod0_meshes_from_patch(cfg, base.body_patch_path)
print("lod0 meshes:", len(meshes))
meta = []
for i, (uid, pts, tris) in enumerate(meshes):
    mn, mx = pts.min(0), pts.max(0)
    print(f"  [{i}] {uid} verts={len(pts)} tris={len(tris)} bbox min={np.round(mn,3)} max={np.round(mx,3)}")
    np.savez_compressed(OUT / f"hd2_mesh_{i}.npz", pts=pts, tris=tris, uid=uid)
    meta.append({"i": i, "uid": uid, "nverts": int(len(pts)), "ntris": int(len(tris))})

bones = _extract_hd2_bone_positions(cfg, base)
print("hd2 bones with positions:", len(bones))
for k in sorted(bones):
    if any(s in k.lower() for s in ("hip", "pelvis", "spine", "chest", "neck", "head", "arm", "hand", "leg", "foot", "toe", "shoulder", "clav", "thigh", "calf", "shin", "knee", "elbow", "wrist", "ankle")):
        print(f"  {k}: {np.round(bones[k], 4)}")
(OUT / "hd2_bones.json").write_text(json.dumps({k: [float(x) for x in v] for k, v in bones.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
(OUT / "hd2_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

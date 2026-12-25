import hashlib, io, json, sys, tarfile, tempfile
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, r"D:\Projects\SkyrimToHD2")
from skyrim_to_hd2.vrc_worker import resolve_vrc_outfit_source, resolve_vrc_outfit_materials, _composite_liltoon_material, _mat_texture_guid, _mat_prop_float, _mat_color

root = Path(tempfile.mkdtemp())
pkg_dir = root / "Sax_Board"
pkg_dir.mkdir(parents=True)
base_png = root / "base.png"
Image.new("RGB", (4, 4), (255, 255, 255)).save(base_png)
mask_png = root / "mask.png"
mask = np.zeros((4, 4), dtype=np.uint8)
mask[:, :2] = 255
Image.fromarray(mask, "L").save(mask_png)

def write_up(path, files):
    guids = {}
    with tarfile.open(path, "w:gz") as tf:
        for rel, blob in files:
            guid = hashlib.md5(rel.encode("utf-8")).hexdigest()
            guids[rel] = guid
            for name, data in (("pathname", rel.encode("utf-8")), ("asset", blob)):
                info = tarfile.TarInfo(f"{guid}/{name}")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return guids

files = [("FBX/Outfit.fbx", b"fbx"), ("Texture/base.png", base_png.read_bytes()), ("Texture/mask.png", mask_png.read_bytes())]
g0 = write_up(pkg_dir / "tmp.unitypackage", files)
(pkg_dir / "tmp.unitypackage").unlink()
base_g, mask_g = g0["Texture/base.png"], g0["Texture/mask.png"]
mat_text = (
    "m_Name: UV1_Sax\n"
    f"- _BaseMap:\n    m_Texture: {{fileID: 2800000, guid: {base_g}, type: 3}}\n"
    "- _Color: {r: 1, g: 1, b: 1, a: 1}\n"
    "- _Color2nd: {r: 0.2, g: 0.2, b: 0.2, a: 1}\n"
    "    - _UseMain2ndTex: 1\n"
    f"- _Main2ndTex:\n    m_Texture: {{fileID: 2800000, guid: {base_g}, type: 3}}\n"
    f"- _Main2ndBlendMask:\n    m_Texture: {{fileID: 2800000, guid: {mask_g}, type: 3}}\n"
    "    - _Main2ndTexBlendMode: 0\n"
    "    - _Main2ndEnableLighting: 1\n"
    "    - _UseMain3rdTex: 0\n"
).encode("utf-8")
print("guid base:", _mat_texture_guid(mat_text.decode(), ("_BaseMap", "_BaseColorMap", "_MainTex", "_BaseColorTex")))
print("use2:", _mat_prop_float(mat_text.decode(), "_UseMain2ndTex", 0))
print("color:", _mat_color(mat_text.decode()))
mat_files = [("FBX/Outfit.fbx", b"fbx"), ("Material/UV1/UV1_Sax.mat", mat_text), ("Prefab/Sax.prefab", b"m_Name: Sax\n")]
write_up(pkg_dir / "Sax_Outfit_v1.0.unitypackage", mat_files)
work = root / "work_comp"
out_res = resolve_vrc_outfit_source(pkg_dir, work_dir=work, avatar="Airi")
print("guid_abs keys:", list(out_res["guid_abs"].keys())[:5], "base_g in?", base_g in out_res["guid_abs"])
matp = Path(out_res["unpacked_dir"]) / "Material/UV1/UV1_Sax.mat"
print("mat exists:", matp.is_file())
if matp.is_file():
    print("comp:", _composite_liltoon_material(matp, out_res["guid_abs"], work / "vrc_outfit" / "composited"))
info = resolve_vrc_outfit_materials(out_res, ["UV1"], color="Sax", work_dir=work)
print("info:", info)

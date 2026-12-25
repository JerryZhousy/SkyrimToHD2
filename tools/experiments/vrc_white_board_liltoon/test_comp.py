import json, sys, time
from pathlib import Path
from PIL import Image, ImageDraw

sys.path.insert(0, r"D:\Projects\SkyrimToHD2")
from skyrim_to_hd2 import vrc_worker as vw

base_dir = Path(r"D:\Projects\SkyrimToHD2\out\vrc_airi_white_board\_work\vrc_outfit\White_Board_53b6315a")
res = json.loads((base_dir / "_resolved.json").read_text(encoding="utf-8"))
work = Path(r"D:\Projects\SkyrimToHD2\_work\_wb_tex\comp_test")
slots = ["UV1", "UV2", "UV3", "UV4", "UV5", "Glasses"]
for color in sys.argv[1:] or ["Sax_and_Black", "White"]:
    t0 = time.time()
    info = vw.resolve_vrc_outfit_materials(res, slots, color=color, work_dir=work)
    print("==", color, f"{time.time()-t0:.2f}s")
    for k, v in info.items():
        print("  ", k, {kk: vv for kk, vv in v.items() if kk != "png"}, Path(v["png"]).name if v.get("png") else None)
    # contact sheet
    S = 384
    sheet = Image.new("RGB", (len(slots) * S, S + 20), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for i, k in enumerate(slots):
        v = info.get(k) or {}
        if v.get("png") and Path(v["png"]).is_file():
            im = Image.open(v["png"]).convert("RGB").resize((S, S))
            sheet.paste(im, (i * S, 20))
        d.text((i * S + 4, 3), f"{color}/{k} {v.get('mat', '')}", fill=(255, 255, 255))
    outp = work / f"sheet_{color}.png"
    sheet.save(outp)
    print("saved", outp)

from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import numpy as np

OUT = Path(r"D:/Projects/SkyrimToHD2/_work/_vrc_inspect")
P = OUT / "panels"
body_w, body_h = 480, 840
head_w, head_h = 480, 520
cols = 4
pad = 8
label_h = 34
header_h = 92
footer_h = 132
row_h = [body_h + label_h, body_h + label_h, head_h + label_h]
W = cols * body_w + (cols + 1) * pad
H = header_h + sum(row_h) + len(row_h) * pad + footer_h
sheet = Image.new("RGB", (W, H), (246, 247, 250))
dr = ImageDraw.Draw(sheet)
f_title = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 30)
f_sub = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 18)
f_lab = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 20)
f_foot = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 19)

dr.text((pad + 10, 14), "VRC Milltina FBX → HD2 基底素体 可行性验证", font=f_title, fill=(20, 24, 34))
dr.text((pad + 12, 56), "基底: milltina lune eclipse 替换dp-8 换弹中_AR693388  |  VRC Milltina.fbx (296骨 / 身体 15,803v) 经 Umeyama 相似变换 + 逐骨 FK 刚体 + 线性混合蒙皮 对齐到 HD2 静息骨架", font=f_sub, fill=(70, 76, 90))

rows = [
    [("hd2_front", "① HD2 基底素体（灰模）", body_w, body_h),
     ("vrc_front", "② VRC 素体对齐后（贴图）", body_w, body_h),
     ("heat_front", "③ 到 HD2 表面距离热力图（正面）", body_w, body_h),
     ("overlay_front", "④ 叠加（灰=HD2，青=VRC）", body_w, body_h)],
    [("hd2_side", "① HD2 基底素体 侧面", body_w, body_h),
     ("vrc_side", "② VRC 素体对齐后 侧面", body_w, body_h),
     ("heat_side", "③ 距离热力图（侧面）", body_w, body_h),
     ("overlay_side", "④ 叠加 侧面", body_w, body_h)],
    [("hd2head_front", "HD2 头部 Unit（含发）正面", head_w, head_h),
     ("vrcface_front", "VRC 头部网格 正面（贴图）", head_w, head_h),
     ("hd2head_side", "HD2 头部 Unit 侧面", head_w, head_h),
     ("vrcface_side", "VRC 头部网格 侧面（仅面部壳）", head_w, head_h)],
]
y = header_h
for ri, row in enumerate(rows):
    rh = row_h[ri]
    for ci, (name, lab, w, h) in enumerate(row):
        x = pad + ci * (body_w + pad)
        img = Image.open(P / f"{name}.png").convert("RGB")
        if img.size != (w, h):
            img = img.resize((w, h), Image.LANCZOS)
        cell_h = rh - label_h
        cell = Image.new("RGB", (w, cell_h), (196, 199, 205))
        cell.paste(img, (0, max(0, (cell_h - h) // 2)))
        sheet.paste(cell, (x, y))
        dr.text((x + 8, y + rh - label_h + 4), lab, font=f_lab, fill=(28, 32, 44))
        if name.startswith("heat"):
            bar_w = 250; bx = x + w - bar_w - 16; by = y + 16; bh = 14
            stops = [(0.0, (31, 89, 242)), (0.02, (26, 204, 217)), (0.04, (250, 209, 38)), (0.06, (230, 38, 31))]
            xs = [s[0] for s in stops]
            for i in range(bar_w):
                mm = i / (bar_w - 1) * 0.06
                col = tuple(int(np.interp(mm, xs, [s[1][c] for s in stops])) for c in range(3))
                dr.line([(bx + i, by), (bx + i, by + bh)], fill=col)
            for lab_t, mm in (("0", 0.0), ("20", 0.02), ("40", 0.04), ("60+ mm", 0.06)):
                px = bx + int(mm / 0.06 * (bar_w - 1))
                dr.text((px - 10, by + bh + 2), lab_t, font=f_sub, fill=(30, 34, 46))
    y += rh + pad

stats = [
    "表面偏差（VRC 对齐后 → HD2 素体表面，15,803 顶点）：平均 40.5 mm ｜ 中位 26.0 mm ｜ P90 115.4 mm ｜ ≤20 mm 占 40.9% ｜ ≤30 mm 占 54.2%",
    "反向（HD2 素体顶点 → VRC 对齐后表面）：平均 29.1 mm ｜ 中位 24.6 mm ｜ P90 61.5 mm；分区：腿 14.6 mm ｜ 臂 22.7 mm ｜ 躯干 39.0 mm ｜ 脚 97.2 mm ｜ 颈头 52.1 mm",
    "对照：仅全局相似变换（不随骨变形）时中位偏差 52.7 mm / P90 393.6 mm。结论：骨架对齐后形态接近，但脚部（踮脚姿态）与躯干（胸腰比例）仍有厘米级差异，需再做 RBF 非刚性贴合才能替换现有基底网格。",
]
fy = H - footer_h + 10
for i, line in enumerate(stats):
    dr.text((pad + 12, fy + i * 36), line, font=f_foot, fill=(30, 36, 50) if i < 2 else (150, 40, 40))

out_path = Path(r"D:/Projects/SkyrimToHD2/out/_vrc_milltina_feasibility.png")
out_path.parent.mkdir(parents=True, exist_ok=True)
sheet.save(out_path)
print("saved", out_path, sheet.size)

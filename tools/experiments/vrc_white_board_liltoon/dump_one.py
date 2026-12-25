import re, json, sys
from pathlib import Path
base_dir = Path(sys.argv[1])
ga = json.loads((base_dir / "_resolved.json").read_text(encoding="utf-8"))["guid_abs"]
matdir = Path(base_dir) / "unpacked/01_White_Board_Material_v1.0/Assets/Ene Collection/White Board/Material"
pat_tex = re.compile(r"- (\w+):\s*\n\s+m_Texture: \{fileID: (\d+)(?:, guid: ([0-9a-f]{32}))?")
pat_col = re.compile(r"- (\w+): \{r: ([-0-9.eE]+), g: ([-0-9.eE]+), b: ([-0-9.eE]+), a: ([-0-9.eE]+)\}")
for rel in sys.argv[2:]:
    p = matdir / rel
    t = p.read_text(encoding="utf-8", errors="replace")
    print("=====", rel)
    for m in pat_tex.finditer(t):
        if m.group(2) != "0" and m.group(3):
            print(f"  TEX {m.group(1):22s} -> {Path(ga.get(m.group(3), '?')).name}")
    for m in pat_col.finditer(t):
        n = m.group(1)
        if n in ("_Color", "_BaseColor", "_Color2nd", "_Color3rd", "_MatCapColor", "_MatCap2ndColor"):
            print(f"  COL {n:16s} {tuple(round(float(m.group(i)), 3) for i in range(2, 6))}")
    for key in ("_UseMain2ndTex", "_UseMain3rdTex", "_Main2ndTexBlendMode", "_Main3rdTexBlendMode", "_UseMatCap", "_UseMatCap2nd", "_MatCapBlend", "_MatCap2ndBlend", "_MatCapBlendMode", "_MatCap2ndBlendMode"):
        mm = re.search(r"^    - " + key + r": ([-0-9.eE]+)$", t, re.M)
        if mm:
            print(f"  {key}={mm.group(1)}", end="")
    print()

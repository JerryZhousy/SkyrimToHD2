import re, json, sys
from pathlib import Path
base_dir = Path(sys.argv[1])
ga = json.loads((base_dir / "_resolved.json").read_text(encoding="utf-8"))["guid_abs"]
matdir = Path(ga and (base_dir / "unpacked" / "01_White_Board_Material_v1.0" / "Assets" / "Ene Collection" / "White Board" / "Material"))

def prop(t, key):
    m = re.search(r"^    - " + key + r": \{r: ([-0-9.eE]+), g: ([-0-9.eE]+), b: ([-0-9.eE]+), a: ([-0-9.eE]+)\}", t, re.M)
    return tuple(round(float(m.group(i)), 3) for i in range(1, 5)) if m else None

def scalar(t, key):
    m = re.search(r"^    - " + key + r": ([-0-9.eE]+)$", t, re.M)
    return m.group(1) if m else None

def tex(t, key):
    m = re.search(r"- " + key + r":\s*\n\s+m_Texture: \{fileID: (\d+)(?:, guid: ([0-9a-f]{32}))?", t)
    if m and m.group(1) != "0" and m.group(2):
        return ga.get(m.group(2), "?")
    return ""

variants = sys.argv[2:] or ["White", "White_and_Sky", "White_and_Pink", "Sax_and_Black", "Black", "Black_and_White", "Black_and_Gray", "Gray", "Sky", "Mint", "Lime_and_Navy", "Pink", "Purple"]
for v in variants:
    print("=====", v)
    for n in range(1, 6):
        p = matdir / f"UV{n}/UV{n}_{v}.mat"
        if not p.is_file():
            print(f"  UV{n}: MISSING")
            continue
        t = p.read_text(encoding="utf-8", errors="replace")
        base = tex(t, "_BaseMap").split("White Board/")[-1].split("/")[-1]
        c = prop(t, "_Color"); c2 = prop(t, "_Color2nd"); c3 = prop(t, "_Color3rd")
        u2 = scalar(t, "_UseMain2ndTex"); u3 = scalar(t, "_UseMain3rdTex")
        bm2 = scalar(t, "_Main2ndTexBlendMode"); bm3 = scalar(t, "_Main3rdTexBlendMode")
        t2 = tex(t, "_Main2ndTex").split("White Board/")[-1].split("/")[-1]
        t3 = tex(t, "_Main3rdTex").split("White Board/")[-1].split("/")[-1]
        m2 = tex(t, "_Main2ndBlendMask").split("White Board/")[-1].split("/")[-1]
        m3 = tex(t, "_Main3rdBlendMask").split("White Board/")[-1].split("/")[-1]
        print(f"  UV{n}: base={base:30s} C={c} C2={c2} C3={c3}")
        print(f"        use2={u2} bm2={bm2} t2={t2} m2={m2} | use3={u3} bm3={bm3} t3={t3} m3={m3}")

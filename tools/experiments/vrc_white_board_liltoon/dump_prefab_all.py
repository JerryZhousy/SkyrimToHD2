import re, json, sys
from pathlib import Path
base_dir = Path(sys.argv[1])
d = json.loads((base_dir / "_resolved.json").read_text(encoding="utf-8"))
ga = d["guid_abs"]
pref = Path(d["unpacked_dir"]) / "00_White_Board_Airi_v1.0/Assets/Ene Collection/White Board/Airi"
for p in sorted(pref.glob("*.prefab")):
    t = p.read_text(encoding="utf-8", errors="replace")
    groups = {}
    for m in re.finditer(r"- target: \{fileID: (-?\d+), guid: ([0-9a-f]{32}), type: 3\}\n\s+propertyPath: m_Materials\.Array\.(data\[(\d+)\]|size)\n\s+value: \n\s+objectReference: \{fileID: (\d+)(?:, guid: ([0-9a-f]{32}))?", t):
        tf, tg, prop, idx, ofid, og = m.groups()
        if og:
            groups.setdefault(tf, []).append((int(idx), Path(ga.get(og, "?")).stem))
    # summarize only non-default (material stem != UVn_<prefab>)
    odd = []
    for tf, items in groups.items():
        items.sort()
        names = [n for _, n in items]
        for i, n in enumerate(names):
            if not n.endswith("_" + p.stem) and n not in ("UV5_Base", "Normal", "sunglasses", "Blue", "Lens"):
                odd.append((tf, i, n))
    if odd:
        print(p.stem, odd)

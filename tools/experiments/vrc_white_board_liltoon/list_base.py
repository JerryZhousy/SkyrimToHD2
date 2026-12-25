import re, json, sys
from pathlib import Path
base_dir = Path(sys.argv[1])
ga = json.loads((base_dir / "_resolved.json").read_text(encoding="utf-8"))["guid_abs"]
matdir = Path(base_dir) / "unpacked/01_White_Board_Material_v1.0/Assets/Ene Collection/White Board/Material"
pat = re.compile(r"- _BaseMap:\s*\n\s+m_Texture: \{fileID: (\d+)(?:, guid: ([0-9a-f]{32}))?")
for f in sorted(matdir.glob("UV*/*.mat")):
    t = f.read_text(encoding="utf-8", errors="replace")
    m = pat.search(t)
    if not m or m.group(1) == "0" or not m.group(2):
        continue
    name = Path(ga.get(m.group(2), "?")).name
    if any(k in name for k in ("White1", "White2", "White3", "Black", "Gray", "Sax")):
        print(f"{f.stem:30s} -> {name}")

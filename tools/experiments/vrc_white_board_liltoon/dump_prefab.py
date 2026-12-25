import re, json, sys
from pathlib import Path
base_dir = Path(sys.argv[1])
d = json.loads((base_dir / "_resolved.json").read_text(encoding="utf-8"))
ga = d["guid_abs"]
pref = Path(d["unpacked_dir"]) / "00_White_Board_Airi_v1.0/Assets/Ene Collection/White Board/Airi"
for name in sys.argv[2:]:
    p = pref / f"{name}.prefab"
    t = p.read_text(encoding="utf-8", errors="replace")
    print("#####", name)
    # split by "--- !u!137" renderers or "SkinnedMeshRenderer"
    docs = re.split(r"^--- !u!", t, flags=re.M)
    for doc in docs:
        if "SkinnedMeshRenderer" not in doc and "MeshRenderer" not in doc:
            continue
        gom = re.search(r"m_GameObject: \{fileID: (\d+)\}", doc)
        mats = re.findall(r"- \{fileID: 2100000, guid: ([0-9a-f]{32}), type: 2\}", doc)
        matnames = [Path(ga[g]).stem if g in ga else g for g in mats]
        meshm = re.search(r"m_Mesh: \{fileID: (\d+), guid: ([0-9a-f]{32})", doc)
        meshname = Path(ga.get(meshm.group(2), "?")).name if meshm else "?"
        print(f"  renderer go={gom.group(1) if gom else '?'} mesh={meshname} mats={matnames}")

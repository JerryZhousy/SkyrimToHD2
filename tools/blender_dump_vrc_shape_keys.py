"""Blender GUI helper: dump non-zero VRC shape key values as a `body.vrc_shape_keys` JSON dict.

Usage (inside Blender 5.3 GUI):
  1. File > Import > FBX and open a VRC body FBX (e.g. the stripped
     ``out/vrc_bases/<name>/_work/vrc_body_fbx/<Name>_body_only.fbx``).
  2. Select the body mesh, Object Data Properties > Shape Keys, drag sliders to taste.
  3. Switch to the Scripting workspace > Open this file > Run Script (or select the
     body mesh and press the Run Script button). Selected meshes are scanned; when
     nothing is selected, every mesh in the scene is scanned.
  4. The JSON dict is copied to the clipboard, printed to the system console, and written
     to ``%TEMP%/vrc_shape_keys.json``. Paste it into the config's ``body.vrc_shape_keys``.
"""

import json
import os
import tempfile

import bpy


def _collect() -> dict:
    objs = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    if not objs:
        objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    out: dict = {}
    for ob in objs:
        me = ob.data
        if me.shape_keys is None:
            continue
        for kb in me.shape_keys.key_blocks[1:]:  # skip Basis
            if abs(kb.value) > 1e-6:
                out[kb.name] = round(float(kb.value), 4)
    return out


data = _collect()
text = json.dumps(data, ensure_ascii=False, indent=2)
path = os.path.join(tempfile.gettempdir(), "vrc_shape_keys.json")
with open(path, "w", encoding="utf-8") as fh:
    fh.write(text)
try:
    bpy.context.window_manager.clipboard = text
except Exception:
    pass
print("VRC shape keys (copied to clipboard):")
print(text)
print("written:", path)

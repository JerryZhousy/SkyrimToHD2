---
name: skyrim-to-hd2-router
description: Convert authorized VRChat avatars/outfits (Route 1) or Skyrim SE outfits onto HD2 character mod bodies (Route 2) into Helldivers 2 packages with visual clipping checks.
---

# SkyrimToHD2 Agent Router

Start with read-only checks before changing configs or running a build:

```powershell
# 1. Check Python, dependencies, .env, and external tool paths
python -m skyrim_to_hd2 doctor --json

# 2. Discover local assets and target armors
python -m skyrim_to_hd2 list-hd2-mods
python -m skyrim_to_hd2 list-outfits
python -m skyrim_to_hd2 list-ias-armors --filter UF-16
python -m skyrim_to_hd2 list-material-presets
python -m skyrim_to_hd2 list-material-profiles
```

## Active Routes

- **Route 1A (`vrc_ias_pack`)**: VRChat FBX avatar packed into reusable HD2 base + Skyrim outfit (`configs/example_vrc_iaspack_outfit.example.json` / `configs/example_vrc_base.example.json`).
- **Route 1B (`vrc_fbx`)**: VRChat FBX standalone export with optional VRC outfit & lilToon shaders (`configs/example_vrc_fbx_outfit.example.json` / `configs/example_vrc_fbx_skyrim_outfit.example.json`).
- **Route 2 (`hd2_mod`, default)**: Existing HD2 character mod base + Skyrim SE outfit (`configs/example_hd2mod.example.json`).

## Standard Conversion Workflow

1. Run `python -m skyrim_to_hd2 inspect -c configs/<name>.json` and confirm outfit parts, colors, conflicts, and original-author permission with the user.
2. Build with diagnostics enabled (on first run, pass `--accept-disclaimer` only after user confirmation; acceptance is saved locally):
   `python -m skyrim_to_hd2 build -c configs/<name>.json --preview-diagnostics fit normals --accept-disclaimer`
3. Visually inspect `*_preview_*.png`, `*_diag_fit.png` (red = clipping), and `*_diag_normals.png` (magenta = inverted normals); tune `clearance_mm`, `surface_fit_strength`, `exclude_nifs`, or `material_presets` and rebuild until clean.
4. Confirm `build_report.json` has no unexpected warnings, strict import checks pass, and deliver final preview images + output ZIP path(s).

## Deeper Docs (Read On Demand)

- Workspace rules & red lines: `AGENTS.md`
- Interactive outfit conversion workflow: `docs/agent/interactive-outfit-workflow.md`
- Current baseline & known limits: `docs/agent/status-and-handover.md`
- Low-level binary/shader/Blender contracts: `docs/agent/constraints-and-protocols.md` (`docs/agent/constraints/*.md`)

Reminder: Never convert or redistribute third-party mods/assets without explicit permission from the original author(s). Published outputs must credit `SkyrimToHD2`.

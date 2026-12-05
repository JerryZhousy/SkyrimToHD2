# Third-Party Notices

This project includes or integrates with the following third-party components:

## 1. Helldivers 2 SDK: Community Edition (`third_party/hd2sdk_ce`)
- **Upstream repository**: https://github.com/Boxofbiscuits97/HD2SDK-CommunityEdition
- **Original work**: https://github.com/kboykboy2/io_scene_helldivers2 (Toasted modding team: ToastedShoes, Kboy, Irastris, and Boxofbiscuits97)
- **Role in this project**: Vendored under `third_party/hd2sdk_ce/` and invoked headlessly by `skyrim_to_hd2/blender_worker.py` to import/export Helldivers 2 Stingray `.unit` / `.material` assets.
- **Local modifications (GPL-3.0 §5(a) notice)**: this vendored copy differs from upstream v3.12.0. Modified files: `third_party/hd2sdk_ce/__init__.py` and `third_party/hd2sdk_ce/stingray/unit.py` (plus the `.ini` defaults). Changes are limited to: raising the hard-coded Blender version cap above 5.2, adding the `HD2SDK_HEADLESS=1` switch that skips the startup online check and the full DSAR scan, and adding the `HD2_FAST_MESH=1` NumPy bulk read/write path (`foreach_get` / `foreach_set`, `copy_loaded=False`). Inside that fast path only, the vertex-colour layer is gathered per loop, `bitangents` is an independent copy of `tangents`, `vertex_to_material_index` is filled in polygon order (last polygon wins, as in the per-polygon loop it replaces), and no packed-buffer cache is kept. The fast-path encoder additionally packs float normals into the 10:10:10:2 layout where upstream's `SerializeUnkNormalComponent` writes `0` for non-integer input. No upstream geometry, hashing or binary-layout logic was altered.
- **Upstream license text is not bundled** in this copy: upstream `HD2SDK-CommunityEdition` does not ship a standalone license file (GitHub's license API returns 404 for the repo as of 2026-12-03), so no license text could be carried over. Refer to the upstream repository and its authors for the authoritative terms; the redistributed `lz4` wheels below do carry their own license files.

## 2. Python `lz4` binaries (`third_party/hd2sdk_ce/utils/lz4_310`, `lz4_311`, `lz4_313`)
- Bundled as part of `HD2SDK-CommunityEdition` to cover multiple CPython ABIs. See `third_party/hd2sdk_ce/utils/lz4_310/LICENSE.txt` and `third_party/hd2sdk_ce/utils/lz4_311/LICENSE.txt` for their license terms.
- `lz4_313` (CPython 3.13) carries the same upstream `lz4` code but no license file was included by the upstream bundle; its terms are identical to the `lz4_310` / `lz4_311` copies (`LICENSE.txt`).

## 3. External Tools (Not Bundled)
The following tools are invoked externally when configured by the user and are subject to their own respective licenses:
- **HD2ModManager (`hd2mod.exe`)**
- **HD2 Integrated Armor System (IAS)**
- **DirectXTex `texconv.exe`**
- **Blender**
- **Mod Organizer 2 (MO2) & BSA Extractor**

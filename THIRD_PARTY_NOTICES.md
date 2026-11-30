# Third-Party Notices

This project includes or integrates with the following third-party components:

## 1. Helldivers 2 SDK: Community Edition (`third_party/hd2sdk_ce`)
- **Upstream repository**: https://github.com/Boxofbiscuits97/HD2SDK-CommunityEdition
- **Original work**: https://github.com/kboykboy2/io_scene_helldivers2 (Toasted modding team: ToastedShoes, Kboy, Irastris, and Boxofbiscuits97)
- **Role in this project**: Vendored under `third_party/hd2sdk_ce/` and invoked headlessly by `skyrim_to_hd2/blender_worker.py` to import/export Helldivers 2 Stingray `.unit` / `.material` assets.

## 2. Python `lz4` binaries (`third_party/hd2sdk_ce/utils/lz4_310`, `lz4_311`)
- Bundled as part of `HD2SDK-CommunityEdition`. See `third_party/hd2sdk_ce/utils/lz4_310/LICENSE.txt` and `third_party/hd2sdk_ce/utils/lz4_311/LICENSE.txt` for their license terms.

## 3. External Tools (Not Bundled)
The following tools are invoked externally when configured by the user and are subject to their own respective licenses:
- **HD2ModManager (`hd2mod.exe`)**
- **HD2 Integrated Armor System (IAS)**
- **DirectXTex `texconv.exe`**
- **Blender**
- **Mod Organizer 2 (MO2) & BSA Extractor**

# SkyrimToHD2 工作区约定（Agent 入口）

本文件只保留仓库级核心规则与按需文档路由；高频状态、底层字节契约与专项流程全部下沉到 `docs/agent/`，避免单次会话塞入无关细节。

## 1. 项目定位与两条路线

将 VRChat FBX 角色/服装或天际 SE（MO2）服装 Mod 转换为 Helldivers 2 可直接导入的成品 ZIP 包，默认 `--mode both` 同时输出 IAS 2.0 单包（`*_ias2.zip`）与原生骨架替换包（`*_native.zip`）。

| 路线 | `body.preset` 特征 | 核心链路 | 状态 |
| --- | --- | --- | --- |
| 路线 1 | `"vrc_ias_pack"` / `"vrc_fbx"` | VRC FBX 经 `hd2mod ias pack source` 成体接路线 2 后端套天际服装（`vrc_ias_pack`），或 VRC FBX 直出支持 lilToon（`vrc_fbx`） | 路线 1A 正式化（含 `source/vrc_bases/`）；1B 实验轨（M0–M2 已跑通） |
| 路线 2 | `"hd2_mod"`（默认） | 无头 Blender 5.3 + `third_party\hd2sdk_ce` 提取 HD2 角色身体拟合天际服装 | **主力回归基线** |

（原纯 Python 天际自建素体/捏脸路线 `erin` / `3ba` 已于 2026-12-25 移除；`jslot_head.py` 与 `example_erin.example.json` 已移入 `D:\待删除\`。）

常用命令（仓库根目录）：

```powershell
python -m skyrim_to_hd2 list-presets --filter milltina
python -m skyrim_to_hd2 list-ias-armors --filter UF-16
python -m skyrim_to_hd2 list-hd2-mods --filter milltina
python -m skyrim_to_hd2 list-outfits --filter cat
python -m skyrim_to_hd2 select --outfit-mod "<PATH_TO_MO2>\mods\MyOutfitMod" --list-only
python -m skyrim_to_hd2 build -c configs\my_outfit.json
```

## 2. 按任务必读文档路由

| 当前任务 | 先读文档 |
| --- | --- |
| 查看当前有效基线、`out/` 目录、待办与已结案项 | [docs/agent/status-and-handover.md](docs/agent/status-and-handover.md) |
| 修改底层代码（NIF、材质、DXBC、Blender、VRC、IAS、压缩） | [docs/agent/constraints-and-protocols.md](docs/agent/constraints-and-protocols.md)（总索引 → 领域专文） |
| 用户发来新天际服装 Mod，要求问答确认并转制 | [docs/agent/interactive-outfit-workflow.md](docs/agent/interactive-outfit-workflow.md) |
| 查阅 `docs/agent/` 全部文档清单与归档纪律 | [docs/agent/README.md](docs/agent/README.md) |

## 3. 外部依赖（只读，勿改）

本机路径通过 `.env`（模板 `.env.example`）、环境变量或配置 `paths` 指定：

| 依赖 | 环境变量 |
| --- | --- |
| MO2 根目录 | `SKYRIM_TO_HD2_MO2_ROOT` |
| HD2ModManager | `SKYRIM_TO_HD2_HD2_MANAGER_ROOT` |
| HD2 角色模组库 | `SKYRIM_TO_HD2_HD2_MODS_LIBRARY` |
| Blender 5.3 | `SKYRIM_TO_HD2_BLENDER_EXE` |
| 游戏数据目录 | `SKYRIM_TO_HD2_HD2_GAME_DATA` |
| IAS 安装目录 | `SKYRIM_TO_HD2_IAS_ROOT` |

## 4. 核心红线速查（改底层前仍须读对应专文）

- **天际 NIF / 头模**：SSE (`stream==100`) 顶点恒 16 B；LE (`stream==83`) 无 `num_properties`；`align_shape_to_skeleton` 保留 `>= 40.0` 高度差阈值；`.jslot` 的 `presets` 必须 +1、剔除 `Male/Beards`；`tintInfo` 按 `(a_ch < 128).mean() > 0.50` 分流（禁用 `min() < 245`）。
- **几何 / 材质**：`.dx90.vtx` 写 CW `(0, 2, 1)`；`vpk2patch` 必传 `--head-scale 1.0` 和 `--manager-root`；`body.cull_hidden_triangles` 默认 `False`；禁原始 `_msn.dds` 直写 `$bumpmap`；路线 B UV 翻转 `(u, 1 - v_nif)`；露趾/绑带高跟靴禁裁裸脚，实心皮面内侧收拢 `1.6 mm`；路线 B IAS 全部视觉 Unit 共用同一 $C^\infty$ 微分同胚场。
- **Unit / 原生包**：`MeshInfo.CullingBounds` 只读写 `m_at + 8` 的 `<7f`，禁碰 `m_at + 0x24` 的 `Flags (0x109)`；`*_native.zip` 合入目标护甲全部原版 Unit（替换 + `hide-unit`）进单组 `9ba626afa44a3aa3.patch_0`。
- **IAS 协议**：`isolation_id` = `owned_` + `blake2s(project_id + "\0" + archive_hex, digest_size=12)`（禁 `sha256`）；`sdk_point` ID = 小端 `blake2b("HD2ArmorPoint1\0...", digest_size=8, person=b"HD2Point")` 并归零为 `validated_point`；`.rigbin` 锁定 `boss` 于 `source_block_63['boss']`；`.hd2phys` 头部 capabilities 必须是 `0x081` 且每条链 `+112` 子步数必须是 `8`（否则求解器近乎冻结），根部挂 `+Y` 指向首节模拟骨的 `*_rt` 锚点骨（单节链补 `*_tp`）。

## 5. 改动后的交付门

改动几何、骨架、材质、Blender 拟合或导出协议后，交付前完成五项：

1. **跑通路线 2（`hd2_mod`）构建**（日常回归只跑路线 2）：
   - `Cat Walker` 默认跑 `O-3 → UF-16`：`configs\cat_walker_milltina_o3_uf16.json`（不跑已退役 `DP-8` 变体）；
   - **严禁**再以 `Dark Rebel` 作为验收、冒烟或批量回归目标；
   - 多套回归只跑 `Cat Walker`、`NightveilTrancer`、`EvilFall Re` 对应路线 B 配置，确认 `build_report.json` 的 `warnings` 为空。
2. **确认校验指标**：`IAS DLL validated=True`、`live_frame_ok=True`（或 IAS 2.0 `inspect2=ready`）、`profiles > 0`、`assemblies == 2`、`checked_units > 0`、开启物理时 `physics > 0`。
3. **严格模式导入检查**：`hd2mod.exe import inspect <zip> --manager-root <HD2_MANAGER_ROOT> --json` 确认 `*_native.zip` / `*_patch.zip` / `*_ias2.zip` 为 `mode: manifeststrict` 且无 `isBlocking: true`。
4. **视觉核验**：涉及外观、脸型、高跟、肩臂或贴图时，检查 `*_preview_source.png`、`*_preview_hd2.png`、`*_preview_ias.png`（路线 A 含 `_work\_jslot_baked_face_512.png`）。
5. **同步活文档**：更新 [status-and-handover.md](docs/agent/status-and-handover.md)；涉及底层协议变更时同步更新 `docs/agent/constraints/` 对应专文；改动 CLI/配置字段时更新 `README.md`。

## 6. 文档同步与提交纪律

- **根目录**只留 `AGENTS.md` 和 `README.md`；Agent 技术文档一律放 `docs/agent/`。
- **活文档**：`status-and-handover.md` 与 `docs/agent/constraints/*.md`（总索引 `constraints-and-protocols.md`）。变更历史以 `git log` 为准。
- **历史快照**：大型重构/排障另建 `docs/agent/archive/<主题>-<YYYYMMDD>.md` 并登记进 `docs/agent/archive/README.md`（与活跃文档隔离），归档不删改原文。
- **中转目录**：`_work/` 只留跨构建复用缓存，一次性中间产物用完即清；长期源材料放 `source/`。
- **功能完整完成即 `git commit`**：只暂存本轮相关文件（不含 `out\`、`_work\`、`*.zip`、预览图、`.env`），一个功能一个 commit，标题用 `type(scope): 一句话摘要`，根因与字节偏移放正文。

## 7. 禁止触碰边界

- 禁改 `MO2` 下任何游戏 Mod、`overwrite`、`modlist.txt`。
- 禁改 `HD2ModManager`、`HD2 角色模组库`、`IAS 安装目录` 现有文件（除非用户明确指示写库导入）。
- 禁移/清 `docs/` 下用户放置的未登记文件；清 `out\` 前先确认无对应有效基线。
- 禁擅自执行 `git push`、`git reset --hard`、`git checkout --`、`git clean`、`git commit --amend`、`--force`（除非用户明确指示）。

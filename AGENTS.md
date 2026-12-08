# SkyrimToHD2 工作区约定（给 Agent 看）

本文件只放仓库级稳定规则；高频变动的模块清单、基线状态、底层字节偏移与排障历史均收在 `docs/agent/`。

## 项目定位与入口

本项目将天际 SE（MO2）服装 Mod 转为 Helldivers 2 可直接导入的成品 ZIP 包，默认 `--mode both` 同时输出 IAS 自定义女性骨骼双包（`*_patch.zip` + `*.hd2irpack.zip`）与原生骨架替换包（`*_native.zip`）。代码包含两条素体路线：路线 A（`body.preset` 为 `"erin"` 或 `"3ba"`，纯 Python 零 Blender / 零 `studiomdl.exe`）读取天际素体、BodySlide 预设（示例配置用 `Vanta Luxe`）与 RaceMenu `.jslot` / CharGen `.nif` 头模；路线 B（默认 `body.preset = "hd2_mod"` 且 `body.base_hd2_mod = "milltina lune eclipse 替换dp-8 换弹中_AR693388"`，默认 BodySlide 预设 `Milltina Lune Eclipse`）调用无头 Blender 5.3 与仓库内置 `third_party\hd2sdk_ce` 提取 `HD2ModManager\mods` 现成角色身体并拟合天际服装。

常用入口（在仓库根目录执行）：

```powershell
python -m skyrim_to_hd2 list-presets --filter milltina
python -m skyrim_to_hd2 list-ias-armors --filter DP-8
python -m skyrim_to_hd2 list-hd2-mods --filter milltina
python -m skyrim_to_hd2 list-outfits --filter cat
python -m skyrim_to_hd2 list-jslots --filter erin
python -m skyrim_to_hd2 wizard -o configs\my_outfit.json
python -m skyrim_to_hd2 select --outfit-mod "<PATH_TO_MO2>\mods\MyOutfitMod" --list-only
python -m skyrim_to_hd2 build -c configs\my_outfit.json
```

## 外部依赖与环境变量（只读，勿改）

本机路径统一通过 `.env`（模板见 `.env.example`）、`SKYRIM_TO_HD2_*` 环境变量或配置文件的 `paths` 字段指定：

| 依赖 | 环境变量 / 配置键 | 用途 |
| --- | --- | --- |
| MO2 根目录 | `SKYRIM_TO_HD2_MO2_ROOT` | 读 `ModOrganizer.ini` 选中 profile 的 `modlist.txt` 与 `overwrite` |
| HD2ModManager | `SKYRIM_TO_HD2_HD2_MANAGER_ROOT` | 调 `bin\hd2mod.exe`、`texconv.exe` |
| HD2 角色模组库 | `SKYRIM_TO_HD2_HD2_MODS_LIBRARY` | `hd2_mod` 路线只读提取角色 `-本体` 与 `-材质包` / `-material` |
| Blender 5.3 | `SKYRIM_TO_HD2_BLENDER_EXE` | `hd2_mod` 路线无头执行 `skyrim_to_hd2/blender_worker.py` |
| 游戏数据目录 | `SKYRIM_TO_HD2_HD2_GAME_DATA` | 查询目标原版护甲归档内的全部 Unit ID 与资产闭包 |
| IAS 安装目录 | `SKYRIM_TO_HD2_IAS_ROOT` | 读 `ArmorAssets.zip`、`Generator.zip` 与校验 DLL `hd2ias_native_bridge_pluginw64_release.dll` |

## 核心红线摘要（改底层代码前先读 `docs/agent/constraints-and-protocols.md`）

完整字节偏移、哈希种子与已淘汰反例全部收在 `docs/agent/constraints-and-protocols.md` 与 `docs/agent/pipeline-evolution-20261129.md`。动相关模块前至少确认以下四条底线：

天际 NIF 与头模侧，SSE (`stream==100`) 顶点恒占 16 字节，LE (`stream==83`) 无 `num_properties`，`align_shape_to_skeleton` 必须保留 `>= 40.0` 高度差阈值；`.jslot` 必须先套种族 `.tri`、对 0-based `presets` 加 1、按 `(role, n_verts)` 隔离剔除 `Male/Beards` 胡须库，且 `tintInfo` 按透明背景占比 `(a_ch < 128).mean() > 0.50` 分流（禁用 `a_ch.min() < 245`）。

几何、UV 与材质侧，`.dx90.vtx` 索引必须写顺时针 CW `(0, 2, 1)`，`hd2mod.exe vpk2patch` 必须显式传 `--head-scale 1.0` 和 `--manager-root`；`body.cull_hidden_triangles` 默认保持 `False`；原始 `_msn.dds` 禁止直写 `$bumpmap`；路线 B（`blender_worker.py`）写出 UV 必须翻转为 `(u, 1 - v_nif)`，遇到露趾或绑带高跟靴时严禁裁删基底裸脚面片，必须用靴内 `feetShape` 鞋楦做双铰链踮脚重摆与实心皮面内侧 `1.6 mm` 收拢，且路线 B 的 IAS 自定义骨骼（`hd2_base_ias_rig.py`）必须对全部视觉 Unit 共用同一个 $C^\infty$ 空间微分同胚场以维持零接缝误差。

原生替换包与 IAS 协议侧，`*_native.zip` 必须把目标护甲全部原版 Unit（替换可见 + `hide-unit` 隐藏多余层）连同材质合入单组 `9ba626afa44a3aa3.patch_0`。IAS 伴随包的 `isolation_id` 必须用 `owned_` + `blake2s(project_id + "\0" + archive_hex, digest_size=12)`（禁用 `sha256`），隐藏 `sdk_point` 的 `published` ID 必须用小端 64 位 `blake2b("HD2ArmorPoint1\0...", digest_size=8, person=b"HD2Point")` 并归零为 `validated_point`；`.rigbin` 锁定 `boss` 于 `source_block_63['boss']`；`.hd2phys` 头部 capabilities 必须是 `0x081` 且每条链 `+112` 子步数必须是 `8`（写 `0x001`+`0` 能过校验但求解器近乎冻结，实测胸链偏角只有 `1.08°` 而非 `6.89°`），每条物理链根部必须挂 `+Y` 轴指向首节模拟骨的独立 `*_rt` 非模拟锚点骨（单节链补 `*_tp`）。

## 文档放哪与每次同步规则

仓库根目录只保留 `AGENTS.md`（本文件，写稳定工作区约定）和 `README.md`（面向使用者的命令、参数与安装说明，仅在用户侧接口变化时更新），不要在根目录新增交接、计划或复盘文件。

`docs/` 根预留给面向人的独立说明，Agent 维护的技术文档一律放在 `docs/agent/`（索引见 `docs/agent/README.md`）：

每次改动代码模块、默认配置或重新生成有效基线产物后，必须在同一轮同步更新活文档 `docs/agent/status-and-handover.md`（刷新基线指标、模块体积职责表、`out/` 目录台账与待办边界，并在第 5 节变更台账补**一行摘要**——详细根因、字节偏移与实测数字写进 commit message 或 `docs/agent/` 快照，不要把长段落堆回表格，表格超过 8 行时把最旧几行移入 `docs/agent/changelog-archive-20261203.md` 归档）。每次发现新的底层引擎坑或修改二进制布局与校验逻辑后，必须同步更新活文档 `docs/agent/constraints-and-protocols.md`。完成大型重构、专项实验或复杂实机排障时，另建 `docs/agent/<主题>-<YYYYMMDD>.md` 快照归档并登记进 `docs/agent/README.md`；历史快照归档后不删改原文，旧结论失效时按 `docs/agent/README.md` 约定加 `[已过时 YYYY-MM-DD]` 声明壳。

## 交互式转制新服装 Mod 标准流程

当用户指定天际服装 Mod（发截图、Mod 目录或名称）并要求通过问答确认选项来生成成品时，按以下六步推进：

1. **前置扫描与补丁/覆盖核查**：检查 MO2 `mods\` 目录（`paths.mo2_root`）下是否存在同名修复或现代补丁目录。若补丁包含更新的 `.esp`、`.osp`、`ShapeData` 或 `Meshes`，将补丁目录设为 `outfit.mod_dir`，利用 `Mo2Vfs` 自动回落到原 Mod 读取贴图与未改动网格。
2. **部件、配色与骨架预检**：运行 `select --outfit-mod "<目录>" --list-only` 与 BodySlide `SliderSets` 扫描，理清全部部件面数、槽位、同网格/同槽位冲突、`Zap` 开关，以及“按后缀拆 NIF 配色”（如 `G`/`B`/`P`/`W`）或“同 NIF 换贴图 / ESP `ARMA`/`TXST` 变种”；若包含面罩、兽耳、尾巴或特殊挂件，预先检查其骨骼父链能否回溯到标准骨架骨，并核对 `hd2_mod` 基底空闲槽位数量。
3. **结构化提问拍板**：通过单轮交互提问向用户确认四个核心决策（推荐项置顶）：素体路线与基底（默认 `hd2_mod` + `milltina lune eclipse 替换dp-8 换弹中_AR693388` + `Milltina Lune Eclipse` 预设 + 体重 `100`）、配色版本、要穿戴的部件分组（提示头饰/面罩与 `hd2_mod` 自带头发的重叠风险，以及重复变体/配件开关）、导出模式（`both`/`ias`/`native`）与目标护甲（默认 `DP-8`）。
4. **精准生成配置防误配**：将选择保存为 `configs\<name>.json`。若服装包存在易产生子串碰撞的相似部件名（如 `Ear B` 与 `Ear BH`），`outfit.include_nifs` 必须写入经 `Mo2Vfs` 解析后的精确路径列表（而非裸子串），配合 `exclude_shapes` 过滤未选子网格。
5. **构建与交付门验收**：执行 `python -m skyrim_to_hd2 build -c configs\<name>.json`，随后按下方交付门检查 `build_report.json`、IAS 校验、`hd2mod.exe import inspect` 严格模式及多视角预览图，再交付完整产物路径。
6. **入库与同名更新**：交付门通过后把产物放进两个库，默认按「已存在同 Mod 则覆盖升级」处理，不要求用户先删旧版——`*_patch.zip` / `*_native.zip` / `*_prereq_*.zip` 走 HD2ModManager（路线 A 可用 `--import-apply --add-to-profile active`，路线 B 同样支持 `--import-apply`，由 `hd2.import_target`（`auto`/`ias_patch`/`native`/`all`/`none`，默认 `auto` 取 IAS 补丁包）决定入库哪一份，`*_prereq_*.zip` 自动追加；管理器在跑时工具会自动「关掉 → 导入 → 再打开」（`hd2.import_restart_manager`，默认 `true`，游戏 `helldivers2.exe` 永不结束、在跑就跳过），`*.hd2irpack.zip` 拖进「HD2综合护甲系统」的 Mod 库（无命令行入口）。注意 `hd2mod import apply` 只新增库节点（节点 id 每次随机，同名目录会加 `_2`），所以「更新」由 `hd2.import_replace`（默认 `true`）实现：导入前按包内 `manifest.json` 的 `Name` 找到同名旧节点，走 `mod delete plan/validate/apply` 删除后再导入，库里始终只留一份；改名、换护甲、改 `output_dir` 会让 `Name`/路径对不上，需手动处理旧版。

## 改动后的交付门

改动几何、骨架、材质、`.jslot`、Blender 拟合或导出协议后，完成以下五项再交付：

1. 跑通受影响路线的完整构建（默认以 `Cat Walker` 作为功能完成后的基线测试服装：路线 A 用 `configs\example_cat_walker_erin.json`、路线 B 用 `configs\example_cat_walker_milltina_hd2mod.json`，跨护甲专项可补测 `configs\cat_walker_milltina_o3_uf16.json`；脱敏模板见 `configs\example_erin.example.json` 与 `configs\example_hd2mod.example.json`），确认 `build_report.json` 的 `warnings` 为空。
2. 确认控制台与 `build_report.json` 中 `IAS DLL validated=True`、`live_frame_ok=True`（`live_frame_retarget_ok: true`），且 `profiles > 0`、`assemblies == 2`、`checked_units > 0`、开启物理时 `physics > 0`。
3. 用 `hd2mod.exe import inspect <zip> --manager-root <HD2_MANAGER_ROOT> --json` 验证产出的 `*_native.zip` 与 `*_patch.zip` 均为 `mode: manifeststrict` 且无 `isBlocking: true`。
4. 涉及外观、脸型、高跟裸脚、肩臂体态或贴图改动时，检查 `_work\_jslot_baked_face_512.png`（路线 A）、`*_preview_source.png`、`*_preview_hd2.png` 与 `*_preview_ias.png`，不凭日志盲判视觉效果。
5. 按上方同步规则更新 `docs/agent/status-and-handover.md`（及涉及协议变更时的 `docs/agent/constraints-and-protocols.md`），若改动了 CLI 子命令或配置字段同步更新 `README.md`。

## 提交纪律（功能做完即提交）

一个功能**完整完成**后必须当场执行 `git commit`，不要等用户提醒。判定「完整完成」= 代码改动已落地 + 上文「改动后的交付门」五项全部通过 + 活文档（`docs/agent/status-and-handover.md`，涉及协议变更时含 `docs/agent/constraints-and-protocols.md`）已在同一轮同步。提交时遵守：

- 提交前用 `git status` / `git diff` 复核，只暂存本轮相关文件；`out\` 产物、`_work\` 临时文件、生成的 `*.zip`、预览图与本地环境文件（`.env`）不要进提交。
- 一个功能一个 commit，不要把多个不相关功能混进同一次提交；工作区里遗留的他人/上一轮 WIP 改动（例如备份到 `refs/backups/*` 的那类）不要顺手带上，确认归属不明时先问用户。
- 提交信息用「`type(scope): 一句话摘要`」+ 正文写根因、改动范围与实测结果；字节偏移、哈希种子、实测数字放正文，不要堆进标题。
- 仍然禁止 `git push`，以及 `git reset --hard`、`git checkout --`、`git clean`、`git commit --amend`、`--force` 等会丢弃工作区改动或改写历史的操作，除非用户明确指示。

## 禁止触碰边界

不要修改 `MO2` 目录下的任何游戏 Mod、`overwrite` 或 `modlist.txt`。不要修改 `HD2ModManager`、`HD2 角色模组库` 或 `IAS 安装目录` 内的现有文件（除非用户明确指示执行写库导入）。不要移动或清理 `docs/` 下用户放置的未登记文件。`out\` 下的旧目录与临时文件在清理前先确认没有对应的有效基线。Git 操作边界见上方「提交纪律」：功能完整完成后允许并应当直接 `git commit`；`git push` 与任何会丢弃工作区改动/改写提交历史的操作仍需用户明确指令。

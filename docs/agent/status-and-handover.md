# 现行状态与交接概览

最后更新：2026-12-25。本文件属于活文档，每次改动 `skyrim_to_hd2/` 模块、默认配置或重跑基线产物后必须同步更新。

变更历史统一以 `git log` 为准（2026-12-03 之前的长记录见 [changelog-archive-20261203.md](archive/changelog-archive-20261203.md)）。

## 1. 当前成品基线

路线 1（VRChat：`vrc_ias_pack` / `vrc_fbx`）与路线 2（HD2 Mod 素体：`hd2_mod`）均已完成端到端构建。原纯 Python 天际自建素体/捏脸路线（`erin` / `3ba`）已于 2026-12-25 移除，`jslot_head.py` 与 `example_erin.example.json` 移至 `D:\待删除\`；`body.base_hd2_mod` 与公开示例配置已脱敏。现行产物统一通过 IAS 2.0 单包编译链（`hd2mod ias convert2` + `inspect2 kind=ready`）与 `hd2mod.exe import inspect`（`mode=manifeststrict`、`isBlocking=false`）；若本机保留 IAS 1.x DLL 与 `Generator.zip` 亦同步验证兼容。

> **IAS 2.0 单包状态（2026-12-14）**：`hd2mod.exe` 为 `1.0.0+712f7658`（协议 1.28）并内置 `HD2ModManager\ias\worker`。当外部 `--client` 触发 `PrepareStock` 版本不匹配时，`ias_exporter.convert_to_ias2_package` 自动回退省略 `--client` 走管理器内置 IAS。`v2` 模式下 1.x 中间包落在 `out\<name>\_work\`。

### 1.1 两条现行路线基线汇总

| 路线 | 代表配置 / 目标护甲 | 规模指标 | 主要产物 | 状态与备注 |
| --- | --- | --- | --- | --- |
| **路线 2（主力 `hd2_mod`）** | `configs\cat_walker_milltina_o3_uf16.json`（`O-3 → UF-16`） | `161,017v / 237,099t`，`200` 骨（`62` 物理），`23` 部件 | `cat_walker_milltina_o3_UF-16_ias2.zip`（`199.2 MB`） | `inspect2=ready`、`manifeststrict`、`warnings=[]`、零前置；`DP-8` 变体已退役 |
| **路线 2（跨护甲）** | `configs\nightveil_trancer_milltina.json`（`CPG-48 → DS-191`） | `170,190v / 214,819t`，`193` 骨（`62` 物理），`25` 部件 | `nightveil_trancer_milltina_DS-191_ias2.zip`（`97.4 MB`） | 仅 IAS 单包，无前置包，8 个发光层合并；`source\mods\NightveilTrancer` |
| **路线 2（半透乳胶）** | `configs\evilfall_re_b_milltina*.json`（`DP-8`） | `254,493v / 333,505t`，`18` / `20` 材质 | 含 `*_prereq_ee6b1ba7e22d71ed.zip` | B 版 + cyber 对比版，已关闭乳摇（`ias_breast_physics=False`） |
| **路线 1A（`vrc_ias_pack`）** | `configs\vrc_iaspack_milltina_cat_walker_uf16.json`（`UF-16`） | `77,233v / 122,741t`，`216` 骨（`62` jiggle），`16` 部件 | `*_ias2.zip`（`51.1 MB`）+ `*_native.zip`（`36.2 MB`） | `warnings` 仅剩 `ias pack` 无物理链提示；全流程 `166.6 s` |
| **路线 1A（备用素体）** | `body.vrc_base_only=true` → `source\vrc_bases\` | 各 `19` Unit（`10` 视觉身体 + `8` 备用 + `1` 头盔） | `milltina`、`cian`、`airi` 三基座 | 支持 `vrc_shape_keys` 静态烘焙与 7zAES 密码解包（`33–51 s`） |

### 1.2 自动化测试与材质方案覆盖

- **单测**：`tests\` 含 200+ 项 `unittest` 回归（`python -m pytest tests -q`），覆盖 `test_liltoon_mat.py`（8 项）、`test_vrc_route.py`（41 项）、`test_pack_compression.py`、`test_ias2_packaging.py`、`render_config` 版本绑定、`hd2_anim` 与 SM5 立即数编码等。
- **材质方案（2026-12-13）**：主力回归服装已写入 `materials.material_profile` 并开启 `auto_material_presets`：
  - `Cat Walker`（`cat_walker`）：`14/19`，零前置（`translucent_prereq_zip_path = null`）。
  - `NightveilTrancer`（`nightveil_trancer`）：`8/22`，`.mg/.meg` 保留 `alphaclip`，无前置包。
  - `EvilFall Re`（`evilfall_re` / `evilfall_re_cyber`）：`51/110`，两版均产出 `*_prereq_ee6b1ba7e22d71ed.zip`。
  - `Dark Rebel` 仅保留代码内建预设与单测，已退出日常回归。
- **多护甲单 patch native 包（2026-12-21）**：`hd2.extra_native_armors`（CLI `--extra-native-armors`）把额外护甲的替换 Unit 与隐藏层并入同一个 `*_native.zip` 的单组 `9ba626afa44a3aa3.patch_0`，共用一份材质/贴图；IAS 轨、预览与命名仍跟随 `hd2.ias_armor`（多护甲时产物名 `<name>_<主护甲>_<额外护甲>_native.zip`）。`tests/test_multi_armor_native.py` 覆盖配置归一化、额外护甲计划裁剪、合并冲突与命名；真实 IAS 目录下 `UF-16` + `O-3`/`DS-191`/`CPG-48` 均 17/17 源 Unit 映射、0 目标重叠。2026-12-21 已跑通 `UF-16` + `O-3` 路线 B 全链路构建（`warnings=[]`、`native_armors=['UF-16','O-3']`，单包 `*_UF-16_O-3_native.zip` 189.0 MB，`patch_0` 体积约单护甲 1.9 倍、共用一份 `gpu_resources`），`hd2mod import inspect` 为 `manifeststrict` 且无 `isBlocking` 项。

## 2. 管线分流与模块分组

顶层入口为 `skyrim_to_hd2/pipeline.py` 的 `run_pipeline(cfg)`：

1. `body.preset == "vrc_ias_pack"` → `vrc_ias_pack.py`（路线 1A，内部走路线 2 后端）。
2. `body.preset == "vrc_fbx"` → `vrc_pipeline.py`（路线 1B）。
3. `body.preset == "hd2_mod"` → `hd2_base_mod.run_hd2_base_mod_pipeline(cfg)`（路线 2，默认）。
4. 其他预设（含已移除的 `erin` / `3ba` 独立天际素体路线）直接抛出 `ValueError`。

模块分组（具体签名与细节以源码 docstring 与 `git log` 为准）：

- **入口与配置**：`pipeline.py`、`cli.py`、`gui.py`、`wizard.py`、`selector.py`、`config.py`、`disclaimer.py`。
- **共用基础模块**：`nif_reader.py`、`mo2.py`、`bsa_extractor.py`、`bodyslide.py`、`selector.py`、`body_cull.py`、`skeleton.py`、`ias_rig.py`、`ias_exporter.py`、`ias_difference.py`、`materials.py`、`material_presets.py`、`material_advisor.py`、`native_shader_mat.py`、`liltoon_mat.py`、`source_writer.py`、`hd2_bridge.py`、`hd2unit.py`、`preview.py`、`pack.py`。
- **路线 1（VRChat）**：`vrc_skeleton.py`、`vrc_worker.py`、`vrc_pipeline.py`、`vrc_ias_rig.py`、`vrc_ias_pack.py`。
- **路线 2（HD2 Mod 素体）**：`hd2_base_mod.py`、`blender_worker.py`、`hd2_base_ias_rig.py`、`joint_reweight.py`。
- **动作 Mod 修复**：`hd2_anim.py`。

内置外部依赖：`third_party\hd2sdk_ce\`（裁剪自 `HD2SDK-CommunityEdition` v3.12.0，放宽 Blender `5.2` 上限，新增 `HD2SDK_HEADLESS=1`）。

## 3. `out/` 目录与入库台账（2026-12-18 整理后）

`out\<name>\`（`.gitignore` 排除）仅留成品 ZIP、多视角预览图与 `build_report.json`；各目录的 `_work\` 已于 2026-12-18 清理。

- `cat_walker_milltina_o3`：路线 B 基线（`O-3 → UF-16`，零前置、`10` 材质）。
- `nightveil_trancer_milltina`：路线 B（`CPG-48 → DS-191`，无前置、`6` 材质）。
- `evilfall_re_b_milltina` / `evilfall_re_b_milltina_cyber`：路线 B（`DP-8`，含 `prereq`，`18` / `20` 材质）。
- `vrc_iaspack_milltina_cat_walker`：路线 D（`UF-16`、`both`，`10` 服装材质 + `3` VRC 材质）。
- `vrc_airi_white_board`：路线 C VRC 服装（Airi + `White_Board.rar` `Sax_and_Black`，`UF-16`、仅 IAS 轨，`174,236v / 268,855t / 53` 骨）。
- `vrc_milltina_cat_walker` / `vrc_milltina_cat_walker_uf16`：路线 C native 产物（`87,572v / 139,738t`，穿模 0.9%）。
- `anim_repair`：动画修复交付与 `_original` 备份（历史归档）。
- `_vrc_milltina_feasibility.png`：路线 C 可行性汇总图（文档引用）。
- 备用素体基座库：`source/vrc_bases/`（`index.json` + `milltina/`、`cian/`、`airi/`）。
- 本地天际依赖源（`source/mods/`，均为 FOMOD 选定选项合并到根目录的安装态布局）：`XP32 Maximum Skeleton Special Extended`（`Skeleton Meshes` + `Skeleton Rig/HDT`）、`CBBE 3BA (3BBB)`（`00 Base`）、`Erin Race (Anime race)`（`00Base` + `05 BodySlide - 3BA`）；`.env` 与 `configs/*.json` 的 `xpmsse_mod` / `body_3ba_mod` / `erin_mod` 及 `SKYRIM_TO_HD2_FALLBACK_EYE_DDS` 已指向这些目录。

> **入库升级提醒**：IAS 2.0 `*_ias2.zip` 内 `manifest.json` 的 `Name` 是 `xxx (护甲) Patch`，与旧 1.x 库节点名 `xxx (IAS 护甲)` 不一致，`hd2.import_replace` 不会自动命中旧节点，首次升级需先按 id 删除旧节点再导入。

## 4. 待实机确认与已知边界（未结案）

- **半透乳胶实机观感**：`evilfall_re_b_milltina` / `evilfall_re_b_milltina_cyber` 的军械库预览崩溃已定位并零阉割修复（`0x26f45179` 变体 `b=1, 3, 9, 14, 19, 24` 原硬编码未声明 `v7`，已改为从克隆 `sample` 动态提取真实 `v5`；`ui b=31..35` 法线读掩码收紧为 `.xyz`，已实机复验进军械库不再崩溃，仅首载 PSO 编译瞬间微卡），局内/舰桥高光与透肤度观感可按需微调。
- **零前提回退评估（TODO）**：`materials.latex_use_prereq_queues = False`（直连原版 `hdr_screen_effects` 免 `render_config` 前提）已预留代码分支，待实机核实效果。
- **差分开关实机复核**：`hd2free_*.difference.ini` 已过 `PanelCatalog.read`（`mode=FREE`），待确认局内脱穿无残留碰撞体；当前同槽位多令牌会合并为单个双态开关，多档位需克隆等价 rig。
- **2026-12-08 大版本外部风险**：
  - `render_config` 前提包必须绑定新 build（`evilfall_re_b_milltina` 已重建），旧包会抹掉原厂新增 `weather_shelter_volume` / `wind_canopy_mask` 导致 UI 放大 400%；
  - 缩肩 Mod 与动作重排理论上无冲突（本项目不写动画库），但仍需实机确认腰带类新部件是否影响身体/护甲比例。
- **「alpha 通道无意义但带 alpha 标志」资产边界（2026-12-13）**：`NightveilTrancer` 的 `inner.t/tg`（alpha 整体≈`1`）以及 `Cat Walker` 的 `UV1_Jacket` / `UV3_Stocking` 按现有 `wants_alpha` 判据仍进 `alphaclip`，`stocking` 半透预设无法落到该件（属独立专项，暂未排期）。
- **`.jslot` 局部变形限制**：目前仅支持 `NPC Head [Head]` 缩放，其余身体局部 `transforms` 与 `bodyMorphs` 暂不叠加在 BodySlide 之上。
- **动画修复快照待结案**：见 [animation-remap-mixed-mask-20261212.md](archive/animation-remap-mixed-mask-20261212.md)。

## 5. 已结案专项（归档备查）

- **2026-12-21 多护甲单 patch native 包全链路复核**：`extra_native_armors=["O-3"]` 路线 B 构建通过（`warnings=[]`、`native_armors=['UF-16','O-3']`、`*_native.zip` 189.0 MB、`import inspect` `manifeststrict` 无阻塞），`tests/test_multi_armor_native.py` 8 项通过。
- **2026-12-09 `native_anim_emissive` 整面发白/发青**：已定位并修复 `_find_opaque_emissive_hook_span` 的 `MAD (0x32)` → `MUL (0x38)` 误判与 `_imm_tokens` 单分量编码，已实机复验通过。详见 [material-set-12-08-breakage-20261209.md](archive/material-set-12-08-breakage-20261209.md)。
- **2026-12-13 路线 B 脚部/靴子/翅膀与高筒靴内歪专项（V4.8 `50521d5`）**：`NightveilTrancer`、`Cat Walker`、`Dark Rebel` 全部外观问题通过 3x 放大验图结案。详见 [nightveil-trancer-handover-20261211.md](archive/nightveil-trancer-handover-20261211.md)。

# 现行状态、模块拓扑与交接台账

最后更新：2026-12-08。本文件属于活文档，每次改动 `skyrim_to_hd2/` 模块、配置或重新生成基线产物后必须同步更新。

## 1. 当前成品基线

仓库两条转换路线均已完成端到端构建，并通过 IAS 2.0 单包编译链（`hd2mod ias convert2` + `hd2mod ias inspect2` `kind=ready`）与 `hd2mod.exe import inspect` 严格模式（`mode=manifeststrict`、`isBlocking=false`）校验；若本机同时保留 IAS 1.x 原生 C++ DLL 与 `Generator.zip`，亦同步保留验证兼容。

路线 A 基线（参考 `configs\example_erin.example.json` / `configs\example_cat_walker_erin.json`，目标护甲 `DP-8`）采用纯 Python 天际自建素体管线：`[Erin] CBBE 3BBB Body Amazing` 身体实时套用 `Vanta Luxe` 预设，服装取 `[SSE] Cat Walker - 3BA - SliderSet with strap zap`（启用 `Hide Straps` Zap 剔除多余挂带、搭配 `Tail White` / `HeadPhone Pink` / `Jacket Camo 1` 及 `toggleable_parts=["jacket","belt"]`），经 `smooth_armpit_weight_cliffs` 羽化外套腋下 A-pose 权重断崖，头模使用成年修长比例 RaceMenu `.jslot` 预设搭配银发 `BDOR Myriad`、`Icecream_Eyes\Blue.dds` 3D 蓝瞳与 `head_scale = 1.19` 头身比（总计 `124,718` 顶点 / `207,953` 三角面）。IAS 轨由 `ias_rig.py` 直通真实天际女体骨骼比例，经 `convert2` 产出单包 `cat_walker_self_use_DP-8_ias2.zip`（`23` 部件 / `11` 物理姿态配置 / `11` 原生预览宿主、`inspect2=ready`、`import=manifeststrict`、`warnings=[]`）。

路线 B 基线（参考 `configs\example_hd2mod.example.json` / `configs\example_cat_walker_milltina_hd2mod.json`，目标护甲 `DP-8`）采用现成 HD2 角色 Mod 基底管线：自动解析 `HD2ModManager\mods` 下的 `milltina lune eclipse 替换dp-8 换弹中_AR693388`（关联 `-本体` 与 `-材质包`），经仓库内置专属 BodySlide 预设 `Milltina Lune Eclipse`（`configs\Milltina Lune Eclipse.xml`）与无头 Blender 5.3 + `third_party\hd2sdk_ce` 穿戴拟合 `[SSE] Cat Walker - 3BA - SliderSet with strap zap`（同上 Zap 与配色，总计 `80,223` 顶点 / `127,803` 三角面），对封闭绑带高跟靴内的原生裸脚做贴地与防穿袜重摆且不删减任何脚部面片（`culled_body_triangles = 0`）。IAS 轨由 `hd2_base_ias_rig.py` 施加共享 $C^\infty$ 空间微分同胚自定义女性骨骼（`206` 骨 / `62` 物理节点）与 `hd2free_*.difference.ini`（`jacket+belt` 差分开关与对应无 rig 点位 Unit），经 `convert2` 产出单包 `cat_walker_milltina_DP-8_ias2.zip`（`27` 部件 / `16` 物理姿态配置 / `23` 原生预览宿主、`inspect2=ready`、`import=manifeststrict`、`warnings=[]`）。

仓库 `tests\` 目录提供 91 项纯 `unittest` 自动化回归测试（`python -m unittest discover -s tests -v`，耗时约 `7.6 s`），在原有 85 项基础上新增 `tests\test_ias2_packaging.py` 覆盖 `Hd2Config` (`ias_format`/`author`)、无 `ExternalRuntime`/`Runtime` 时基于 `Worker.zip` (`stock_catalog.json` + `bones.json`) 与内置 `data\ias_source_63.json` 的完整目录/63 骨回退、`append_free_point_units` 差分点位 Unit 补齐、`mod_info.json` + `icon.png` 根目录打包、`convert_to_ias2_package` (`convert2` + `inspect2` 数组 JSON + `import.mode`) 与 `resolve_import_sources` 优先入库 IAS 2.0 单包。

## 2. 双管线数据流与模块职责表

顶层入口为 `skyrim_to_hd2/pipeline.py` 的 `run_pipeline(cfg)`：`cfg.body.base_hd2_mod` 为空时执行路线 A，非空时转入 `hd2_base_mod.py` 的 `run_hd2_base_mod_pipeline(cfg)` 执行路线 B。

```text
[路线 A：纯 Python 天际自建素体管线]
MO2 服装 Mod + 3BA/Erin 素体 + BodySlide .osp/.osd (Vanta Luxe) + RaceMenu .jslot / CharGen .nif
   │
   ▼  nif_reader.py + mo2.py + bodyslide.py + jslot_head.py + selector.py + body_cull.py
天际世界空间网格（内嵌素体去重、37 号靴槽自动藏平脚、按蒙皮权重头骨缩放、360° 斜向颈环焊接与法线平均）
   │
   ▼  materials.py -> skeleton.py -> source_writer.py
_work/<name>.vpk + <name>_preview_source.png
   │
   ▼  hd2_bridge.py (hd2mod vpk2patch --head-scale 1.0 -> physbone embed-mod -> 高跟贴地抬升)
   ├── native 轨：ias_exporter.export_native_armor_patch -> <name>_<护甲>_native.zip + <name>_preview_hd2.png
   └── IAS 轨：   ias_rig.py + ias_exporter.py -> _work/1.x中间双包 -> hd2mod ias convert2/inspect2
                  -> <name>_<护甲>_ias2.zip (v1/both 可保留 *_patch.zip + *.hd2irpack.zip) + <name>_preview_ias.png

[路线 B：现成 HD2 角色 Mod 基底 + Blender 拟合管线]
HD2ModManager\mods 现成角色 (-本体 + -材质包/-material) + MO2 天际服装 Mod (BodySlide Milltina Lune Eclipse + ESP/贴图配色选择)
   │
   ├─ 天际服装材质经最小 VPK 送入 hd2mod vpk2patch 编译为原生 Stingray Material / Texture 条目
   ├─ hd2_base_mod.py 连通 FK DQS + 高斯 RBF 将 3BA 参考体与天际服装预摆至基底 Mod 骨架静息姿态
   ▼  blender_worker.py (Blender 5.3 --background + third_party/hd2sdk_ce, HD2SDK_HEADLESS=1)
提取基底 LOD0 身体 -> 分区平滑笼式拟合 + BVHTree 防穿模 -> 露趾高跟靴原生裸脚双铰链踮脚重摆
   -> DATA_TRANSFER 4 骨权重传递 -> 写入空闲隐藏 Unit 槽位 (覆盖 Slim/Stocky)
   │
   ├── native 轨：合并基底头模/身体/原 4K-8K 材质与天际服装 Unit -> <name>_<护甲>_native.zip + <name>_preview_hd2.png
   └── IAS 轨：   hd2_base_ias_rig.py + hd2_base_mod._export_ias_for_merged_base_mod -> hd2mod ias convert2/inspect2
                  -> <name>_<护甲>_ias2.zip (v1/both 可保留 *_patch.zip + *.hd2irpack.zip) + <name>_preview_ias.png
```

`skyrim_to_hd2/` 核心模块清单（不含 `__init__.py` 与 `__main__.py`）：

| 模块 | 大小 | 职责 |
| --- | --- | --- |
| `skyrim_to_hd2/cli.py` | ~32 KB | CLI 入口，提供十个子命令与全 7 步参数（含 `--ias-format`、`--author`、`--no-native-latex`/`--latex-*`）并展示 IAS 2.0 单包与校验摘要 |
| `skyrim_to_hd2/wizard.py` | ~22 KB | 全流程 7 步交互式配置向导：素体路线（含 `-材质包`/`-material` 识别）、BodySlide 与默认 `100` 体重、头模/发型/瞳色、MO2 服装与 ESP/同 NIF 多贴图变种、骨架物理与材质、目标护甲与 IAS 2.0 导出设置 |
| `skyrim_to_hd2/config.py` | ~20 KB | `ProjectConfig` 及各子配置 dataclass，JSON/YAML 读写与默认值定义（含 `hd2.ias_format = "auto"`、`hd2.author = "SkyrimToHD2"`、默认 `weight = "100"`、`shoulder_weight_fix = True`、`knee_joint_refit = True`、`native_translucent_latex = True`/`native_animated_emissive = True`） |
| `skyrim_to_hd2/mo2.py` | 34.4 KB | MO2 `modlist.txt` 优先级 VFS、基于 `bethkit`（带内置纯 Python `bsa_extractor.py` 回退）的 `.esp` `ARMA`/`TXST` 同 NIF 多贴图变种解析与 `.bsa` 按需解压（统一供 `jslot_head.py` 复用）、服装 Mod 与 `.jslot` 发现、连续体重 NIF 后缀归一、同名 DDS 跨目录兜底 |
| `skyrim_to_hd2/bsa_extractor.py` | 25.3 KB | 内置纯标准库 BSA（v103/104/105 含 LZ4/zlib）/ BA2 读取器，作为未安装 `bethkit` 时的零依赖 `.bsa` 解包回退 |
| `skyrim_to_hd2/nif_reader.py` | 39.8 KB | 天际 SE (`stream=100`) 与 LE (`stream=83`) NIF 解析，跳过无着色器 HDT 碰撞体，承载共面发光叠层合并元数据 |
| `skyrim_to_hd2/bodyslide.py` | 19.6 KB | 仓库 `configs\*.xml` 与 MO2 `SliderPresets/*.xml` 发现、`.osp` 与 `.osd`/`.bsd` 二进制偏移解码、UV/Zap（含 `preferred_zaps`/`extra_zaps`）/连续体重变形与法线重算 |
| `skyrim_to_hd2/jslot_head.py` | 56.4 KB | `.jslot` `HDPT`/`TXST`/`HNAM` 解析、`MuErinRace` 动态 3D 眼球睫毛重建、隔离式 `.tri` 滑条变形（复用 `mo2.open_bsa_archive` 读取 `.bsa`、缓存 `_tri_slider_cache_v4.pkl`）、`sculpt`、`tintInfo` 妆容与发型移植 |
| `skyrim_to_hd2/selector.py` | 23.6 KB | 服装同网格/同槽位冲突检测、同目录/子目录及 ESP `ARMA`/`TXST` 同 NIF 多贴图变种解析、交互式 `select` 向导、漫反射与配套贴图替换 |
| `skyrim_to_hd2/body_cull.py` | 38.3 KB | 内嵌素体识别、眼球反光壳/Erin 隐藏表情件/重复高光层过滤、UV 匹配校验的共面发光/透明叠层去重合并（在半透 `alpha_blend` 基底上保留锐利 `alpha_test` 文字贴花并按层错开 `+0.8/+1.2 mm` 法线外偏防互闪）与同心玻璃套管过滤、混合图集半透衣均匀薄纱子岛拆离（`split_sheer_uniform_islands`，`libigl` LSCM + `scipy` 回退）、360° 斜向颈环焊接与法线平均、`libigl` 精确三角面表面保守遮挡剔除 |
| `skyrim_to_hd2/skeleton.py` | 57.2 KB | 路线 A 原生轨：天际骨架加载、腋下躯干/手臂权重断崖羽化、DQS A-pose 转 T-pose、`Ramune` 肩臂比例对齐、Twist 折叠、SMP 骨链串联与 ValveBiped 映射 |
| `skyrim_to_hd2/materials.py` | 116.5 KB | `TextureDecoder`（无压缩 DX10 RGBA8 与 `imagecodecs` 内存 BC1–BC7 解码 + `texconv.exe`/`Pillow` 回退 + `ThreadPoolExecutor` 并发解码，保 `_SRGB` 亮度）、材质编译缓存与同名/同参数去重、`SkinTone` 全身曲线对齐、写实头模 `_msn` 逆投射高通切线法线、切线法线校验、UV 采样真镂空判定、自动/显式升级 `native_latex` 原生半透乳胶、`native_cutout_emissive` 发光镂空文字贴花与 `native_anim_emissive` 不透明动画自发光，并保留 `translucent.material` 与 2048px `alphaclip.material` 回退、并发批量合成含 `.gpu_resources` 与 BC7 贴图 |
| `skyrim_to_hd2/native_shader_mat.py` | 92.3 KB | 净室原生 DXBC 着色器与 `render_config` 编译器：通过 `d3dcompiler_47.dll` 编译含 `AlphaFresnel`/未衰减 GGX 清漆/边缘 Sheen、写深度 `cutout` 裁剪与 `cb0[43].w` 呼吸/流水波纹动画（`EmissiveAnimParams`）的 SM5.0 HLSL，分别二进制拼接至 `0x26f45179d9fce2b7`（半透/镂空贴花 `World`/`LOD`/`Thumbnail`/`Armory UI`）与 `0x8798da02f15ceb89`（不透明 PBR+Emissive `gbuffer_emissive`/`ui_3d`/`thumbnail_ui_3d`），重算 DXBC 校验和并经 `d3d11.dll` WARP 实机验证、按 `align4/align8` 重排 GPU 块、按 `usage_hash` 精确写 `toc+184` 贴图槽、单材质 GPU 身份与阶段名隔离及 `0xee6b1ba7e22d71ed` 前提包生成 |
| `skyrim_to_hd2/source_writer.py` | 19.6 KB | 纯 Python `.mdl` (v49) / `.vvd` (v4) / `.dx90.vtx` (v7, CW 绕序) / `.vpk` (v1) 编译器，超 60k 顶点自动分块，并支持 `meshopt` 顶点/三角面缓存重排 |
| `skyrim_to_hd2/hd2_bridge.py` | ~22 KB | 集成 `hd2mod.exe`：`vpk2patch --head-scale 1.0`（支持 `skip_import`、透传 `HD2_SELFILLUM_GAIN=1.0` 与 `--leg-refit`/`--shoulder-fix`/`--knee-blend`/`--shoulder-twist`）、`physbone embed-mod`、统一 `resolve_import_sources` + plan-gated `import`、直读二进制 LOD0 回读与高跟贴地平滑抬升 |
| `skyrim_to_hd2/hd2unit.py` | 8.5 KB | 内置纯标准库 Stingray Unit (`toc.bin` / `gpu_resources.bin`) 顶点流读写与八面体法线编解码器，摆脱对外部 `HD2ModManager\tools\hd2unit.py` 的路径依赖 |
| `skyrim_to_hd2/ias_rig.py` | 70.7 KB | 路线 A IAS 独立骨架轨：天际女体真实比例与体态 DQS 构建、Twist/3BA 胸臀 4 槽 `k/2048` 权重保留、周期 UV 分区消歧与 Unit 原地重写 |
| `skyrim_to_hd2/ias_exporter.py` | ~116 KB | IAS 1.x/2.0 双格式导出与目录层：支持 `ExternalRuntime/ArmorAssets.zip` 与 IAS 2.0 `app/Assets/Patch/Worker.zip`（`stock_catalog.json` + `bones.json`）及内置 `data/ias_source_63.json` 63 骨表无残留回退；HD2 patch TOC 读写、`.package` 构造、原生单组替换打包、Stingray `LODGroup` 修正、`.rigbin`/`.hd2phys`/`blake2s` `.isolation.ini`/`hd2free_*.difference.ini`（自动补齐 `off` 点位 Unit 到补丁与 `PACKAGE`）/根级 `icon.png` + `mod_info.json` 写出、可选 1.x C++ DLL 校验，以及 `convert_to_ias2_package` 调用 `hd2mod ias convert2` + `inspect2` + `import inspect` 输出独立 `*_ias2.zip` |
| `skyrim_to_hd2/ias_difference.py` | 9.3 KB | `hd2free_*.difference.ini` 生成：`plan_free_parts` 按槽位聚合 `outfit.toggleable_parts` 令牌、`build_difference_manifest` 渲染 `free_part`/`free_option`/`free_route`（隐藏态 = 无 rig 的 SDK point 身份）、`free_manifest_id` 稳定命名 |
| `skyrim_to_hd2/joint_reweight.py` | 50.9 KB | 移植自 `HD2ModManager#35` 的纯向量化关节几何与蒙皮权重修正：`align_route_b_units_knee_depth`（中位 X 矢状面膝深度测距、同步 `+Y` 前移并严格按 `MeshInfo+8` `<7f` 扩展包围盒、保护 `+0x24` `MeshInfo.Flags`）、`compute_knee_weight_blend`（对称/非对称膝区过渡带）与 `compute_shoulder_reweight`（向量化重映射与前 4 骨重归一化，支持跳过宽松外套 Unit） |
| `skyrim_to_hd2/hd2_base_mod.py` | ~134 KB | 路线 B 主控：现成 HD2 角色 Mod 发现与解析（支持 `-材质包`/`-material`）、复用 `ias_exporter` 目录的护甲识别与跨护甲重映射、智能分桶、共面去重/薄纱拆离与全骨锚定载体 VPK 编译、PR #35 原生修正、原 4K/8K 资产与 `native_latex` GPU 材质合并、并发导出 `*_ias2.zip`/`*_native.zip`/`*_prereq_ee6b1ba7e22d71ed.zip` 与优先导入 `*_ias2.zip` |
| `skyrim_to_hd2/blender_worker.py` | 104.3 KB | 路线 B Blender 5.3 无头工作进程：按需加载目标/基底 Unit（`HD2_FAST_MESH=1` + `copy_loaded=False`）、`hd2sdk_ce` 向量化读写、解剖分区笼式拟合与 `BVHTree` 防穿模（含逐顶点 `is_boot_v` 掩码、`0.125 m` 脚杯门控与腿段逆向探测）、双路径高跟裸脚重摆、向量化 UV/顶点色写出与空闲槽位回写 |
| `skyrim_to_hd2/hd2_base_ias_rig.py` | 74.4 KB | 路线 B IAS 独立骨架升级器：跨全部视觉 Unit 的共享 $C^\infty$ 空间微分同胚女性骨骼、向量化骨骼索引解码、挂点骨权重剥离与肩腋跷跷板抑制、紧身衣物 `libigl` 三角面最近点 + 重心坐标连续皮肤权重锁定（含 `cKDTree` 回退）、PR #35 肩/膝权重平滑交接、高跟踝枢轴抬升与 3D 空间物理链按角色注入 |
| `skyrim_to_hd2/preview.py` | 40.7 KB | `moderngl` 无头 GPU 光栅化 + 纯 `numpy` `float32` CPU Z-buffer 回退的多视角预览图渲染（零抽稀丢面、含细分 UV 贴图采样、面部颈环特写、手部俯视与物理骨叠加）；另提供诊断渲染：`signed_distance_to_surface`、`diag_fit_distance_colors`、`diag_normal_orientation_colors`、`diag_weight_cliff_colors` 与 `render_diagnostics_sheet` |
| `skyrim_to_hd2/pipeline.py` | ~53 KB | 顶层路线分流、双路线 `inspect_project`、路线 A 全链路阶段编排、`TYPE_MATERIAL` `.gpu_resources` 激活、`*_prereq_ee6b1ba7e22d71ed.zip` 前提包导出、`import_sources_to_library` 自动入库（优先 `*_ias2.zip`）、`build_report.json` 输出（含 `ias2_zip_path` 与 `ias2_validation`）与 `_work\` 整理 |

仓库另在 `skyrim_to_hd2/bsa_extractor.py`（纯 Python BSA/BA2 解包回退）与 `skyrim_to_hd2/hd2unit.py`（Stingray Unit 流解析）内置了自研工具模块，摆脱对外部 `tools\` 目录脚本的硬依赖；并在 `third_party\hd2sdk_ce\` 内置了基于 `Boxofbiscuits97/HD2SDK-CommunityEdition` v3.12.0 裁剪适配的 Blender 插件副本（放宽了原插件 `5.2` 版本上限，新增 `HD2SDK_HEADLESS=1` 开关跳过启动联网检查与全量 DSAR 扫描，自带 `deps\texconv.exe` 与 `third_party\hd2sdk_ce.ini`）。

## 3. 已验证场景与产物结构

`out\<name>\`（已列入 `.gitignore`）统一只保留成品 ZIP（默认 IAS 2.0 单包 `*_ias2.zip`，`v1`/`both` 可保留 `*_patch.zip` 与 `*.hd2irpack.zip`，以及 `*_native.zip`）、多视角预览图与 `build_report.json`，中间产物（含 `ias_format="auto"`/`"v2"` 时的 1.x 中间包）统一收拢在 `out\<name>\_work\`。已跑通验证的代表性场景如下：

| 场景 | 路线与目标护甲 | 验证要点 |
| --- | --- | --- |
| `Cat Walker`（Erin + `Vanta Luxe`） | 路线 A → `DP-8` | 纯 Python 素体/颈环焊接、`.jslot` 成年比例头模、`Hide Straps` Zap 与 IAS 2.0 单包及原生包 |
| `Cat Walker`（Milltina 基底） | 路线 B → `DP-8` | 现成角色身体/4K-8K 材质提取、`Hide Straps` Zap、封闭靴防穿袜、差分开关与共享微分同胚 IAS 2.0 单包 |
| `EvilFall Re`（B 版半透乳胶/PVC + 发光管线） | 路线 B → `DP-8` | 半透 `native_latex` 原生 DXBC 预乘乳胶/PVC 叠 2048px 全彩 `alphaclip` 网格壳与文字贴花、胸罩薄纱升级半透亮黑乳胶 + `*_prereq_ee6b1ba7e22d71ed.zip`、柔和版 `3` 节前飘带与外套后摆/宽袖物理、关闭乳摇（`ias_breast_physics=False`，胸面与刚性胸饰锁回 `chest` 仅留臀/裙/尾/发/外套物理）、面罩低于眼底 `8.0 mm`、封闭细高跟裸脚防穿底、SMP `.mover` 剔除 |
| `Cat Walker`（跨护甲重映射 + Zap） | 路线 B → `O-3 → UF-16` | 跨护甲槽位重映射、`Hide Straps` Zap 剔除多余背带、封闭绑带高跟靴裸脚/小腿防穿袜、`DXT5` 非 DX10 DDS 解码与 IAS 2.0 单包 |

## 4. 待实机确认项与后续迭代队列

待实机确认与现存边界：路线 B 现已完成挂点骨权重剥离（`support_mg -> chest`、`attach_intelpad/attach_samplepouch -> spine1`）、窄肩内侧跷跷板权重抑制及上躯干/肩腋衣物法线内偏 `1.2 cm` 基底皮肤权重锁定并通过三姿态 IAS `Core.frame` 蒙皮仿真验收；`native_latex` 原生 DXBC 预乘半透乳胶已完成 `d3d11.dll` WARP 全部 12 变体编译验证、`hd2mod import inspect` 三包严格通过与 `EvilFall Re` 端到端产出（9 个独立 GPU 材质 + `prereq_ee6b1ba7e22d71ed.zip`），待进入 Helldivers 2 局内/舰桥/军械库/缩略图做实际观感与高光/透肤度微调验收；另 `latex_use_prereq_queues = False`（免 `render_config` 共享前提、直连原版 `hdr_screen_effects`）已预留分支并列为 TODO；IAS 伴随包现已同时生成 `owned_*.isolation.ini` 基础隔离路由与 `hd2free_*.difference.ini` 差分开关（`PanelCatalog.read` 实测 `mode=FREE`），但差分仍受 IAS 格式限制：同一槽位只能有一个双态开关（同槽多令牌会合并），多档位需克隆等价 rig 才能满足 target 唯一性；`.jslot` 解析已支持 `NPC Head [Head]` 节点缩放，其余局部身体节点 `transforms` 与 `bodyMorphs` 暂不叠加在 BodySlide 之上。

后续迭代优先级：先完成 `evilfall_re_b_milltina` 启用 `prereq_ee6b1ba7e22d71ed.zip` 后的实机半透乳胶与腋下/持枪动态复验，并评估无前提 `hdr_screen_effects` 回退可行性；`hd2free_*.difference.ini` 已打通（`outfit.toggleable_parts` -> IAS 面板「开启/关闭」开关，隐藏态走 SDK point 身份，`PanelCatalog.read` 实测 `mode=FREE`），待在游戏内确认开关生效与脱穿后无残留碰撞体，并决定是否为同槽位多令牌提供多档位（需克隆等价 rig 以满足 target 唯一性）；最后视需求评估 `.hd2pose`（`HD2POSE1`）角度驱动修型曲线或非头部 `.jslot` 骨骼缩放。

## 5. 近期变更台账

仓库已由 Git 管理（主分支 `main`，跟踪 `origin/main`；2026-12-03 起在 `refactor/split-stage-functions` 分支做超长函数拆分），完整历史以 `git log` 为准：`git log --oneline` 看脉络，`git show <sha>` 看单次改动全貌。本节只保留最近几轮的一行摘要，用于快速对齐"上一轮改了什么"，不再堆逐条过程记录；2026-12-03 之前的 28 条长记录已原文归档到 `docs/agent/changelog-archive-20261203.md`。

| 日期 | 涉及文件 | 摘要 |
| --- | --- | --- |
| 2026-12-08 | `AGENTS.md`, `README.md`, `docs\agent\*` | 将功能完成后交付门默认测试基线由 `Dark Rebel` 切换为 `Cat Walker`（新建路线 A `configs\example_cat_walker_erin.json` 与路线 B `configs\example_cat_walker_milltina_hd2mod.json`，并同步更新 `configs\cat_walker_milltina_o3_uf16.json` 至 IAS 2.0）：路线 A (`124,718` 顶点 / `207,953` 面)、路线 B `DP-8` (`80,223` 顶点 / `127,803` 面 / 含 `jacket+belt` 差分开关) 与跨护甲 `O-3→UF-16` (`161,017` 顶点 / `237,099` 面) 三套构建均 `warnings=[]`、`inspect2=ready`、`manifeststrict`，全库 91 项 `unittest` 全通 |
| 2026-12-08 | `config.py`, `ias_exporter.py`, `data\ias_source_63.json`, `hd2_base_mod.py`, `hd2_bridge.py`, `pipeline.py`, `cli.py`, `wizard.py`, `tests\test_ias2_packaging.py`, `README.md`, `docs\agent\*` | 完成 IAS 2.0 全链路适配与新版 `hd2mod.exe` 兼容：新增 `hd2.ias_format`/`hd2.author` 与 `Worker.zip`（`stock_catalog.json` + `bones.json`）+ `data\ias_source_63.json` 无 1.x 残留目录独立元数据回退；路线 A/B 均在补丁与 `PACKAGE` 补齐 `hd2free_*.difference.ini` 的 `off` 点位 Unit、在 `.hd2irpack.zip` 根写入 `mod_info.json` + `icon.png` 并调用 `hd2mod ias convert2`/`inspect2` + `import inspect` 输出单包 `*_ias2.zip`（中间 1.x 双包收拢至 `_work\`，入库优先选 `*_ias2.zip`）；修复 `hd2_base_mod._compile_outfit_materials_to_hd2` 最小载体 VPK 锚定全套核心天际骨满足新版 `vpk2patch` 蒙皮链校验；`91` 项 `unittest` 与路线 A/B `DP-8`（含差分开关）端到端构建 `warnings=[]`、`inspect2=ready`、`manifeststrict` 全通 |
| 2026-12-08 | `ias_exporter.py`, `hd2_base_ias_rig.py`, `joint_reweight.py`, `tests\test_binary_contracts.py`, `docs\agent\*` | 修复 `Cat Walker`（跨 `O-3→UF-16` 含 `_VanillaExtraHide` 占位 Unit 与多流 LOD3）IAS2 转换失败的两处根因：`_convert_unit_to_ias_point` 改为清零全部顶点流的全部顶点与索引并收紧各段为 `sv_cnt=1, s_cnt=3` 与微小包围盒（消除 `03de5bef0ec531f4` 第二个流残留 23 个非零剔除盒顶点被误判缺 `rigbin`）；`hd2_base_ias_rig.upgrade_merged_units_to_ias_custom_rig` 与 `joint_reweight` 补齐对 `st_i > 0` 多顶点流（LOD 1~3）的形变与骨骼调色板重映射（消除 `ef713b46b1df958d` 等 7 个 Unit LOD3 越界骨骼索引 `58`）；`cat_walker_milltina_o3` 重建 `warnings=[]`、`hd2mod ias convert` 转标准包 `rc=0`（19 Units）与 85 项 `unittest` 全通 |
| 2026-12-07 | `config.py`, `native_shader_mat.py`, `materials.py`, `pipeline.py`, `tests\test_native_shader_mat.py`, `docs\agent\*` | 为背字贴花（`EFR_Jacket.j2`/`g2`）、合并发光（`EFR_Jacket.j` 修复 `merged_glow_mask` 漏传 `glow_rgba_for_native`）及不透明科技纹路/灯芯（`*.l`/`*.m`/`EFR_MainSuit.t`）接入 GPU 实时 `cb0[43].w` 呼吸闪烁+流水波纹自发光：镂空贴花走 `0x26f45179` 写深度 `native_cutout_emissive`（`DepthWrite=1`, `clip(0.45)` 防穿底互遮），不透明件走 `0x8798da02` `native_anim_emissive`（34 blocks / 92 PS、按 `[Metallic, Roughness, 255, 0]` 写 `__tex_illuminate_data` 与 `float3` TOC 变量）；84 项 `unittest`（3.380 s）、`evilfall_re_b_milltina`（14 材质 GPU 全部 WARP+隔离校验及 `IAS DLL` 通过）与三包 `manifeststrict` 全通 |
| 2026-12-06 | `native_shader_mat.py`, `materials.py`, `tests\test_native_shader_mat.py`, `docs\agent\*` | 压制强光环境下黑色半透乳胶透穿泛浅：`BLACK_TRANSLUCENT_LATEX_SAMPLE` 调深至 `albedo=[3,4,5]`、`rmo=[26,0,255,0]`、`alpha=round(p50*1.42)∈[128,232]`（`EvilFall` `217/255 ≈ 85.1%` 不透）、`edge_alpha=0.94`、`rim_boost=0.03`、`specular_preserve=0.82` 并直通绑定 `__sheer`；`native_shader_mat.py` 将 `spec_preserve` 阈值收紧至 `lum > 0.38` 防强光中灰抬透底；81 项 `unittest`（2.013 s）、`evilfall_re_b_milltina` 与三包 `manifeststrict` 全通 |
| 2026-12-06 | `config.py`, `hd2_base_ias_rig.py`, `ias_exporter.py`, `configs\evilfall_re_b_milltina.json`, `README.md`, `tests\*`, `docs\agent\*` | 彻底关闭 `evilfall_re_b_milltina` 胸部摇晃并调柔外套物理：新增 `rig.ias_breast_physics` 独立开关并在 `evilfall_re_b_milltina.json` 置为 `false` + `breast_physics_weight=0.0`（跳过 `phys_breast_*` 建链与刚性胸饰重锁，保留臀/裙/发/尾/外套物理，`Bones=117` / `jiggle=54`）；`ias_exporter.py` 拆出 `is_jacket_cloth`（`k=4.8 / d=0.24 / 20°`）并收紧 `is_tape`（`k=3.6 / d=0.20 / 24°`），`Core.frame` 实测外套后摆/飘带/宽袖摆角由 `26.2°/46.4°/34.0°` 降至 `15.5°/26.8°/17.1°`；`warnings=[]`、`physics=14`、`live_frame_ok=True`、三包 `manifeststrict`、81 项 `unittest` 全通 |
| 2026-12-06 | `hd2_base_ias_rig.py`, `ias_exporter.py`, `config.py`, `README.md`, `tests\*`, `docs\agent\*` | 修复胸链 `*_rt` 锚点反向并重调后胸壁双段乳摇：多节链 `add_chain` 改沿 `j1 - j0` 布置 `*_rt` 消除静息 `+4.71 cm` 反向上浮，将 `phys_breast_l/r` 移至后胸壁 `chest+(±0.060,-0.055,-0.010)`、`phys_breast_l/r_2` 置回 `chest+(±0.105,+0.125,-0.005)` 并恢复 `24%` 外丘二次滞后与等权刚性胸饰同步，参数定标为 `k=14.0 / d=0.48 / g=-0.45 / 10° / weight=0.90`（`Core.frame` 实测 `idle=-0.75 cm`、`walk=6.12 cm`、`sprint=10.53 cm`、`stop=3.93 cm / 2` 次软弹）；`evilfall_re_b_milltina` 全构建 `warnings=[]`、`physics=14`、`live_frame_ok=True`、三包 `manifeststrict`、81 项 `unittest` 全通 |
| 2026-12-06 及更早 | 见归档 | 2026-12-06 早先两轮与 2026-12-03 之前历史改动已原文归档到 `docs/agent/changelog-archive-20261203.md` |

维护约定：新改动只加一行摘要（不超过两句），详细根因、字节偏移与实测数字写进 commit message 或 `docs/agent/<主题>-<YYYYMMDD>.md` 快照；本表超过 8 行时把最旧的几行移入归档，保持表格可扫读。

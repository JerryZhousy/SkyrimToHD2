# 现行状态、模块拓扑与交接台账

最后更新：2026-12-12。本文件属于活文档，每次改动 `skyrim_to_hd2/` 模块、配置或重新生成基线产物后必须同步更新。

## 1. 当前成品基线

仓库两条转换路线均已完成端到端构建，并通过 IAS 2.0 单包编译链（`hd2mod ias convert2` + `hd2mod ias inspect2` `kind=ready`）与 `hd2mod.exe import inspect` 严格模式（`mode=manifeststrict`、`isBlocking=false`）校验；若本机同时保留 IAS 1.x 原生 C++ DLL 与 `Generator.zip`，亦同步保留验证兼容。

路线 A 基线（参考 `configs\example_erin.example.json` / `configs\example_cat_walker_erin.json`，目标护甲 `DP-8`）采用纯 Python 天际自建素体管线：`[Erin] CBBE 3BBB Body Amazing` 身体实时套用 `Vanta Luxe` 预设，服装取 `[SSE] Cat Walker - 3BA - SliderSet with strap zap`（启用 `Hide Straps` Zap 剔除多余挂带、搭配 `Tail White` / `HeadPhone Pink` / `Jacket Camo 1` 及 `toggleable_parts=["jacket","belt"]`），经 `smooth_armpit_weight_cliffs` 羽化外套腋下 A-pose 权重断崖，头模使用成年修长比例 RaceMenu `.jslot` 预设搭配银发 `BDOR Myriad`、`Icecream_Eyes\Blue.dds` 3D 蓝瞳与 `head_scale = 1.19` 头身比（总计 `124,718` 顶点 / `207,953` 三角面）。IAS 轨由 `ias_rig.py` 直通真实天际女体骨骼比例，经 `convert2` 产出单包 `cat_walker_self_use_DP-8_ias2.zip`（`23` 部件 / `11` 物理姿态配置 / `11` 原生预览宿主、`inspect2=ready`、`import=manifeststrict`、`warnings=[]`）。

路线 B 基线（参考 `configs\example_hd2mod.example.json` / `configs\example_cat_walker_milltina_hd2mod.json`，目标护甲 `DP-8`）采用现成 HD2 角色 Mod 基底管线：自动解析 `HD2ModManager\mods` 下的 `milltina lune eclipse 替换dp-8 换弹中_AR693388`（关联 `-本体` 与 `-材质包`），经仓库内置专属 BodySlide 预设 `Milltina Lune Eclipse`（`configs\Milltina Lune Eclipse.xml`）与无头 Blender 5.3 + `third_party\hd2sdk_ce` 穿戴拟合 `[SSE] Cat Walker - 3BA - SliderSet with strap zap`（同上 Zap 与配色，总计 `80,223` 顶点 / `127,803` 三角面），对封闭绑带高跟靴内的原生裸脚做贴地与防穿袜重摆且不删减任何脚部面片（`culled_body_triangles = 0`）。IAS 轨由 `hd2_base_ias_rig.py` 施加共享 $C^\infty$ 空间微分同胚自定义女性骨骼（`206` 骨 / `62` 物理节点）与 `hd2free_*.difference.ini`（`jacket+belt` 差分开关与对应无 rig 点位 Unit），经 `convert2` 产出单包 `cat_walker_milltina_DP-8_ias2.zip`（`27` 部件 / `16` 物理姿态配置 / `23` 原生预览宿主、`inspect2=ready`、`import=manifeststrict`、`warnings=[]`）。

跨护甲基线（`configs\nightveil_trancer_milltina.json`，2026-12-11 新增）以 `VRC Milltina 【幻艶夢欲 DarkDreamDesire】 替换 CPG-48`（`-本体` + `-材质包-白色材质包`，`6` 视觉身体 Unit / `1` 头盔 Unit / `16` 空闲槽位）为素体，跨护甲重映射到目标护甲 `DS-191`，拟合 `NightveilTrancer 夜幕幻舞` 的 `Black White` 配色全套 `6` 件（Jacket / Inner / Boots / Tail / Wings / Horns，2K 材质，解包目录 `_work\_extract_nightveil`）；每件 NIF 自带 `.m`（主材质）+ `.m2`（`shared\black.dds` 纯黑共面壳）+ `.mg`（`BSEffectShader` 发光层）三层，配置里按 `outfit.exclude_shapes` 显式剔除 `.m2`/`.t2`/`.t3`/`head_horn.h*` 死壳与 `*CollisionBody`/`VirtualGround`，8 个共面发光层由去重合并进基材 `emissive_overlays`（总计 `170,190` 顶点 / `214,819` 三角面 / `193` 骨含 `62` 物理、`culled_body_triangles = 0`）；`output_mode = "ias"` 只出单包 `nightveil_trancer_milltina_DS-191_ias2.zip`（`97.4 MB`、`25` 模型部件 / `8` 份物理与姿态配置 / `13` native hosts、`inspect2=ready`、`import=manifeststrict`、`warnings=[]`）与共享半透前提包 `*_prereq_ee6b1ba7e22d71ed.zip`。

仓库 `tests\` 目录提供 111 项纯 `unittest` 自动化回归测试（`python -m pytest tests -q`，105 通过 / 6 跳过，耗时约 `9.1 s`；含新增 `tests\test_pack_compression.py` 覆盖 zip9 原地重写与 7z 重打包），在原有 85 项基础上新增 `tests\test_ias2_packaging.py` 覆盖 `Hd2Config` (`ias_format`/`author`)、无 `ExternalRuntime`/`Runtime` 时基于 `Worker.zip` (`stock_catalog.json` + `bones.json`) 与内置 `data\ias_source_63.json` 的完整目录/63 骨回退、`append_free_point_units` 差分点位 Unit 补齐、`mod_info.json` + `icon.png` 根目录打包、`convert_to_ias2_package` (`convert2` + `inspect2` 数组 JSON + `import.mode`) 与 `resolve_import_sources` 优先入库 IAS 2.0 单包；另新增 3 项 `render_config` 前提包版本绑定用例、6 项 `hd2_anim` 编解码/重映射用例与 `test_sm5_imm_tokens_encoding` / `world` 拼接点紧邻 `mul_sat` 回归断言。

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
| `skyrim_to_hd2/cli.py` | ~46 KB | CLI 入口，提供十三个子命令与全 7 步参数（含 `--ias-format`、`--author`、`--no-native-latex`/`--latex-*`、`--compress`）并展示 IAS 2.0 单包与校验摘要 |
| `skyrim_to_hd2/hd2_anim.py` | 21 KB | Stingray `animation`（`0x931e336d7646cc26`）/ `bones`（`0x18dead01056b72e9`）编解码：LSB-first 位掩码、压缩/非压缩状态、四类 entry、双份 TOC 复制；`scan_animation_patches` 全库体检与 `remap_animation` 骨架重映射，用于 12-08 骨架重排后的动作 Mod 修复；`animation_mask_is_uniform` / `validate_animation` 作为交付门拦截混合压缩掩码、骨索引越界与往返不一致 |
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
| `skyrim_to_hd2/hd2_bridge.py` | 31.9 KB | 集成 `hd2mod.exe`：`vpk2patch --head-scale 1.0`（支持 `skip_import`、透传 `HD2_SELFILLUM_GAIN=1.0` 与 `--leg-refit`/`--shoulder-fix`/`--knee-blend`/`--shoulder-twist`）、`physbone embed-mod`、统一 `resolve_import_sources` + plan-gated `import`、直读二进制 LOD0 回读与高跟贴地平滑抬升 |
| `skyrim_to_hd2/hd2unit.py` | 8.5 KB | 内置纯标准库 Stingray Unit (`toc.bin` / `gpu_resources.bin`) 顶点流读写与八面体法线编解码器，摆脱对外部 `HD2ModManager\tools\hd2unit.py` 的路径依赖 |
| `skyrim_to_hd2/ias_rig.py` | 70.7 KB | 路线 A IAS 独立骨架轨：天际女体真实比例与体态 DQS 构建、Twist/3BA 胸臀 4 槽 `k/2048` 权重保留、周期 UV 分区消歧与 Unit 原地重写 |
| `skyrim_to_hd2/ias_exporter.py` | 128.3 KB | IAS 1.x/2.0 双格式导出与目录层：支持 `ExternalRuntime/ArmorAssets.zip` 与 IAS 2.0 `app/Assets/Patch/Worker.zip`（`stock_catalog.json` + `bones.json`）及内置 `data/ias_source_63.json` 63 骨表无残留回退；HD2 patch TOC 读写、`.package` 构造、原生单组替换打包、Stingray `LODGroup` 修正、`.rigbin`/`.hd2phys`/`blake2s` `.isolation.ini`/`hd2free_*.difference.ini`（自动补齐 `off` 点位 Unit 到补丁与 `PACKAGE`）/根级 `icon.png` + `mod_info.json` 写出、可选 1.x C++ DLL 校验，以及 `convert_to_ias2_package` 调用 `hd2mod ias convert2` + `inspect2` + `import inspect` 输出独立 `*_ias2.zip` |
| `skyrim_to_hd2/ias_difference.py` | 9.3 KB | `hd2free_*.difference.ini` 生成：`plan_free_parts` 按槽位聚合 `outfit.toggleable_parts` 令牌、`build_difference_manifest` 渲染 `free_part`/`free_option`/`free_route`（隐藏态 = 无 rig 的 SDK point 身份）、`free_manifest_id` 稳定命名 |
| `skyrim_to_hd2/joint_reweight.py` | 56.2 KB | 移植自 `HD2ModManager#35` 的纯向量化关节几何与蒙皮权重修正：`align_route_b_units_knee_depth`（中位 X 矢状面膝深度测距、同步 `+Y` 前移并严格按 `MeshInfo+8` `<7f` 扩展包围盒、保护 `+0x24` `MeshInfo.Flags`）、`compute_knee_weight_blend`（对称/非对称膝区过渡带）与 `compute_shoulder_reweight`（向量化重映射与前 4 骨重归一化，支持跳过宽松外套 Unit）；Unit 解码侧按 `ias_exporter` 的组件格式白名单逐流校验并按 `bw_fmt` 真实宽度读写 `BONE_WEIGHT`（拒收 `fmt 29` 与未知格式、`fmt 28` 调色板 >256 骨跳过） |
| `skyrim_to_hd2/hd2_base_mod.py` | 140.9 KB | 路线 B 主控：现成 HD2 角色 Mod 发现与解析（支持 `-材质包`/`-material`）、复用 `ias_exporter` 目录的护甲识别与跨护甲重映射、智能分桶、共面去重/薄纱拆离与全骨锚定载体 VPK 编译、PR #35 原生修正、原 4K/8K 资产与 `native_latex` GPU 材质合并、并发导出 `*_ias2.zip`/`*_native.zip`/`*_prereq_ee6b1ba7e22d71ed.zip`、`_compress_route_b_packages` 可选重压成品包（导入前执行）与优先导入 `*_ias2.zip` |
| `skyrim_to_hd2/blender_worker.py` | 104.3 KB | 路线 B Blender 5.3 无头工作进程：按需加载目标/基底 Unit（`HD2_FAST_MESH=1` + `copy_loaded=False`）、`hd2sdk_ce` 向量化读写、解剖分区笼式拟合与 `BVHTree` 防穿模（含逐顶点 `is_boot_v` 掩码、`0.125 m` 脚杯门控与腿段逆向探测）、双路径高跟裸脚重摆、向量化 UV/顶点色写出与空闲槽位回写 |
| `skyrim_to_hd2/hd2_base_ias_rig.py` | 88.9 KB | 路线 B IAS 独立骨架升级器：跨全部视觉 Unit 的共享 $C^\infty$ 空间微分同胚女性骨骼、向量化骨骼索引解码（按 `bw_fmt` 真实宽度回写权重、调色板 >256 骨直接报错）、挂点骨权重剥离与肩腋跷跷板抑制、紧身衣物 `libigl` 三角面最近点 + 重心坐标连续皮肤权重锁定（含 `cKDTree` 回退）、PR #35 肩/膝权重平滑交接、高跟踝枢轴抬升与 3D 空间物理链按角色注入 |
| `skyrim_to_hd2/preview.py` | 40.7 KB | `moderngl` 无头 GPU 光栅化 + 纯 `numpy` `float32` CPU Z-buffer 回退的多视角预览图渲染（零抽稀丢面、含细分 UV 贴图采样、面部颈环特写、手部俯视与物理骨叠加）；另提供诊断渲染：`signed_distance_to_surface`、`diag_fit_distance_colors`、`diag_normal_orientation_colors`、`diag_weight_cliff_colors` 与 `render_diagnostics_sheet` |
| `skyrim_to_hd2/pipeline.py` | ~55 KB | 顶层路线分流、双路线 `inspect_project`、路线 A 全链路阶段编排、`TYPE_MATERIAL` `.gpu_resources` 激活、`*_prereq_ee6b1ba7e22d71ed.zip` 前提包导出、`import_sources_to_library` 自动入库（优先 `*_ias2.zip`）、`build_report.json` 输出（含 `ias2_zip_path`、`ias2_validation` 与 `package_compression`）与 `_work\` 整理 |
| `skyrim_to_hd2/pack.py` | 10.3 KB | 构建后成品包重压：`recompress_zip_inplace`（保成员顺序/时间戳/空成员 STORED，临时文件 + `os.replace` 原子换入）、`repack_zip_to_7z`（解包到同盘临时目录后 `7z a -t7z -mx=5 -m0=lzma2:d=8m -ms=on` 并 `7z t` 校验，包根与 ZIP 根一致、无包装目录；档位见 `DEFAULT_LZMA2_LEVEL`/`DEFAULT_LZMA2_DICT`）、`resolve_7z_exe`（优先 HD2ModManager 自带 `bin\third_party\7zip\7z.exe`）、`compress_packages`/`collect_zip_targets` 批量入口 |

仓库另在 `skyrim_to_hd2/bsa_extractor.py`（纯 Python BSA/BA2 解包回退）与 `skyrim_to_hd2/hd2unit.py`（Stingray Unit 流解析）内置了自研工具模块，摆脱对外部 `tools\` 目录脚本的硬依赖；并在 `third_party\hd2sdk_ce\` 内置了基于 `Boxofbiscuits97/HD2SDK-CommunityEdition` v3.12.0 裁剪适配的 Blender 插件副本（放宽了原插件 `5.2` 版本上限，新增 `HD2SDK_HEADLESS=1` 开关跳过启动联网检查与全量 DSAR 扫描，自带 `deps\texconv.exe` 与 `third_party\hd2sdk_ce.ini`）。

## 3. 已验证场景与产物结构

`out\<name>\`（已列入 `.gitignore`）统一只保留成品 ZIP（默认 IAS 2.0 单包 `*_ias2.zip`，`v1`/`both` 可保留 `*_patch.zip` 与 `*.hd2irpack.zip`，以及 `*_native.zip`）、多视角预览图与 `build_report.json`，中间产物（含 `ias_format="auto"`/`"v2"` 时的 1.x 中间包）统一收拢在 `out\<name>\_work\`。已跑通验证的代表性场景如下：

| 场景 | 路线与目标护甲 | 验证要点 |
| --- | --- | --- |
| `Cat Walker`（Erin + `Vanta Luxe`） | 路线 A → `DP-8` | 纯 Python 素体/颈环焊接、`.jslot` 成年比例头模、`Hide Straps` Zap 与 IAS 2.0 单包及原生包 |
| `Cat Walker`（Milltina 基底） | 路线 B → `DP-8` | 现成角色身体/4K-8K 材质提取、`Hide Straps` Zap、封闭靴防穿袜、差分开关与共享微分同胚 IAS 2.0 单包 |
| `EvilFall Re`（B 版半透乳胶/PVC + 发光管线） | 路线 B → `DP-8` | 半透 `native_latex` 原生 DXBC 预乘乳胶/PVC 叠 2048px 全彩 `alphaclip` 网格壳与文字贴花、胸罩薄纱升级半透亮黑乳胶 + `*_prereq_ee6b1ba7e22d71ed.zip`、柔和版 `3` 节前飘带与外套后摆/宽袖物理、关闭乳摇（`ias_breast_physics=False`，胸面与刚性胸饰锁回 `chest` 仅留臀/裙/尾/发/外套物理）、面罩低于眼底 `8.0 mm`、封闭细高跟裸脚防穿底、SMP `.mover` 剔除、手套 NIF 内嵌 `Hands`（`FemaleHands_1.dds`，`6,374v/11,776t`）按素体皮肤去重 |
| `Cat Walker`（跨护甲重映射 + Zap） | 路线 B → `O-3 → UF-16` | 跨护甲槽位重映射、`Hide Straps` Zap 剔除多余背带、封闭绑带高跟靴裸脚/小腿防穿袜、`DXT5` 非 DX10 DDS 解码与 IAS 2.0 单包 |
| `NightveilTrancer`（`DarkDreamDesire` 素体 + 6 件全套） | 路线 B → `CPG-48 → DS-191` | 6 件套（外套/内衬/靴子/尾巴/翅膀/头角）分槽、`.m/.m2/.mg` 三层共面壳剔除与 8 个发光层合并、内衬内嵌 `3BA`/`Feet` 素体去重、露踝高跟靴裸脚踮脚重摆、跨护甲 `16` 空闲槽位重映射与仅 IAS 单包输出 |

## 4. 待实机确认项与后续迭代队列

待实机确认与现存边界：路线 B 现已完成挂点骨权重剥离（`support_mg -> chest`、`attach_intelpad/attach_samplepouch -> spine1`）、窄肩内侧跷跷板权重抑制及上躯干/肩腋衣物法线内偏 `1.2 cm` 基底皮肤权重锁定并通过三姿态 IAS `Core.frame` 蒙皮仿真验收；`native_latex` 原生 DXBC 预乘半透乳胶已完成 `d3d11.dll` WARP 全部 12 变体编译验证、`hd2mod import inspect` 三包严格通过与 `EvilFall Re` 端到端产出（9 个独立 GPU 材质 + `prereq_ee6b1ba7e22d71ed.zip`），待进入 Helldivers 2 局内/舰桥/军械库/缩略图做实际观感与高光/透肤度微调验收；另 `latex_use_prereq_queues = False`（免 `render_config` 共享前提、直连原版 `hdr_screen_effects`）已预留分支并列为 TODO；IAS 伴随包现已同时生成 `owned_*.isolation.ini` 基础隔离路由与 `hd2free_*.difference.ini` 差分开关（`PanelCatalog.read` 实测 `mode=FREE`），但差分仍受 IAS 格式限制：同一槽位只能有一个双态开关（同槽多令牌会合并），多档位需克隆等价 rig 才能满足 target 唯一性；`.jslot` 解析已支持 `NPC Head [Head]` 节点缩放，其余局部身体节点 `transforms` 与 `bodyMorphs` 暂不叠加在 BodySlide 之上。

2026-12-08 Arrowhead 大版本（UI + 粒子渲染重做、新增腰带与游乐园互动导致动作排序重排）带来两项外部风险：一是 `prereq_ee6b1ba7e22d71ed.zip` 这类整体替换 `render_config` 的前置包必须按新 build 重建（已完成版本绑定与超集校验，`evilfall_re_b_milltina` 已重建），旧包留在库里会抹掉原厂新增的 `weather_shelter_volume` / `wind_canopy_mask` 并表现为 UI 放大 400%；二是社区反馈「改了动作的 Mod 与缩肩 Mod 出现大小不一」——本项目两条路线均不写动画库（`.rigbin` 只做 63 骨映射、`Core.frame` 仅用于自检蒙皮），缩肩由 `hd2_base_ias_rig` 的自定义骨骼在 IAS 包内完成，理论不受动作索引重排影响，但**仍需实机确认**：若局内出现身体与护甲比例不一致，优先排查是否漏覆盖了目标护甲新增的 Unit（腰带类新部件）。

2026-12-09 更新：`native_anim_emissive`（`0x8798da02`）在世界着色器整面发白/发青的根因已定位并实机复验通过——`_find_opaque_emissive_hook_span` 误将 `mul_sat` 操作码写成 `0x32`（`MAD`）而非 `0x38`（`MUL`）导致拼接提前并被原版 `idata` 覆盖为全表面发光，同时修正 `_imm_tokens` 单分量标量立即数编码并将 `emissive_toc_intensity` 默认改回 `0.0`；修复包已替换 `out/evilfall_re_b_milltina` 与 HD2ModManager 库内旧包（101 项 `unittest` 全通、`warnings=[]`、`inspect2=ready`、`manifeststrict`），过程试验包已移至 `D:\待删除\`，详见 `docs/agent/material-set-12-08-breakage-20261209.md`。

后续迭代优先级：先完成 `evilfall_re_b_milltina` 启用 `prereq_ee6b1ba7e22d71ed.zip` 后的实机半透乳胶与腋下/持枪动态复验，并评估无前提 `hdr_screen_effects` 回退可行性；`hd2free_*.difference.ini` 已打通（`outfit.toggleable_parts` -> IAS 面板「开启/关闭」开关，隐藏态走 SDK point 身份，`PanelCatalog.read` 实测 `mode=FREE`），待在游戏内确认开关生效与脱穿后无残留碰撞体，并决定是否为同槽位多令牌提供多档位（需克隆等价 rig 以满足 target 唯一性）；最后视需求评估 `.hd2pose`（`HD2POSE1`）角度驱动修型曲线或非头部 `.jslot` 骨骼缩放。

**未结案的路线 B 遗留（详见 `docs/agent/nightveil-trancer-handover-20261211.md`）**：`NightveilTrancer × DarkDreamDesire → DS-191` 目前成品可交付（`warnings=[]`、`inspect2=ready`、`manifeststrict`），但脚踝处**裤腿与皮肤仍未对齐**——`587a756` 让腿部覆件跟随的只是 `calf_fade` 那一路位移，而踝部皮肤是被踮脚姿态（绕 `A_cur` 旋转 + `delta_foot`）摆放的，靴口处 `calf_fade ≈ 0` 导致两者分家（实测踝段 `z 0.12~0.24 m` 裤腿质心落后身体 `15~20 mm`，`z > 0.20 m` 外露率 `5.0%`）。正解是把 `calf_records` 扩成含 `(A_cur, R_plantar, delta_foot, z_ankle_lo/hi)` 的完整脚部变换，在重放时按 `wf_s` 同构做双路混合。另有鞋底 ±3.4° 内旋倾角（源 NIF 前掌内缘低 `5.3 mm`，左右镜像；绕靴口质心掰平会让裤腿穿出鞋帮，需与上一项同一套「同步旋转」框架）与靴头前下缘露趾（缺可靠「闭口/露趾」判据）两项。

## 5. 近期变更台账

仓库已由 Git 管理（主分支 `main`，跟踪 `origin/main`；2026-12-03 起在 `refactor/split-stage-functions` 分支做超长函数拆分），完整历史以 `git log` 为准：`git log --oneline` 看脉络，`git show <sha>` 看单次改动全貌。本节只保留最近几轮的一行摘要，用于快速对齐"上一轮改了什么"，不再堆逐条过程记录；2026-12-03 之前的 28 条长记录已原文归档到 `docs/agent/changelog-archive-20261203.md`。

| 日期 | 涉及文件 | 摘要 |
| --- | --- | --- |
| 2026-12-12 | `hd2_anim.py`, `cli.py`, `tests\test_hd2_anim.py`, `docs\agent\*` | 修复上一轮动作 Mod 重映射补丁实机「站立不动」：`remap_animation` 把 donor（原版压缩状态）直接搬进新增索引 22，形成 90 根 raw + 1 根 compressed 的**混合压缩掩码**——本机 15 个原版 clip 全 `0xFF`、Blender 导出 Mod clip 全 `0x00`、库里唯一可用 91 骨动作 Mod `Win Pose -` 也全 `0x00`，混合掩码位序从未被真实资产验证，引擎整份 clip 解析失败故无骨骼被驱动；改为 donor 状态一律解压后按 raw 写出、entries 保持作者 30 fps 时间序（不再重排骨序），并新增 `animation_mask_is_uniform` / `validate_animation` 交付门（掩码不均匀 / 骨索引越界 / 往返不一致直接 `exit 3`）；三个 clip 除 `bone_count` 与骨索引外与原文件逐项相同，87/90 根骨静止偏移吻合 `0.5 mm` 复核了映射前提，`pytest` 109 通过 / 6 跳过 |
| 2026-12-12 | `body_cull.py`, `hd2_base_mod.py`, `blender_worker.py`, `pipeline.py`, `tests\test_pipeline_regressions.py`, `docs\agent\*` | 修掉手套 NIF 内嵌 `Hands` 与基底素体手叠成「两只手」，并处理手套与手的交叠：新增 `is_hand_skin_shape`（`shader_type==5` 且 `femalehands` 贴图 / `SBP_33_HANDS` / 名为 `Hands`）→ `is_body_skin_shape` 复用；路线 B 打 `is_hand_skin_v` 标记后由 worker 从 Unit 剔除且不编译该皮肤材质，路线 A 走内嵌素体去重（`--no-hands` 时保留服装手）。新增 `_lift_glove_off_hand`：只把手背护片陷进基底手的顶点抬到皮肤上方 `0.5 mm`（上限 `3.5 mm`），修掉「护片切手指 / 腕口环被顶离前臂」。`evilfall_re_b_milltina` 重建 `254,493` 顶点 / `333,505` 三角面（原 `260,867`/`345,281`）、`warnings=[]`、`inspect2=ready`、两包 `manifeststrict` |
| 2026-12-11 | `blender_worker.py`, `docs\agent\*` | 让腿部覆件跟随踮脚位移场，消除靴口「脚背与小腿错位」：`_pose_hd2_bare_feet_into_boots` 经 `calf_records` 出参暴露每侧 `(side, delta_calf, z_lo, z_hi)`，调用方对踮脚前已保存的裤腿 Unit 重放同一 `fade` 并重新 `ent.Save()`（保存块不再删除带 `leg_cov` 的 Blender 对象）；跟随掩码剔除靴壳、`z < 0.11 m` 用 smoothstep 压回 0（否则鞋被平移、裤腿被推出鞋面）。基线 `cat_walker_milltina` 重建后 `80,223` 顶点 / `127,803` 三角面 / `206` 骨与 `warnings=[]` 不变 |
| 2026-12-11 | `blender_worker.py`, `docs\agent\*` | 修复含内嵌 `feetShape` 的高跟靴把基底小腿拽出紧身裤：`_pose_hd2_bare_feet_into_boots` 的 `calf_fade` 由固定 `0.12 → 0.40 m` 改为收敛到靴筒开口（`min(max(boot_top_z - 0.005, 0.14), 0.19)`），因腿部覆件在踮脚前已拟合、长过渡带会把胫骨按 `delta_foot` 平移而裤子不跟随；`NightveilTrancer` 实测 `z 0.09~0.33 m` 外露率 `17.3% → 2.6%`（`z > 0.20 m`），基线 `cat_walker_milltina` 无 `feetShape` 走另一分支，重建后 `80,223` 顶点 / `127,803` 三角面与 `warnings=[]` 完全不变 |
| 2026-12-11 | `configs\nightveil_trancer_milltina.json`, `docs\agent\*` | 新增跨护甲专项配置：`DarkDreamDesire`（CPG-48 本体 + 白色材质包）→ `DS-191`，拟合 `NightveilTrancer` `Black White` 全套 6 件并仅出 IAS 单包；按 `.m2/.t2/.t3/head_horn.h*` 死壳与 `*CollisionBody`/`VirtualGround` 显式排除，8 个共面发光层合并进基材；`170,190` 顶点 / `214,819` 三角面 / `193` 骨、`25` 部件 / `8` 物理姿态 / `13` native hosts、`warnings=[]`、`inspect2=ready`、`manifeststrict` |
| 2026-12-10 | `pack.py`, `config.py`, `cli.py`, `pipeline.py`, `hd2_base_mod.py`, `tests\test_pack_compression.py`, `README.md`, `docs\agent\*` | LZMA2 档位下放到 `-mx=5` + 8 MB 字典（新增 `hd2.package_compression_7z_level` / `_7z_dict` 与 `--compress-7z-level` / `--7z-level`、`--7z-dict`）：`cat_walker_milltina_ias2` 由 `-mx=9` 的 30.6 s / 42.8 MB 变为 6.6 s / 45.6 MB（快 4.6 倍、大 6%），`-mx=7` 与 `-mx=9` 实测体积完全相同；重建基线 `warnings=[]`，`.7z` 仍 `import=manifeststrict` / `ias inspect2=ready` |
| 2026-12-09 | `pack.py`, `pipeline.py`, `config.py`, `cli.py`, `tests\test_pack_compression.py`, `README.md`, `docs\agent\*` | 新增构建后成品包重压（`hd2.package_compression` = `off`/`zip9`/`lzma2`/`both` + `compress` 子命令）：`zip9` 原地重写为 deflate 9（同容器，`cat_walker_milltina_ias2` 80.0→75.7 MB），`lzma2` 另出 solid `.7z`（80.0→42.8 MB，管理器导入器自带 `7z.exe` 且接受 `.zip`/`.rar`/`.7z`，`import inspect` 均 `manifeststrict` 无阻塞项）；LZX/CAB 不可用，6 项新用例、`pytest` 105 通过 / 6 跳过 |
| 2026-12-09 | `ias_exporter.py`, `joint_reweight.py`, `hd2_base_ias_rig.py`, `hd2_bridge.py`, `hd2_base_mod.py`, `third_party\hd2sdk_ce\stingray\unit.py`, `tests\test_pipeline_regressions.py`, `docs\agent\*` | 从 `origin/refactor/split-stage-functions` 语义移植 `778b956` 的 Unit 顶点格式修复（该分支与本地 47 个提交属并行重构线，文本合并产生 42 处互斥冲突已放弃）：`BONE_WEIGHT` 按 `bw_fmt` 真实宽度读写（`fmt 35` 8 B `half4` / `fmt 3` 16 B `float4`）、组件格式白名单拒收 `fmt 29` 与未知格式、`fmt 28` 调色板 >256 骨拒绝回写；vendored `unit.py` 直取远端版本。新增 4 项合成 Stingray Unit 用例，`pytest` 99 通过 / 6 跳过 |
| 2026-12-09 | `native_shader_mat.py`, `config.py`, `materials.py`, `tests\test_native_shader_mat.py`, `docs\agent\*` | 根治 `native_anim_emissive`（`0x8798da02`）世界着色器整面发白/发青：`_find_opaque_emissive_hook_span` 修正 `world` 操作码 `0x32(MAD)→0x38(MUL)`+`_sat`+`exp o5` 校验使其落于第 558 行不被 `idata` 覆写，修正 `_imm_tokens` 标量 `0x4001`/向量 `0x4002` 编码并将 `emissive_toc_intensity` 默认改回 `0.0`；101 项 `unittest` 全通，实机复验通过并替换 `out\evilfall_re_b_milltina` 与库内旧包（详见 `material-set-12-08-breakage-20261209.md`） |
| 2026-12-08 及更早 | 见归档 | 2026-12-08 及更早历史改动已原文归档到 `docs/agent/changelog-archive-20261203.md` |

维护约定：新改动只加一行摘要（不超过两句），详细根因、字节偏移与实测数字写进 commit message 或 `docs/agent/<主题>-<YYYYMMDD>.md` 快照；本表超过 8 行时把最旧的几行移入归档，保持表格可扫读。

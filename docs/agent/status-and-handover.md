# 现行状态、模块拓扑与交接台账

最后更新：2026-11-30。本文件属于活文档，每次改动 `skyrim_to_hd2/` 模块、配置或重新生成基线产物后必须同步更新。

## 1. 当前成品基线

仓库两条转换路线均已完成端到端构建，并通过 IAS 原生 C++ DLL（`Core.open` + `Core.frame`）、`Generator.zip` 伴随装配编译链与 `hd2mod.exe import inspect` 严格模式校验。

路线 A 基线（参考 `configs\example_erin.example.json`，目标护甲 `DP-8`）采用纯 Python 天际自建素体管线：`[Erin] CBBE 3BBB Body Amazing` 身体实时套用 `Vanta Luxe` 预设，服装取 `[ELLE] 黑暗叛军-Dark Rebel 3BA` 的 `BrownBlackRed` 配色（排除冲突件 `Dress Overlay_1`），经 `smooth_armpit_weight_cliffs` 羽化外套腋下 A-pose 权重断崖（IAS 产物 `>8 cm` 异常拉伸三角面由 `342` 降至 `0`，最大边长由 `0.1205 m` 降至 `0.0632 m`），头模使用成年修长比例 RaceMenu `.jslot` 预设（面宽高比 `0.68`，眼位中线 `0.50`）搭配银发 `BDOR Myriad`、`Icecream_Eyes\Blue.dds` 3D 蓝瞳与 `head_scale = 1.19` 头身比（总计 `264,523` 顶点 / `457,827` 三角面）。IAS 轨由 `ias_rig.py` 直通真实天际女体骨骼比例，肩宽 `0.371 m`（原版男潜兵 `0.420 m`）、臂长 `0.556 m`（原版 `0.590 m`）、高跟贴地抬升 `+0.1036 m`、自定义物理节点 `103` 个；校验结果 `profiles=11, physics=11, assemblies=2, checked_units=23, live_frame_retarget_ok=True`，`warnings` 为空。

路线 B 基线（参考 `configs\example_hd2mod.example.json`，目标护甲 `DP-8`）采用现成 HD2 角色 Mod 基底管线：自动解析 `HD2ModManager\mods` 下的 `milltina lune eclipse 替换dp-8 换弹中_AR693388`（关联 `-本体` 与 `-材质包`，提取 `20,971` 顶点 LOD0 身体与 `14` 个空闲隐藏槽位），经仓库内置专属 BodySlide 预设 `Milltina Lune Eclipse`（`configs\Milltina Lune Eclipse.xml`，针对 Milltina 纯素体网格双向最小二乘拟合，胸臀轮廓误差较 `Vanta Luxe` 显著收敛并消除紧身衣胸口撕裂）与无头 Blender 5.3 + `third_party\hd2sdk_ce` 穿戴拟合 `[ELLE] 黑暗叛军-Dark Rebel 3BA`（`BrownBlackRed` 配色，总计 `210,758` 顶点 / `360,919` 三角面），对露趾绑带高跟靴内的原生裸脚做双铰链踮脚重摆且不删减任何脚部面片（`culled_body_triangles = 0`）。IAS 轨由 `hd2_base_ias_rig.py` 对全部视觉 Unit 施加共享 $C^\infty$ 空间微分同胚自定义女性骨骼，肩宽 `0.356 m`、臂长 `0.574 m`、双踝跨度由 `0.382 m` 收至 `0.270 m`、脚踝高跟枢轴 `0.191 m`、共享空间物理节点 `28` 个（胸、臀、后发/侧发及 `phys_skirt_l/r` 裙摆枪套外缘全链路激活），并经 `_synchronize_girdle_and_strip_sockets` 与 `_lock_garment_armpit_weights_to_skin` 剥离 `support_mg` 等挂点骨、消除窄肩内侧跷跷板权重并将上躯干/肩腋衣物法线内偏 `1.2 cm` 锁定至基底皮肤权重（IAS `Core.frame` 三姿态 Moller-Trumbore 穿模实测：跨胸持枪与高举过头 `Torso/L_Arm/R_Arm` 全部归 `0`，垂臂步态正背渲染可见破皮像素为 `0`）；校验结果 `profiles=23, physics=17, assemblies=2, checked_units=23, live_frame_retarget_ok=True`，`warnings` 为空。

仓库 `tests\` 目录提供 29 项纯 `unittest` 自动化回归测试（`python -m unittest discover -s tests -v`，耗时约 `0.09 s`），覆盖 VTF/VTX/MDL/VPK、Patch TOC、`.rigbin`/`.hd2phys` CRC 与签名、Stingray `LODGroup` 视锥剔除锚点重挂、挂点权重剥离与肩腋皮肤权重锁定（含头部饰件权重保护）、共面发光/透明叠层去重与同心玻璃套管过滤、Stingray `advanced` 材质 `EmissiveColor`/`EmissiveIntensity` 原地激活、宽松外套/飘带/袖口与尾巴空间物理链、MO2/BodySlide 路径与连续体重、ESP `ARMA`/`TXST` 同 NIF 多贴图变种、材质包识别、全步骤 CLI 参数、腋下权重断崖平滑、微分同胚空间物理与 Z-buffer 预览渲染。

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
   └── IAS 轨：   ias_rig.py + ias_exporter.py -> <name>_<护甲>_patch.zip + <name>_<护甲>.hd2irpack.zip + <name>_preview_ias.png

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
   └── IAS 轨：   hd2_base_ias_rig.py + hd2_base_mod._export_ias_for_merged_base_mod
                  -> <name>_<护甲>_patch.zip + <name>_<护甲>.hd2irpack.zip + <name>_preview_ias.png
```

`skyrim_to_hd2/` 核心模块清单（不含 `__init__.py` 与 `__main__.py`）：

| 模块 | 大小 | 职责 |
| --- | --- | --- |
| `skyrim_to_hd2/cli.py` | 28.9 KB | CLI 入口，提供 `list-presets`、`list-ias-armors`、`list-hd2-mods`、`list-outfits`、`list-jslots`、`select`（支持 `--full`）、`wizard`/`interactive`、`init-config`、`inspect`、`build` 十个子命令并覆盖全 7 步 CLI 参数 |
| `skyrim_to_hd2/wizard.py` | 22.1 KB | 全流程 7 步交互式配置向导：素体路线（含 `-材质包`/`-material` 识别）、BodySlide 与默认 `100` 体重、头模/发型/瞳色、MO2 服装与 ESP/同 NIF 多贴图变种、骨架物理与材质、目标护甲与导出设置 |
| `skyrim_to_hd2/config.py` | 13.5 KB | `ProjectConfig` 及各子配置 dataclass，JSON/YAML 读写与默认值定义（默认 `weight = "100"`） |
| `skyrim_to_hd2/mo2.py` | 31.2 KB | MO2 `modlist.txt` 优先级 VFS、`.esp` `ARMA`/`TXST` 同 NIF 多贴图变种解析、服装 Mod 与 `.jslot` 发现、连续体重 NIF 后缀归一、同名 DDS 跨目录兜底、BSA 按需解压 |
| `skyrim_to_hd2/nif_reader.py` | 39.8 KB | 天际 SE (`stream=100`) 与 LE (`stream=83`) NIF 解析，跳过无着色器 HDT 碰撞体，承载共面发光叠层合并元数据 |
| `skyrim_to_hd2/bodyslide.py` | 19.0 KB | 仓库 `configs\*.xml` 与 MO2 `SliderPresets/*.xml` 发现、`.osp` 与 `.osd`/`.bsd` 二进制偏移解码、UV/Zap/连续体重变形与法线重算 |
| `skyrim_to_hd2/jslot_head.py` | 56.9 KB | `.jslot` `HDPT`/`TXST`/`HNAM` 解析、`MuErinRace` 动态 3D 眼球睫毛重建、隔离式 `.tri` 滑条变形（缓存 `_tri_slider_cache_v4.pkl`）、`sculpt`、`tintInfo` 妆容与发型移植 |
| `skyrim_to_hd2/selector.py` | 23.6 KB | 服装同网格/同槽位冲突检测、同目录/子目录及 ESP `ARMA`/`TXST` 同 NIF 多贴图变种解析、交互式 `select` 向导、漫反射与配套贴图替换 |
| `skyrim_to_hd2/body_cull.py` | 16.1 KB | 内嵌素体识别、眼球反光壳/Erin 隐藏表情件/重复高光层过滤、共面发光/透明叠层去重合并与紧包自发光管芯的同心玻璃套管过滤、360° 斜向颈环焊接与法线平均、保守遮挡剔除 |
| `skyrim_to_hd2/skeleton.py` | 57.2 KB | 路线 A 原生轨：天际骨架加载、腋下躯干/手臂权重断崖羽化、DQS A-pose 转 T-pose、`Ramune` 肩臂比例对齐、Twist 折叠、SMP 骨链串联与 ValveBiped 映射 |
| `skyrim_to_hd2/materials.py` | 42.8 KB | `texconv.exe` 解码（保 `_SRGB` 亮度）、`SkinTone` 全身曲线对齐、写实头模 `_msn` 逆投射高通切线法线、切线法线校验、非镂空半透 PVC 归并 `advanced`、整面/叠层自发光烘焙、Stingray `EmissiveColor`/`EmissiveIntensity` 原地激活与 VTF v7.2 编码 |
| `skyrim_to_hd2/source_writer.py` | 18.3 KB | 纯 Python `.mdl` (v49) / `.vvd` (v4) / `.dx90.vtx` (v7, CW 绕序) / `.vpk` (v1) 编译器，超 60k 顶点自动分块 |
| `skyrim_to_hd2/hd2_bridge.py` | 19.1 KB | 集成 `hd2mod.exe`：`vpk2patch --head-scale 1.0`（透传 `HD2_SELFILLUM_GAIN=1.0`）、`physbone embed-mod`、plan-gated `import`、LOD0 回读与高跟贴地平滑抬升 |
| `skyrim_to_hd2/ias_rig.py` | 70.7 KB | 路线 A IAS 独立骨架轨：天际女体真实比例与体态 DQS 构建、Twist/3BA 胸臀 4 槽 `k/2048` 权重保留、周期 UV 分区消歧与 Unit 原地重写 |
| `skyrim_to_hd2/ias_exporter.py` | 90.5 KB | HD2 patch TOC 读写、`.package` 构造、原生单组替换打包、Stingray `LODGroup` 视锥剔除锚点与 `max_screen_height` 修正、IAS `.rigbin`/`.hd2phys`（含宽松布料与尾巴独立动力学参数）/`blake2s` `.isolation.ini`/`blake2b` `validated_point` 生成及 C++ DLL + `Generator.zip` 全链路校验 |
| `skyrim_to_hd2/hd2_base_mod.py` | 93.2 KB | 路线 B 主控：现成 HD2 角色 Mod 发现与解析（支持 `-材质包` 与 `-material`）、天际服装共面去重与材质自发光激活、头饰/自定义 SMP 物理骨语义提取、腋下权重平滑与 FK DQS + 高斯 RBF 预摆、多形状靴子统一贴地、Blender 调度、原 4K/8K 资产无损合并及向 IAS 传递基底皮肤集合与 Unit 角色表 |
| `skyrim_to_hd2/blender_worker.py` | 65.1 KB | 路线 B Blender 5.3 无头工作进程：`hd2sdk_ce` 解包 LOD0 身体、解剖分区笼式拟合（保留宽松外套/袖口廓形不向内收缩、跳过刚性头饰）与 `BVHTree` 防穿模、头饰 `head`/飘带 `chest`/尾巴 `hips` 精确权重覆写、多靴组合并的高跟靴原生裸脚双铰链踮脚重摆、向量化 UV/顶点色写出与空闲槽位回写 |
| `skyrim_to_hd2/hd2_base_ias_rig.py` | 61.4 KB | 路线 B IAS 独立骨架升级器：跨全部视觉 Unit 的共享 $C^\infty$ 空间微分同胚女性骨骼、向量化骨骼索引解码、挂点骨权重剥离与肩腋跷跷板抑制、上躯干/肩腋衣物皮肤权重锁定（保护头部饰件权重不被覆盖）、高跟踝枢轴抬升与胸臀发裙及宽松外套下摆/飘带/袖口/尾巴 3D 空间物理链按角色注入 |
| `skyrim_to_hd2/preview.py` | 17.2 KB | 纯 `numpy` + `Pillow` 向量化逐像素 Z-buffer 多视角预览图渲染（零抽稀丢面、含细分 UV 贴图采样、面部颈环特写、手部俯视与物理骨叠加） |
| `skyrim_to_hd2/pipeline.py` | 35.4 KB | 顶层路线分流、双路线 `inspect_project`、路线 A 全链路编排（含共面叠层去重与 `patch_1` 自发光激活）、`build_report.json` 输出与 `_work\` 整理 |

仓库另在 `third_party\hd2sdk_ce\` 内置了基于 `Boxofbiscuits97/HD2SDK-CommunityEdition` v3.12.0 裁剪适配的 Blender 插件副本（放宽了原插件 `5.2` 版本上限，新增 `HD2SDK_HEADLESS=1` 开关跳过启动联网检查与全量 DSAR 扫描，自带 `deps\texconv.exe` 与 `third_party\hd2sdk_ce.ini`）。

## 3. 已验证场景与产物结构

`out\<name>\`（已列入 `.gitignore`）统一只保留成品 ZIP（`*_patch.zip`、`*.hd2irpack.zip`、`*_native.zip`）、多视角预览图与 `build_report.json`，中间产物统一收拢在 `out\<name>\_work\`。

## 4. 待实机确认项与后续迭代队列

待实机确认与现存边界：路线 B 二轮实机测试确认侧看/仰看视锥剔除问题已彻底修复，仅余腋下与肩胸连接处在动态姿态下偶发皮肤穿透外套/紧身衣破皮；现已在 `hd2_base_ias_rig.py` 与 `hd2_base_mod.py` 完成挂点骨权重剥离（`support_mg -> chest`、`attach_intelpad/attach_samplepouch -> spine1`）、窄肩内侧跷跷板权重抑制及上躯干/肩腋衣物法线内偏 `1.2 cm` 基底皮肤权重锁定并通过三姿态 IAS `Core.frame` 蒙皮仿真验收，待重新导入游戏做腋下动态动作终验；IAS 伴随包当前仅生成 `owned_*.isolation.ini` 基础隔离路由，尚未生成 `hd2free_*.difference.ini` 局内可脱穿服装差分开关；`.jslot` 解析已支持 `NPC Head [Head]` 节点缩放，其余局部身体节点 `transforms` 与 `bodyMorphs` 暂不叠加在 BodySlide 之上。

后续迭代优先级：先完成路线 A / 路线 B 成品包重新导入后的实机腋下/持枪/冲刺飞扑复验；接着在 `ias_exporter.py` 与 `hd2_base_mod.py` 补齐 `hd2free_*.difference.ini` 生成以打通 `outfit.toggleable_parts` 局内换装开关；最后视需求评估 `.hd2pose`（`HD2POSE1`）角度驱动修型曲线或非头部 `.jslot` 骨骼缩放。

## 5. 近期变更台账

本仓库尚未初始化 `.git`，每次会话涉及代码、配置或文档结构的改动按时间倒序记入下表：

| 日期 | 涉及文件 | 变更摘要 |
| --- | --- | --- |
| 2026-11-30 | `nif_reader.py`, `body_cull.py`, `materials.py`, `hd2_bridge.py`, `hd2_base_mod.py`, `blender_worker.py`, `hd2_base_ias_rig.py`, `ias_exporter.py`, `pipeline.py`, `tests\test_pipeline_regressions.py`, `docs\agent\constraints-and-protocols.md`, `docs\agent\status-and-handover.md` | 全面根治 `evilfall_re_b_milltina` 实机 5 项缺陷并泛化至双管线：1）新增 `deduplicate_coplanar_overlays_and_glass_sheaths` 去重共面发光/透明叠加壳（消除紧身衣等 Z-fighting 闪烁，合并贴花与发光遮罩至底层材质）并剔除紧包（`<3.5 mm`）自发光管芯的半透明玻璃套管（恢复纯蓝胸管与全身管线原貌）；2）`materials.py` 修正非镂空半透 PVC 误切 `alphaclip` 问题、补齐整面自发光（`*.l` 无独立 glow 图）与叠层自发光 `$selfillum` 输出，透传 `HD2_SELFILLUM_GAIN=1.0` 并新增 `patch_hd2_material_emissive` 在编译后原地激活 HD2 `advanced` 材质的 `EmissiveColor`（`0xc985395a`）与 `EmissiveIntensity`（`0x02f6dc5b`）；3）`hd2_base_mod.py` + `blender_worker.py` + `hd2_base_ias_rig.py` 保留天际 `head` 刚性头饰权重（`EFR_Mask` 刚性件 `100% head`、管线平滑过渡 `head↔chest`，且 `_lock_garment_armpit_weights_to_skin` 跳过带 `head` 权重顶点），彻底消除转头时面罩下拉变形；4）`blender_worker.py` 保留宽松外衣/飘带/袖口原始余量（屏蔽向内收缩，外套中位间隙 `+9.4 mm`）并由 `hd2_base_ias_rig.py` + `ias_exporter.py` 按角色注入外套后摆/侧摆/前飘带/宽袖（9 链）与尾巴（4 节链）真 `.hd2phys` 物理；补齐单元测试至 29 项全通，重跑 `evilfall_re_b_milltina` 与 `dark_rebel_milltina` 全过五项交付门校验 |
| 2026-11-30 | `hd2_base_ias_rig.py`, `hd2_base_mod.py`, `tests\test_pipeline_regressions.py`, `docs\agent\constraints-and-protocols.md`, `docs\agent\status-and-handover.md` | 修复路线 B IAS 包在动态姿态下腋下与肩胸连接处破皮穿模：在 `hd2_base_ias_rig.py` 新增 `_synchronize_girdle_and_strip_sockets`（将基底网格残留的非解剖挂点 `support_mg` 改挂 `chest`、`attach_intelpad/attach_samplepouch` 改挂 `spine1`，并把女性窄肩枢轴内侧 `|x| < 0.212 m` 的 `l/r_shoulder` 跷跷板权重平滑收归 `chest` 同时锁死 `|x| = 0.220 m` 处臂躯接缝）与 `_lock_garment_armpit_weights_to_skin`（由 `hd2_base_mod.py` 传入 `base_skin_hexes` 先处理基底皮肤并建 `cKDTree`，再将上躯干/肩腋衣物沿法线内偏 `1.2 cm` 做 8-NN 高斯皮肤权重锁定）；IAS `Core.frame` 三姿态 Moller-Trumbore 仿真中跨胸持枪与高举过头穿模数由 `37/29` 降至 `0/0`，垂臂步态正背渲染破皮像素为 `0`，补齐第 26 项单元测试并重跑路线 B 基线 通过全部交付门校验 |
| 2026-11-29 | `ias_exporter.py`, `hd2_base_mod.py`, `tests\test_pipeline_regressions.py`, `docs\agent\constraints-and-protocols.md`, `docs\agent\status-and-handover.md` | 修复实机侧看/仰看（脚底移出视锥下沿或贴近镜头）导致头、躯干与外套消失的视锥剔除缺陷：新增 `stabilize_unit_lod_and_culling_bounds` 解析 Unit `0x30` 处的 `UnreversedLODGroupListData`，将全部 `BoundingVolume` 的 `bv_node_index` 由归零地板节点重挂至实时动画骨 `head`/`hips`、写入 `[-1.65, +1.65]^3`（`r = 2.86 m`）各向同性包围盒、把 `LODStep[0].max_screen_height` 抬升至 `10000.0` 并合并外扩 `MeshInfo.CullingBounds`，同步覆盖路线 A/B 的 IAS 与原生全部 68 个可见 Unit，补齐第 25 项回归测试并重跑双基线通过 |
| 2026-11-30 | `AGENTS.md`, `docs\agent\status-and-handover.md` | 将「交互式转制新服装 Mod 标准流程」（MO2 补丁优先覆盖、部件/配色/骨骼预检、单轮多选提问确认、精确 NIF 路径防子串碰撞、全量构建与五项交付门核验）固化写入 `AGENTS.md`，并完成 `EvilFall Re`（B 版）+ `Milltina Lune Eclipse` 全套验证构建 |
| 2026-11-29 | `configs\Milltina Lune Eclipse.xml`, `bodyslide.py`, `config.py`, `cli.py`, `wizard.py`, `tests\test_pipeline_regressions.py`, `README.md`, `docs\agent\status-and-handover.md` | 针对 Milltina Lune Eclipse 纯素体连通网格做双向表面最小二乘拟合，生成专属 3BA BodySlide 预设 `configs\Milltina Lune Eclipse.xml`（总轮廓 `p95` 由 `52.84 mm` 降至 `41.50 mm`，胸口 `p95` 由 `51.85 mm` 降至 `35.75 mm`，消除胸前紧身衣贴合撕裂）；扩展 `bodyslide.py` 自动扫描仓库 `configs\*.xml`，并将默认 `bodyslide_preset` 与路线 B 示例配置同步更新为 `"Milltina Lune Eclipse"` 后重跑基线验证通过 |
| 2026-11-29 | `config.py`, `pipeline.py`, `cli.py`, `tests\test_pipeline_regressions.py`, `README.md`, `docs\agent\status-and-handover.md` | 将 `dark_rebel_milltina` 构建所用的通用参数设为默认：`body.preset = "hd2_mod"`、`body.base_hd2_mod = "milltina lune eclipse 替换dp-8 换弹中_AR693388"`、`preview.width/height = 720`（结合已有默认 `Vanta Luxe`、体重 `"100"`、`DP-8`、`both` 及全套骨骼物理材质参数），同时确保显式指定或配置 `erin`/`3ba`/`none` 时自动清空默认 `base_hd2_mod` 不误触发路线 B |
| 2026-11-29 | `cli.py`, `wizard.py`, `config.py`, `mo2.py`, `selector.py`, `hd2_base_mod.py`, `tests\test_pipeline_regressions.py`, `README.md`, `docs\agent\status-and-handover.md` | 补齐全流程 CLI 选项与交互向导：新增 `wizard`/`interactive` 全 7 步向导、`select --full`、查询命令 `list-outfits` 与 `list-jslots`，并在 `build`/`init-config`/`inspect`/`select` 上开放全部步骤参数；`hd2_base_mod.py` 扩展支持 `-material`/`-materials`/`_material` 材质包识别与名称/子串显式指定；`config.py` 默认体重调整为 `"100"`；`mo2.py` 与 `selector.py` 新增天际 `.esp` `ARMA`/`TXST`（`MO3S`/`MO2S`）及子目录同 NIF 多贴图配色解析与混合贴图目录防误配过滤；补齐单元测试至 24 项全部通过 |
| 2026-11-29 | `skeleton.py`, `preview.py`, `hd2_base_ias_rig.py`, `hd2_base_mod.py`, `blender_worker.py`, `mo2.py`, `bodyslide.py`, `ias_exporter.py`, `pipeline.py`, `cli.py`, `materials.py`, `tests\*`, `README.md`, `docs\agent\*` | 全面巡检并修复多项缺陷：新增 `smooth_armpit_weight_cliffs` 彻底消除路线 A 外套腋下拉丝尖刺（`>8 cm` 三角面 `342 -> 0`）；将 `preview.py` 升级为逐像素向量化 Z-buffer 消除超 18 万面抽稀导致的蜂窝镂空伪影；激活路线 B `phys_skirt_l/r` 裙摆物理权重并向量化骨骼解码（`physics 16 -> 17`）；修复 `mo2.py`/`bodyslide.py` 中 `male\` 误滤 `female\` 路径及连续体重 NIF 查找、路线 B 多形状靴子统一贴地与相对路径 `unit show` 失败、`ias_exporter.py` 补全 `--manager-root`、`blender_worker.py` 多靴合并与 `foreach_set` 向量化写出；扩展 `inspect`/`init-config` 支持 `.jslot` 与 `hd2_mod` 并补建 `tests\` 21 项单元测试；重跑双基线全部通过校验 |
| 2026-11-29 | `AGENTS.md`, `README.md`, `pyproject.toml`, `docs/**` | 建立对标 `HD2ModManager` 的 `docs\agent\` 分层文档结构，将高频变动的现行状态与底层协议迁入 `docs\agent\`，清理旧根目录 `HANDOVER.md` |
| 2026-11-29 | `hd2_base_ias_rig.py`, `hd2_base_mod.py` | 为路线 B（现成 HD2 角色基底）接入跨全部视觉 Unit 零接缝误差的共享 $C^\infty$ 微分同胚女性骨骼、高跟踝枢轴抬升与胸臀发裙空间物理链，重跑路线 B 基线 通过 `Core.frame` 校验 |
| 2026-11-29 | `ias_rig.py`, `ias_exporter.py`, `pipeline.py`, `cli.py`, `config.py` | 实现路线 A 真天际女性自定义骨骼直通管线（窄肩 `0.371 m`、Twist 骨保留、3BA 胸臀弹簧链、188 字节球形碰撞体与 `Core.frame` 步态/持枪 IK 实时帧自检） |
| 2026-11-29 | `hd2_base_mod.py`, `blender_worker.py`, `third_party\hd2sdk_ce\**`, `cli.py` | 新增路线 B 无头 Blender 5.3 + `HD2SDK-CommunityEdition` 现成角色身体提取与天际服装拟合管线，支持 `list-hd2-mods` 及露趾高跟靴原生裸脚双铰链踮脚重摆 |
| 2026-11-29 | `ias_exporter.py` | 修复 `.hd2irpack.zip` 部署报错：`isolation_id` 改用 `blake2s` 12 字节摘要，隐藏 `sdk_point` 改用 `blake2b` 固定派生并归零为 `validated_point`，串联 `declared_assembly` 全链路自检 |
| 2026-11-29 | `jslot_head.py`, `materials.py`, `body_cull.py`, 成年比例 `.jslot` 预设 | 接入 `MuErinRace` 动态 3D 眼球睫毛重建、`SkinTone` 全身提亮曲线、成年鹅蛋脸比例预设与 `head_scale = 1.19` 含物理骨同步缩放 |
| 2026-11-28 | `skyrim_to_hd2\*.py` | 完成路线 A 初版纯 Python NIF → BodySlide `Vanta Luxe` → Source VPK → `vpk2patch` → 原生单组替换包与 IAS 双包基础导出、部件配色选择器 `select` 及 `Ramune` 肩臂对齐 |

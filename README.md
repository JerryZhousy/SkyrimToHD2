# SkyrimToHD2

把天际 SE（MO2 环境）的服装 Mod 转换成 Helldivers 2 可直接导入的成品 ZIP 包。工具支持两条素体与头模路线，并默认一次构建同时输出 IAS 自定义女性骨骼双包与不依赖 IAS 的原生骨架直装包。

## 两条素体路线

第一条是纯 Python 天际自建素体路线（`body.preset` 设为 `"erin"` 或 `"3ba"`，示例配置 `configs\example_erin.example.json`）。这条路线不依赖 Blender 或 Valve `studiomdl.exe`，直接从 MO2 虚拟文件系统读取天际服装、Erin 或 CBBE 3BA 素体（实时套用 BodySlide 身型预设，如 `Vanta Luxe`）以及 RaceMenu `.jslot` 捏脸预设（完整还原 `FRTRI003` `.tri` 滑条、雕刻顶点、`tintInfo` 妆容与 `MuErinRace` 动态 3D 眼球睫毛，也可改读 CharGen 导出的 `.nif`），完成颈环无缝焊接、贴图烘焙与模型打包。

第二条是现成 HD2 角色 Mod 基底路线（默认 `body.preset = "hd2_mod"`、`body.base_hd2_mod = "milltina lune eclipse 替换dp-8 换弹中_AR693388"`、默认 BodySlide 预设 `Milltina Lune Eclipse`，示例配置 `configs\example_hd2mod.example.json`）。这条路线调用本机无头 Blender 5.3 与仓库内置的 `third_party\hd2sdk_ce`（`HD2SDK-CommunityEdition` 无头加速版），从 `HD2ModManager\mods` 提取现成角色 Mod（例如 `milltina lune eclipse 替换dp-8 换弹中_AR693388` 或 `VRC Shinano`）的 LOD0 身体与骨架，原样保留基底角色的头模、发型、眼睛、皮肤着色器及关联 `-材质包` / `-material` 的 4K/8K 贴图；天际服装经连通前向运动学 DQS、高斯 RBF 姿态对齐、平滑笼式位移场与双向 `BVHTree` 法线防穿模推离拟合到基底身体上，再由 Blender `DATA_TRANSFER` 传递 4 骨蒙皮权重并写入基底护甲的空闲隐藏 Unit 槽位（自动覆盖 `Slim` 与 `Stocky` 体型）。遇到鱼嘴露趾或交叉绑带高跟靴（天际 37 号槽位）时不会裁删裸脚网格，而是提取靴内嵌的 `feetShape` 当作三维鞋楦，把基底角色自身的原生裸脚做踝部与跖趾双铰链踮脚重摆，仅对实心靴皮内侧向内收拢 `1.6 mm`，保留开口处裸露的原生脚趾与脚跟皮肤。

## 双轨骨架与体态机制

HD2 原版潜兵只有一套男体比例骨架，双肩关节跨度 `0.420 m`，单侧上臂加小臂长 `0.590 m`，双踝跨度 `0.382 m`，绑定站姿双脚外撇约 `7.1°`。常规 `vpk2patch` 迁移女体模型时，网格和关节都会被吸附到男潜兵坐标上，肩膀变宽、小臂拉长，站姿偏硬。

默认构建模式（`--mode both`）同时产出两套互不干扰的成品。在 IAS 输出轨（`rig.ias_custom_skeleton = true`）下，两条素体路线都会绕开男潜兵宽肩骨架的束缚，生成真正的女性比例 `.rigbin`（`HD2IRG1`）与 `.hd2phys`（`HD2PHY1`）：

天际自建素体路线由 `skyrim_to_hd2/ias_rig.py` 直接从 BodySlide 变形后的天际网格与 Erin / XPMSSE 女性骨骼生成 63 根目标骨与 4 槽 `k/2048` 蒙皮权重。以 路线 A 实测为例，肩关节跨度收回天际原生的 `0.371 m`，臂长保持 `0.556 m`；`NPC L/R UpperarmTwist1/2` 与 `ForearmTwist1/2` 直接映射到潜兵骨架的 `l/r_shoulder_twist` 与 `l/r_hand_twist`，持枪拧腕时小臂不会拧成麻花；`NPC L/R Breast`（含 `Breast01..03`）与 `NPC L/R Butt` 保留为软体弹簧链，并和发型、裙摆 SMP 物理骨一起附带头部、胸腔与大腿的 188 字节球形防穿模碰撞体。

HD2 角色基底路线由 `skyrim_to_hd2/hd2_base_ias_rig.py` 对基底头盔、身体、腿脚与全部天际服装 Unit 施加同一个 $C^\infty$ 光滑空间微分同胚形变场，所有相邻 Unit 边界接缝误差严格为零，紧身衣、短裙、腰带与外套之间的层间距原样保留。以 `dark_rebel_milltina` 实测为例，肩宽收至 `0.356 m`、臂长 `0.574 m`、双踝跨度由 `0.382 m` 内收至 `0.270 m`，细高跟鞋底垂直贴地且 `l/r_foot` 踝关节同步抬升至高跟真实枢轴，同时在胸、臀、后发/侧发与裙摆区域跨皮肤和衣物同步注入 28 个物理弹簧节点，避免跑动时肉衣不同步穿模。

关于动作与体态的技术边界：HD2 的角色动作由原版实体 `avatar_helldiver` 上的 31 层 Stingray 状态机（`bundles.29.nxa`）驱动，IAS 接管的模型副本强制关闭独立动画状态机，无法直接导入天际 `.hkx` 待机或走跑动画。本工具通过在绑定骨架预置腰椎微前凸挺胸、视线回平与大腿微内收站姿（`rig.ias_posture_strength`，可通过 `--ias-posture` 在 `0.0` 到 `1.5` 间调节），并在 `.rigbin` 写入女性标记 `profile_flags = 0x8` 激活 IAS 运行时的女性步态修正与双手持枪握把 IK，把 `boss` 锁定在原版世界锚点而将腰臀及高跟贴地抬升量写入 `hips` 局部矩阵，舰桥行走与局内持枪均可摆脱原版男兵端肩迈外八字的体态。

原生替换包（`*_native.zip`）保持原版男潜兵骨架重定向路径，自动把可见部位重绑到目标原版护甲真实 Unit ID 并隐藏多余的原版肩甲、胸甲层与挂袋，不装 IAS 也能单独拖进 `HD2ModManager` 使用。

## 环境依赖与快速安装

需要 Python 3.10+（推荐 Python 3.12+），安装依赖并可编辑安装本包：

```powershell
pip install -e .
```

外部工具与 Mod 路径通过根目录 `.env`（复制 `.env.example` 为 `.env`）或环境变量 `SKYRIM_TO_HD2_*` 配置，也可在项目 JSON/YAML 配置的 `paths` 段中覆盖：

| 组件 | 环境变量 | 用途 |
| --- | --- | --- |
| MO2 根目录 | `SKYRIM_TO_HD2_MO2_ROOT` | 解析当前选中 profile 的 `modlist.txt` 虚拟文件系统与 `overwrite` |
| HD2ModManager | `SKYRIM_TO_HD2_HD2_MANAGER_ROOT` | 调用 `bin\hd2mod.exe`、`third_party\hd2sdk\deps\texconv.exe` 与 `tools\hd2unit.py` |
| HD2 角色模组库 | `SKYRIM_TO_HD2_HD2_MODS_LIBRARY` | `hd2_mod` 路线扫描并提取现成角色 `-本体` 与 `-材质包` |
| Blender | `SKYRIM_TO_HD2_BLENDER_EXE` | 仅 `hd2_mod` 路线使用，无头加载仓库内置 `third_party\hd2sdk_ce` 提取身体与拟合服装 |
| Helldivers 2 数据目录 | `SKYRIM_TO_HD2_HD2_GAME_DATA` | 查询目标原版护甲归档内的全部 Unit ID 与资产闭包 |
| IAS 安装目录 | `SKYRIM_TO_HD2_IAS_ROOT` | 读取 `ArmorAssets.zip` 63 骨源表，并用原生 C++ DLL 与 `Generator.zip` 做离线装配和实时帧校验 |

## 常用命令

查询可用的 BodySlide 身型预设、IAS 支持的 89 套原版护甲代号、`HD2ModManager\mods` 现成角色基底、MO2 服装 Mod 及 `.jslot` 捏脸预设：

```powershell
python -m skyrim_to_hd2 list-presets --filter vanta
python -m skyrim_to_hd2 list-ias-armors --filter DP-8
python -m skyrim_to_hd2 list-hd2-mods --filter milltina
python -m skyrim_to_hd2 list-outfits --filter rebel
python -m skyrim_to_hd2 list-jslots --filter erin
```

交互式 7 步全流程向导，或使用 `select` 快速筛选服装部件与配色：

```powershell
# 全流程 7 步交互配置向导（也支持 `select --full` 或 `interactive`）
python -m skyrim_to_hd2 wizard -o configs\my_outfit.json

# 仅输出 JSON 清单（部件列表、同网格/同槽位冲突提示、同目录/子目录及 ESP ARMA/TXST 同 NIF 配色）
python -m skyrim_to_hd2 select `
  --outfit-mod "<PATH_TO_MO2>\mods\MyOutfitMod" `
  --list-only

# 交互式排除冲突部件并选择配色，保存配置后立即执行构建
python -m skyrim_to_hd2 select `
  --outfit-mod "<PATH_TO_MO2>\mods\MyOutfitMod" `
  --head-jslot "<PATH_TO_PRESET>\my_preset.jslot" `
  --output configs\my_outfit.json `
  --build

# 非交互式生成初始配置模板（支持 --body erin/3ba/hd2_mod），并用只读预检核查
python -m skyrim_to_hd2 init-config `
  -o configs\my_template.json `
  --name my_outfit `
  --outfit-mod "<PATH_TO_MO2>\mods\MyOutfitMod" `
  --head-jslot "<PATH_TO_PRESET>\my_preset.jslot" `
  --body erin
python -m skyrim_to_hd2 inspect -c configs\my_template.json
```

运行天际自建素体路线或现成 HD2 角色 Mod 基底路线构建（可参考 `configs\example_erin.example.json` 与 `configs\example_hd2mod.example.json`）：

```powershell
python -m skyrim_to_hd2 build -c configs\my_outfit.json

# 命令行覆盖配色、目标护甲、女性体态强度，或跨 .jslot 移植发型与更换瞳色贴图
python -m skyrim_to_hd2 build `
  -c configs\my_outfit.json `
  --ias-armor AC-1 `
  --color-variant BlackLatex `
  --ias-posture 1.2 `
  --hair-override-jslot "<PATH_TO_PRESET>\hair_preset.jslot" `
  --eye-texture "<PATH_TO_TEXTURE>\Blue.dds"

# 切换另一个现成 HD2 角色基底
python -m skyrim_to_hd2 build `
  -c configs\my_hd2mod_outfit.json `
  --base-hd2-mod "<HD2_MOD_NAME_OR_PATH>" `
  --name my_hd2mod_outfit `
  --out-dir out\my_hd2mod_outfit
```

按需控制输出范围或运行离线单元测试：

```powershell
# 仅产出 IAS 双包 / 仅产出原生包 / 关闭 IAS 自定义女性骨骼回退男潜兵比例对比
python -m skyrim_to_hd2 build -c configs\my_outfit.json --mode ias
python -m skyrim_to_hd2 build -c configs\my_outfit.json --mode native
python -m skyrim_to_hd2 build -c configs\my_outfit.json --no-ias-custom-skeleton

# 保留未打包目录到顶层排查 / 关闭物理骨弹簧链
python -m skyrim_to_hd2 build -c configs\my_outfit.json --keep-unpacked --no-jiggle

# 预检导入计划，或在确认关闭管理器与游戏后直接写库导入并加入当前配置
python -m skyrim_to_hd2 build -c configs\my_outfit.json --import-plan
python -m skyrim_to_hd2 build -c configs\my_outfit.json --import-apply --add-to-profile active

# 运行离线单元测试（验证二进制契约、MO2/BodySlide 解析、腋下权重平滑、微分同胚与预览渲染）
python -m unittest discover -s tests -v
```

## 关键配置项

完整示例可对照天际素体配置 `configs\example_erin.example.json` 与 HD2 基底配置 `configs\example_hd2mod.example.json`：

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `body.preset` | `"hd2_mod"` | 素体模式，可选 `"hd2_mod"`（默认）、`"erin"`、`"3ba"` 或 `"none"` |
| `body.base_hd2_mod` | `"milltina lune eclipse 替换dp-8 换弹中_AR693388"` | `hd2_mod` 路线默认基底角色 Mod（也可填 `HD2ModManager\mods` 下任意角色目录名、子串或补丁路径） |
| `body.base_hd2_material_mod` | `""` | 可选显式指定 `-材质包` / `-material` 路径或名称，留空时按角色家族前缀自动关联 |
| `body.surface_fit_strength` | `1.0` | `hd2_mod` 路线中 Blender 跨体型笼式拟合强度（`0.0` 到 `1.5`） |
| `body.clearance_mm` | `3.2` | `hd2_mod` 路线中衣物相对基底皮肤的最小防穿模法线间隙（毫米） |
| `body.bodyslide_preset` | `"Milltina Lune Eclipse"` | 实时变形所用的 BodySlide 预设名或 `.xml` 路径（内置针对 Milltina 拟合的 3BA 预设，填 `"none"` 关闭变形） |
| `body.weight` | `"100"` | 体型体重，支持 `"100"`（或 `"1"`，最大）、`"0"`（最小）或 `"0"`..`"100"` 连续插值 |
| `body.auto_hide_feet_for_boots` | `true` | 服装含 37 号靴子槽位时，天际路线自动跳过平脚并保留靴内弓脚 |
| `body.cull_hidden_triangles` | `false` | 默认关闭，避免带 `alpha_test` 的蕾丝衣或半指手套裁空底层皮肤 |
| `head.jslot` | `""` | RaceMenu `.jslot` 路径（仅天际路线），还原 `.tri` 滑条、雕刻、妆容与 Erin 3D 眼睫毛 |
| `head.hair_override_jslot` | `""` | 从另一份 `.jslot` 移植发型与发色到当前头模预设 |
| `head.eye_diffuse_override` | `""` | 覆盖眼球虹膜贴图 DDS 路径 |
| `head.chargen_nif` | `""` | `head.jslot` 为空时读取的 RaceMenu CharGen 导出整头 `.nif` |
| `head.head_scale` | `1.0` | 围绕 `NPC Head [Head]` 按蒙皮权重缩放头部及头部物理骨，颈底锁定 `1.0` 无缝焊接 |
| `outfit.mod_dir` | `""` | MO2 天际服装 Mod 目录路径 |
| `outfit.bodyslide_preset` | `""` | 留空时继承 `body.bodyslide_preset`，也可单独指定如 `"Vanta Luxe (Clothes)"` |
| `outfit.color_variant` | `""` | 服装全局配色名（如 `"BrownBlackRed"`），同步切换漫反射与配套法线贴图 |
| `outfit.texture_overrides` | `{}` | 按部件或网格名子串单独指定漫反射 DDS 路径或 ESP 同 NIF 变种（`esp:<ARMA_EDID>`） |
| `outfit.exclude_nifs` | `[]` | 排除同槽位冲突 NIF 子串（如 `["Dress Overlay_1"]`） |
| `outfit.toggleable_parts` | `[]` | 天际路线下导出为独立 VPK bodygroup 分组的部件名子串 |
| `rig.ias_custom_skeleton` | `true` | 为 IAS 双包启用自定义女性骨骼比例、体态与物理链升级 |
| `rig.ias_posture_strength` | `1.0` | 女性静息体态修正强度（`0.0` 到 `1.5`），控制挺胸塌腰与收腿幅度 |
| `rig.ias_preserve_twist_bones` | `true` | 天际路线将大臂与前臂 Twist 骨权重映射至 `l/r_shoulder_twist` 与 `l/r_hand_twist` |
| `rig.ias_breast_butt_physics` | `true` | 将胸臀区域导出为 `.hd2phys` 软体弹簧链 |
| `rig.ias_body_colliders` | `true` | 在 `.hd2phys` 中写入带静息间隙保护的头、胸、大腿球形碰撞体 |
| `rig.export_jigglebones` | `true` | 导出物理弹簧骨（控制 Source `STUDIO_PROC_JIGGLE` 与 IAS `.hd2phys`） |
| `materials.max_texture_size` | `2048` | 天际贴图转 VTF 的最大边长上限（2 的幂） |
| `materials.convert_msn_to_tsn` | `true` | 写实头模将 `_msn.dds` 逆投射为高通切线空间法线（Erin 动漫头模自动跳过） |
| `hd2.output_mode` | `"both"` | `"both"` 同时产出两套包，`"ias"` 仅产出 IAS 双包，`"native"` 仅产出原生包 |
| `hd2.ias_armor` | `"DP-8"` | 目标替换原版护甲代号（`hd2_mod` 路线若检测到基底原护甲代号会自动对齐） |

## 输出产物与安装

中间 VPK、Blender 临时交换文件、贴图缓存与解包目录统一收进 `out\<name>\_work\`，顶层目录只保留成品包、多视角预览图与构建报告：

| 文件 | 用途 |
| --- | --- |
| `<name>_<护甲>_patch.zip` | IAS 模型与材质补丁包，拖进 `HD2ModManager` 导入并部署 |
| `<name>_<护甲>.hd2irpack.zip` | IAS 独立女性骨骼与物理伴随包，拖进 `HD2IntegratedArmorSystem` 导入并部署 |
| `<name>_<护甲>_native.zip` | 原生骨架直装替换包，不装 IAS 时单独导入 `HD2ModManager` 使用 |
| `<name>_preview_ias.png` | 从 IAS 成品 `.patch_0` 回读渲染的四视角自定义女性骨骼与体态预览图 |
| `<name>_preview_hd2.png` | 原生骨架重定向或 Blender 合并后的四视角预览图 |
| `<name>_preview_source.png` | 构建前段预览图（天际路线为六视角 T-pose 含脸手特写，HD2 基底路线为拟合对比图） |
| `build_report.json` | 完整构建报告，记录变形滑条、骨骼跨度、IAS C++ DLL 实时帧与伴随装配校验结果 |

安装 IAS 双包时，先将 `<name>_<护甲>_patch.zip` 导入 `HD2ModManager` 并启用部署，再将 `<name>_<护甲>.hd2irpack.zip` 拖入 `HD2IntegratedArmorSystem` 启用并执行运行时资源生成，进游戏穿戴对应护甲及配套头盔（默认 `DP-8`）即可。注意不要把同一护甲槽位的 `*_native.zip` 与 IAS 双包同时启用；每次重新构建后由于归档内的发布 Unit ID 与隔离清单同步更新，请成对移除旧版补丁包与旧版 `.hd2irpack.zip` 后再重新导入部署。

面向开发者的模块拓扑、当前成品基线、二进制协议契约与历史排障归档统一维护在 `docs\agent\README.md`。

## 开源协议与第三方致谢

本项目主仓库采用 **GNU General Public License v3.0 (GPL-3.0)** 开源协议，详见 [`LICENSE`](LICENSE)。第三方组件与外部工具的来源及许可说明见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

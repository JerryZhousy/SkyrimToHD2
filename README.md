# SkyrimToHD2

将 **VRChat 角色/服装** 或 **天际 SE（MO2 环境）服装 Mod** 自动转换为 Helldivers 2 可直接导入的成品 ZIP 包。默认一次构建同时输出 **IAS 2.0 自定义女性骨骼单包**（`*_ias2.zip`，自动兼容或按需保留 1.x 双包 `*_patch.zip` + `*.hd2irpack.zip`）与不依赖 IAS 的 **原生骨架直装包**（`*_native.zip`）。

---

## 重要声明（使用必读）

> [!IMPORTANT]
> **成品发布必须署名**：使用本工具生成的任何 Mod 成品（包括但不限于 `*_ias2.zip`、`*_patch.zip`、`*.hd2irpack.zip`、`*_native.zip` 及基于其二次修改的衍生发布包），在 Nexus Mods、AyakaMods、Discord、贴吧、群组或任何平台公开发布时，**必须明确声明本成品使用 `SkyrimToHD2` 生成**，并附带本仓库地址：`https://github.com/JerryZhousy/SkyrimToHD2`。

> [!CAUTION]
> **免责声明与原作者授权要求（Disclaimer & Original Author Permissions）**：
> - **首次使用确认**：本工具本身不含任何模型或贴图，强依赖其他作者制作的 Mod 与资产才能完成转换；为尊重原作者劳动成果并避免版权与授权纠纷，CLI 与 GUI 在**首次**产出 Mod 文件前会弹出/打印本声明并要求手动确认一次。确认状态保存在本机用户目录（Windows：`%LOCALAPPDATA%\SkyrimToHD2\disclaimer_accepted.json`；Linux：`~/.config/skyrim-to-hd2/disclaimer_accepted.json`），后续运行不再重复提示（若声明版本更新则会重新提示；GUI 顶部也保留「免责声明」按钮供随时查阅）。
> - **使用他人资产前必须征得同意**：本工具仅提供本地格式转换与骨骼/材质适配技术能力，**不授予任何第三方资源的转换或再分发许可**。若您使用他人制作的天际 SE 服装 Mod、HD2 角色 Mod、VRChat 模型/服装、贴图或预设来制作 Mod（尤其是公开发布、分享或二改上传时），**必须事先查阅原协议并征得原作者明确同意**，同时按原作者要求署名。
> - **禁止未经授权的搬运与侵权分发**：严禁利用本工具对未获授权的付费、私密或禁止移植/禁止再分发的资源进行转制与公开发布。任何因未经授权使用、侵权、违反原 Mod 许可协议或违反平台规则所引发的纠纷、下架、封号或法律责任，**均由使用者本人自行承担，与 `SkyrimToHD2` 工具作者及贡献者无关**。
> - **不含游戏与 Mod 资产**：本仓库及发布包不包含任何 Helldivers 2、Skyrim SE、VRChat 或第三方 Mod 的模型、贴图或其他版权资源；所有输入素材均需由使用者自行合法获取。
> - **反作弊与使用风险**：Helldivers 2 为包含反作弊机制的多人游戏。尽管客户端外观 Mod 在社区广泛使用，但使用任何 Mod 或第三方工具的风险（包括但不限于崩溃、存档异常或账号处罚）均由使用者自行承担。

> [!NOTE]
> **两条现行路线说明**：
> - **路线 1 — VRChat（`vrc_ias_pack` / `vrc_fbx`）**：以 VRChat FBX 角色/服装为源，支持 `hd2mod ias pack source` 打包成体后接路线 2 拟合天际服装（`vrc_ias_pack`），或直接转换 VRC 角色与 lilToon 服装（`vrc_fbx`）。
> - **路线 2 — HD2 Mod 素体（`hd2_mod`，默认）**：以现成 HD2 角色 Mod 为基底，用无头 Blender + `third_party/hd2sdk_ce` 拟合天际服装，**目前最稳定推荐**。
> - 原先的纯 Python 天际自建素体/捏脸路线（`erin` / `3ba`）已移除。

> [!NOTE]
> **AI 生成声明（AI-Generated Content Disclosure）**：本项目主体代码、脚本、逆向文档与自动化测试均由作者主导需求、审阅与实机验证，并主要借助生成式 AI 编程代理（LLM）编写生成。工具本身不包含任何 AI 生成的模型、贴图、语音或受版权保护的游戏资产。在 Nexus Mods / AyakaMods 等平台发布时已按平台规范标注为 `AI-Generated Content`。

---

## 素体路线总览

| 路线 (`body.preset`) | 当前状态 | 依赖工具 | 原理与特点 |
| --- | --- | --- | --- |
| **路线 1A：`vrc_ias_pack`** | **正式化** | 无头 Blender + `hd2mod ias pack` + `third_party/hd2sdk_ce` | 从 VRChat FBX/归档打包生成可复用 HD2 角色素体（支持 `vrc_base_only` 建库与 shape key 烘焙），再交由路线 2 后端拟合天际服装。 |
| **路线 1B：`vrc_fbx`** | **实验轨** | 无头 Blender + `third_party/hd2sdk_ce` | VRChat FBX 角色直出，支持 VRC 服装归档（`vrc_outfit_fbx`）与 Unity **lilToon** 原生着色器移植。 |
| **路线 2：`hd2_mod`**（默认） | **稳定推荐** | 无头 Blender + 内置 `third_party/hd2sdk_ce` | 从 `HD2ModManager\mods` 提取现成角色 Mod 的 LOD0 身体与骨架，完整保留基底头模、发型、眼睛、皮肤着色器与关联 `-材质包` 贴图；天际服装经 DQS、RBF 姿态对齐、平滑笼式拟合与 `BVHTree` 防穿模推离贴合到基底身体，高跟靴自动以靴内 `feetShape` 为鞋楦重摆基底裸脚而不裁删脚部；并通过 $C^\infty$ 空间微分同胚场为全部 Unit 同步生成零接缝 IAS 女性骨架与物理链。 |

### 双轨输出机制（`--mode both`）

- **IAS 2.0 单包（`*_ias2.zip`）**：绕开 HD2 原版男兵宽肩外八字骨架（肩宽 `0.420 m`、双踝 `0.382 m`），生成真女性比例 `.rigbin`（`HD2IRG1`、`profile_flags = 0x8`）与软体物理 `.hd2phys`（`HD2PHY1`，含胸/臀/发丝/裙摆弹簧链及球形碰撞体），把 `boss` 锁定原版锚点而将体态与高跟贴地抬升写入 `hips`，再经 `hd2mod ias convert2` 编译为单个可直接导入 `HD2ModManager` 的 IAS 2.0 成品包（含 F4 幻化外观入口、差分开关、封面图与预览宿主；如使用 IAS 1.x 可通过 `--ias-format v1` 或 `both` 输出传统双包 `*_patch.zip` + `*.hd2irpack.zip`）。
- **原生直装包（`*_native.zip`）**：沿用原版男兵骨架重定向路径，自动替换目标护甲 Unit 并隐藏多余原版护甲层，无需安装 IAS 即可单独导入 `HD2ModManager` 使用。

---

## 进阶用法：交给本地 AI Agent 一条龙制作

如果你平时使用支持终端执行与看图的本地 AI 编程 Agent（如 Claude Code、Codex、Antigravity 等），完全可以直接把本工具目录（发布包与仓库均已内置 [AGENTS.md](AGENTS.md) 与活跃的 `docs/agent/` 工作流文档，含 [interactive-outfit-workflow.md](docs/agent/interactive-outfit-workflow.md)）连同你已获授权的本地 Mod / 资产路径交给 AI，让它代跑全流程：检查环境 → 扫描部件与配色 → 构建（含 `--preview-diagnostics fit normals` 诊断图）→ **看图排查穿模、翻面与贴图异常** → 自动调参重跑 → 最后把预览图和成品 Mod ZIP 一起交给你。

可直接复制发给本地 Agent 的参考提示词：

```text
请帮我使用当前目录下的 SkyrimToHD2 工具把本地资产转为 Helldivers 2 Mod：
- 路线：<路线 2 hd2_mod 或 路线 1 vrc_ias_pack / vrc_fbx>
- 基底角色/模型：<你的本地 HD2 基底 Mod 名称或 VRC FBX/压缩包路径>
- 服装 Mod 路径：<你的天际 MO2 服装 Mod 或 VRC 服装路径>
- 目标护甲：<如 UF-16 / DP-8 / O-3>

我已确认相关资产拥有原作者授权，并同意工具免责声明（构建时可加 --accept-disclaimer）。
请按以下流程执行：
1. 先只读检查环境、`.env`、部件、配色与冲突并向我简要汇报确认方案；
2. 启用多视角预览与诊断图（--preview-diagnostics fit normals）执行构建；
3. 亲自查看生成的 *_preview_*.png、*_diag_fit.png（红=穿模）和 *_diag_normals.png（品红=翻面），发现穿模、悬空、脚部/肩部畸变或贴图异常时自动调整参数（如 clearance_mm、surface_fit_strength、exclude_nifs、material_presets）并重跑，直到视觉检查干净且 build_report.json 无异常 warning；
4. 完成后给我展示最终多视角预览图，并列出生成的成品 ZIP 路径、导入校验结果与改动说明。
```

---

## 环境依赖与快速安装

> **平台分包**：**Windows** 包发布在 Nexus Mods / AyakaMods 与 GitHub Releases（`SkyrimToHD2-v*-windows.zip`，仅含 Windows `lz4` `.pyd`）；**Linux** 用户请前往 [GitHub Releases](https://github.com/JerryZhousy/SkyrimToHD2/releases) 下载 `SkyrimToHD2-v*-linux.tar.gz`（含 Linux `.so` 与 `setup.sh` / `run_gui.sh`）。

需要 **Python 3.10+**（推荐 3.12+），安装依赖：

```powershell
pip install -e .
# 可选：安装内存 DDS 解码与 BSA/ESP 加速包（imagecodecs + bethkit）
pip install -e ".[fast]"
```

### 外部工具与路径配置

复制 `.env.example` 为 `.env` 并填写本机路径（也可通过系统环境变量 `SKYRIM_TO_HD2_*` 或项目配置文件的 `paths` 段覆盖）：

| 组件 | 环境变量 | 用途 |
| --- | --- | --- |
| MO2 根目录 | `SKYRIM_TO_HD2_MO2_ROOT` | 读取当前 profile 的 `modlist.txt` 虚拟文件系统与 `overwrite` |
| HD2ModManager | `SKYRIM_TO_HD2_HD2_MANAGER_ROOT` | 调用 `bin\hd2mod.exe` 与 `texconv.exe` |
| HD2 角色模组库 | `SKYRIM_TO_HD2_HD2_MODS_LIBRARY` | `hd2_mod` 路线扫描现成角色 `-本体` 与 `-材质包` |
| Blender | `SKYRIM_TO_HD2_BLENDER_EXE` | `hd2_mod` 路线无头运行 `blender_worker.py` + `third_party\hd2sdk_ce` |
| Helldivers 2 数据目录 | `SKYRIM_TO_HD2_HD2_GAME_DATA` | 查询目标原版护甲归档 Unit ID 与资产闭包 |
| IAS 安装目录 | `SKYRIM_TO_HD2_IAS_ROOT` | 读取 IAS 2.0 `app\Assets\Patch\Worker.zip`（或 1.x `ArmorAssets.zip`）护甲目录与骨表，并调用 `hd2mod ias convert2 / inspect2` |

---

## 快速上手

### 0. 图形界面（GUI，零额外依赖）

```powershell
python -m skyrim_to_hd2 gui
# 或直接载入指定配置
python -m skyrim_to_hd2 gui -c configs\my_outfit.json
```

基于标准库 `tkinter`，支持可视化选择路线 1 / 路线 2、快速切换 `configs/*.json`、异步扫描本地 Mod/预设/护甲、弹窗可视化选择部件与配色（自动规避 `exclude_nifs` 子串冲突）、预览材质推荐、配置校验、`doctor` 环境自检、诊断图开关、预览图一键打开与着色日志（带清空/复制）；首次点击「开始构建」或「刷新半透前提包」时会先校验配置，再弹出模态免责声明窗口确认一次（确认状态写入本机用户目录，后续不再重复弹窗，亦可点击顶部「免责声明」随时查阅）。

### 1. 查询可用资源

```powershell
# 所有 list-* 查询命令均支持 --json 供脚本或本地 AI Agent 读取
python -m skyrim_to_hd2 list-presets --filter curvy
python -m skyrim_to_hd2 list-ias-armors --filter UF-16
python -m skyrim_to_hd2 list-hd2-mods --filter <keyword>
python -m skyrim_to_hd2 list-outfits --filter <keyword>
python -m skyrim_to_hd2 list-vrc-meshes "<PATH_TO_VRC_AVATAR.zip>"
python -m skyrim_to_hd2 list-material-presets
python -m skyrim_to_hd2 list-material-profiles
```

### 2. 生成配置（交互向导 / 部件筛选）

```powershell
# 6 步交互式配置向导
python -m skyrim_to_hd2 wizard -o configs\my_outfit.json

# 仅列出服装部件、同槽位冲突及同 NIF 配色（同目录贴图 / ESP ARMA/TXST）
python -m skyrim_to_hd2 select --outfit-mod "<PATH_TO_MO2>\mods\MyOutfitMod" --list-only

# 交互式筛选部件与配色，保存配置并直接构建
python -m skyrim_to_hd2 select `
  --outfit-mod "<PATH_TO_MO2>\mods\MyOutfitMod" `
  --output configs\my_outfit.json `
  --build

# 非交互式生成模板、校验配置并做只读预检
python -m skyrim_to_hd2 init-config `
  -o configs\my_template.json `
  --name my_outfit `
  --outfit-mod "<PATH_TO_MO2>\mods\MyOutfitMod" `
  --body hd2_mod
python -m skyrim_to_hd2 validate -c configs\my_template.json
python -m skyrim_to_hd2 inspect -c configs\my_template.json
```

### 3. 构建成品

可参考模板 [configs/example_hd2mod.example.json](configs/example_hd2mod.example.json)（路线 2 主力）或 `configs/example_vrc_*.example.json`（路线 1 VRChat）：

```powershell
# 标准构建（同时产出 IAS 2.0 单包与原生直装包；首次执行时会打印免责声明并要求输入 YES 或 同意，确认后本地记住）
python -m skyrim_to_hd2 build -c configs\my_outfit.json

# 非交互/脚本首次调用时可附加 --accept-disclaimer 确认并记录状态
python -m skyrim_to_hd2 build -c configs\my_outfit.json --accept-disclaimer

# 切换基底角色 / 目标护甲 / 配色 / 女性体态强度
python -m skyrim_to_hd2 build `
  -c configs\my_outfit.json `
  --base-hd2-mod "<HD2_MOD_NAME_OR_PATH>" `
  --ias-armor AC-1 `
  --color-variant BlackLatex `
  --ias-posture 1.2

# 按需控制输出范围与 IAS 格式
python -m skyrim_to_hd2 build -c configs\my_outfit.json --mode ias
python -m skyrim_to_hd2 build -c configs\my_outfit.json --mode native
python -m skyrim_to_hd2 build -c configs\my_outfit.json --ias-format both --author "YourName"
python -m skyrim_to_hd2 build -c configs\my_outfit.json --keep-unpacked --no-jiggle
python -m skyrim_to_hd2 build -c configs\my_outfit.json --no-breast-physics --import-target ias2

# 材质多样性：按需套用内置服装材质升级方案（完整列表见 list-material-profiles）
python -m skyrim_to_hd2 build -c configs\my_outfit.json --material-profile <profile_name>

# 材质顾问：只读扫描本地配置的真实 MO2 NIF 部件并预览升级表，确认后加 --write 写入本地配置
python -m skyrim_to_hd2 recommend-materials -c configs\my_outfit.json
python -m skyrim_to_hd2 recommend-materials -c configs\my_outfit.json --profile <profile_name> --write

# 按部件手工覆盖单个材质预设或开启自动推断
python -m skyrim_to_hd2 build -c configs\my_outfit.json `
  --material-preset Stocking=stocking `
  --material-preset Jacket=iridescent_pvc `
  --material-preset Belt=leather `
  --auto-material-presets

# 离线单元测试
python -m unittest discover -s tests -v
```

#### 游戏大版本更新后单独刷新半透明前提包

`*_prereq_ee6b1ba7e22d71ed.zip` 会整体替换游戏的 `render_config`（`0xee6b1ba7e22d71ed`），因此每次 Helldivers 2 大更新后都必须按新原版重建，否则旧包会把新版本新增的 UI/粒子渲染通道全部抹掉（例如 2026-12-08 更新后表现为 UI 放大 400%）。无需重跑整套构建，直接刷新前提包即可（会自动重新提取当前 `render_config` 并校验原版通道一个不丢）：

```powershell
python -m skyrim_to_hd2 refresh-prereq -c configs\my_outfit.json
```

刷新后把新 ZIP 覆盖导入 HD2ModManager（同名 `[Prereq] SkyrimToHD2 Semi-Transparent Latex Renderer` 会自动替换旧节点），游戏内才会恢复正确的半透明排序。

#### 游戏更新后检查 / 修复动作 Mod

`animation` 资源只按骨骼索引寻址、不存骨骼名，游戏一改骨架布局，所有旧动作 Mod 都会驱动到错误的骨头（表现为姿势错乱、身体与护甲「大小不一」）。2026-12-08 更新把玩家骨架从 90 骨改成 91 骨并重排了大部分索引，可用下面两条命令体检并按映射重写：

```powershell
# 全库体检：列出骨骼数与当前骨架不符的动作 Mod（自带骨架的自定义角色 Mod 会自动排除）
python -m skyrim_to_hd2 scan-anim-mods

# 按映射重写某个 Mod 的 patch_0（输出到新目录，不动原文件）
python -m skyrim_to_hd2 repair-anim-patch `
  --patch "<MOD_DIR>\9ba626afa44a3aa3.patch_0" `
  --mapping skyrim_to_hd2\data\bone_map_hd2_90_to_91_20261208.json `
  --output out\anim_repair\<name> `
  --game-data "<HD2_GAME_DATA>" --hd2mod-exe "<HD2_MOD_MANAGER>\bin\hd2mod.exe"
```

映射文件里的 `confidence` 标注了每根骨的依据（`anchor` / `offset-unique` / `offset-tie`）；`offset-tie`（手指节、披风等静止偏移完全相同的骨）只能按索引邻近度推断，换用后请在游戏内确认手型与布料。

---

## 核心配置项速查

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `body.preset` | `"hd2_mod"` | 转换路线：路线 1 `"vrc_ias_pack"` / `"vrc_fbx"`，路线 2 `"hd2_mod"`（默认） |
| `body.base_hd2_mod` | `""` | 路线 2 基底角色 Mod 名称、子串或目录路径（必填，可用 `list-hd2-mods` 查询） |
| `body.base_hd2_material_mod` | `""` | 显式指定 `-材质包` / `-material` 目录，留空自动按家族前缀匹配 |
| `body.surface_fit_strength` | `1.0` | Blender 跨体型笼式拟合强度（`0.0` ~ `1.5`） |
| `body.clearance_mm` | `3.2` | 衣物相对基底皮肤的最小防穿模法线间隙（mm） |
| `body.bodyslide_preset` | `"Default Curvy 3BA"` | BodySlide 预设名或 `.xml` 路径（`"none"` 关闭变形） |
| `body.weight` | `"100"` | 体重（`"100"` / `"0"` 或 `"0"`..`"100"` 连续插值） |
| `body.cull_hidden_triangles` | `false` | 默认关闭，避免 `alpha_test` 蕾丝/半指手套裁空底层皮肤 |
| `outfit.mod_dir` | `""` | MO2 天际服装 Mod 目录路径 |
| `outfit.color_variant` | `""` | 全局配色名（同步切换漫反射与配套法线贴图） |
| `outfit.texture_overrides` | `{}` | 按部件/网格指定 DDS 路径或 ESP 同 NIF 变种（`esp:<ARMA_EDID>`） |
| `outfit.include_nifs` / `exclude_nifs` | `[]` | 显式包含或排除冲突 NIF（推荐用精确路径避免子串误匹配） |
| `rig.ias_custom_skeleton` | `true` | 为 IAS 双包启用自定义女性骨骼与体态 |
| `rig.ias_posture_strength` | `1.0` | 女性静息体态修正强度（`0.0` ~ `1.5`） |
| `rig.ias_breast_butt_physics` | `true` | 导出胸臀区域 `.hd2phys` 软体弹簧链 |
| `rig.ias_breast_physics` | `true` | 是否启用胸部弹簧链（设为 `false` 可仅保留臀部物理、彻底关闭乳摇） |
| `rig.breast_physics_stiffness` | `14.0` | 乳摇链弹簧刚度（仅 `phys_breast_*`；发丝/裙摆仍走 `jiggle_stiffness`） |
| `rig.breast_physics_damping` | `0.48` | 乳摇链阻尼（`0.48` 区分慢走与冲刺且急停 2~3 次软弹收住） |
| `rig.breast_physics_gravity` | `-0.45` | 乳摇链重力（链空间 Z 分量，仅作轻微自然垂感以免拖垮预塑胸型） |
| `rig.breast_physics_limit_deg` | `10.0` | 胸链根关节锥角半角（°），直接决定最大摆幅 |
| `rig.breast_physics_radius` | `0.035` | 胸链各关节自碰撞球半径（m） |
| `rig.breast_physics_weight` | `0.90` | 每顶点最多从 `chest`/`spine2` 抢走的权重比例（越大胸面跟随越彻底） |
| `rig.ias_body_colliders` | `true` | 写入头、胸、大腿球形防穿模碰撞体 |
| `rig.breast_attach_out_deg` | `0.0` | 刚性胸饰（乳头玩具/罩杯）静息朝向：相对乳尖法线向外张开的角度；`0` 表示贴着乳尖法线朝前 |
| `rig.breast_attach_down_deg` | `0.0` | 刚性胸饰向下低垂的角度（与上一项叠加） |
| `rig.breast_attach_protrusion_mm` | `8.0` | 刚性胸饰贴合面相对乳房皮肤的前凸距离（mm）；胸饰较长/被乳肉埋住时调大即可露出杯体 |
| `materials.native_translucent_latex` | `true` | 自动将连续 `alpha_blend` 半透服装/乳胶编译为原生 DXBC 预乘 Alpha 着色器（含 Fresnel 轮廓实化与清漆高光）；加 `--no-native-latex` 可退回旧 WBOIT |
| `materials.latex_shapes` | `[]` | 显式强制走 `native_latex` 的部件/材质名子串（可用 `--latex-shapes Suit Stockings`）；配合 `latex_base_alpha_scale` / `latex_edge_alpha` 调透光度 |
| `materials.material_profile` | `""` | 内置整套服装材质升级方案（见 `list-material-profiles`；可用 `--material-profile` 临时切换，默认留空不改动旧基线） |
| `materials.zero_prereq_presets` | `false` | 强制材质预设保持零前置包（将任何半透预设自动降级为不透明等价 PBR，绝不生成 `prereq_ee6b1ba7e22d71ed.zip`） |
| `materials.auto_material_presets` | `false` | 开启后按天际 NIF 着色器标志、高光遮罩与部件名自动匹配 20 种内置材质预设（皮肤/头/发自动跳过，可用 `--auto-material-presets`） |
| `materials.material_presets` | `{}` | 按部件/网格子串（或 `*`）显式指定材质预设（优先级高于 `material_profile` 与自动推断，可用 `--material-preset PART=PRESET`），完整列表见 `list-material-presets` |
| `materials.material_preset_params` | `{}` | 按部件或预设名微调单个材质预设的物理/着色参数（覆盖 `material_profile` 默认参数，如 `iridescence_strength`、`velvet_scatter`、`roughness`、`clearcoat_intensity`） |
| `materials.emissive_anim_mode` | `"pulse_wave"` | 自发光 GPU 动画模式：`none` / `pulse` / `wave` / `pulse_wave` / `scanline` / `flicker` / `rainbow`（三通道幻彩流光） |
| `hd2.output_mode` | `"both"` | `"both"` / `"ias"` / `"native"` |
| `hd2.ias_format` | `"auto"` | IAS 输出格式：`"auto"`（检测到 IAS 2.0 时产出 `*_ias2.zip`，否则回退 1.x 双包）、`"v2"`、`"v1"`、`"both"` |
| `hd2.author` | `"SkyrimToHD2"` | 写入 IAS 2.0 `mod_info.json` 与 F4 外观面板的作者署名（`--author`） |
| `hd2.ias_armor` | `"DP-8"` | 目标替换原版护甲代号（`hd2_mod` 路线会自动对齐基底原护甲） |
| `hd2.extra_native_armors` | `[]` | 额外目标护甲代号列表（如 `["O-3"]`，CLI `--extra-native-armors O-3 DS-191`）：把这些护甲的替换 Unit 与隐藏层并入**同一个** `*_native.zip` 的单组 `9ba626afa44a3aa3.patch_0`，共用一份材质/贴图；IAS 轨与命名仍以 `hd2.ias_armor` 为主护甲（产物名 `<name>_<主护甲>_<额外护甲>_native.zip`）。仅支持跨护甲路线 B |
| `outfit.toggleable_parts` | `[]` | 局内可脱穿部件名子串（如 `["jacket","dress"]`）：IAS 伴随包会额外生成 `hd2free_*.difference.ini`，在 IAS 面板出现「开启/关闭」开关 |
| `preview.diagnostics` | `[]` | 额外诊断预览图：`"fit"`（服装/皮肤贴合距离热力图，红=穿模）、`"normals"`（法线绕序检查，品红=翻面） |
| `hd2.package_compression` | `"off"` | 构建后重压成品包：`"off"` / `"zip9"`（原地 zlib 9，同 ZIP 容器）/ `"lzma2"`（另出 `*.7z`）/ `"both"`，详见「产物压缩」 |
| `hd2.package_compression_level` | `9` | `zip9` 的 zlib 等级 |
| `hd2.package_compression_7z_level` | `5` | `.7z` 的 LZMA2 `-mx`（`3` 更快、`9` 最小；实测曲线见「产物压缩」） |
| `hd2.package_compression_7z_dict` | `"8m"` | `.7z` 的 LZMA2 字典大小（`8m` / `16m` / `32m`） |
| `hd2.package_compression_keep_zip` | `true` | `lzma2`/`both` 时保留 `.zip`（自动入库必须有 `.zip`，此时强制保留） |

> [!NOTE]
> IAS 的 `free_part` 以槽位（`Torso`/`Hips`/`LeftArm`…）为键，且同一部件的每个选项必须为全部 Unit 提供互不相同的目标 profile，因此**同一槽位只能有一个双态开关**：落在同一槽位的多个 `toggleable_parts` 令牌会被合并（如 `jacket` + `dress` 都属 `Torso` 时合成一个开关）。

---

## 输出产物与游戏内安装

中间缓存与解包文件统一收在 `out\<name>\_work\`，顶层目录只保留成品包、多视角预览图与构建报告：

| 文件 | 用途 |
| --- | --- |
| `<name>_<护甲>_ias2.zip` | IAS 2.0 单包成品（默认生成） → 直接导入 `HD2ModManager` 并配合 IAS 2.0 引导包启用 |
| `<name>_<护甲>_patch.zip` / `<name>_<护甲>.hd2irpack.zip` | 1.x 格式中间包/兼容双包（`ias_format="auto"`/`"v2"` 时收拢在 `_work\`，`v1`/`both` 时输出到顶层） |
| `<name>_<护甲>_native.zip` | 原生骨架直装包 → 未装 IAS 时单独导入 `HD2ModManager` 使用 |
| `<name>_prereq_ee6b1ba7e22d71ed.zip` | 半透明渲染前提包（仅当含 `native_latex` 半透乳胶材质时生成）→ 随 Mod 一并导入 `HD2ModManager` 并启用（多个含半透服装只需启用一份） |
| `<name>_preview_*.png` | 源模型、重定向后及 IAS `.patch_0` 回读的多视角预览图 |
| `<name>_diag_fit.png` / `<name>_diag_normals.png` | 可选诊断图（`--preview-diagnostics fit normals`）：贴合距离热力图与法线绕序检查 |
| `build_report.json` | 完整构建报告（滑条、骨骼跨度、IAS 2.0 `convert2`/`inspect2`/`import inspect` 与可选 C++ DLL 校验结果） |

### 构建后入库（HD2ModManager）

构建完直接入库，不要手工拷贝目录。产物去向固定为：

| 产物 | 导入目标 | 何时需要 |
| --- | --- | --- |
| `<name>_<护甲>_ias2.zip` | HD2ModManager | IAS 2.0 必需（单包内含模型、Lua 入口、骨骼物理与封面，需同时启用 IAS 2.0 引导包） |
| `<name>_<护甲>_native.zip` | HD2ModManager | 未装 IAS 的原生替换方案 |
| `<name>_prereq_ee6b1ba7e22d71ed.zip` | HD2ModManager | 含半透乳胶时必需，多个半透服装共用一份 |
| `<name>_<护甲>_patch.zip` + `*.hd2irpack.zip` | HD2ModManager + IAS 1.x 库 | 仅使用旧版 IAS 1.x（`--ias-format v1`）时需要 |

同一护甲槽位不要同时启用 `*_native.zip` 与 IAS 包。

#### 更新已存在的同名 Mod

**管理器不会按 Guid 去重。** `hd2mod import apply` 每次都新增一个库节点（节点 id 是新生成的随机 UUID），同名目录已存在时只会加 `_2` 后缀，所以在库里会看到两份。真正「更新进去」= **先删旧节点再导入**，工具已默认这么做：

- `hd2.import_replace = true`（默认）：导入前先读包内 `manifest.json` 的 `Name`，把库里显示名完全相同的 Mod 走 `hd2mod mod delete plan/validate/apply` 删掉，再导入新包。目录名保持不变，库里始终只有一份。
- 设成 `false` 就退化成纯新增，重建一次多一个 `_2` 副本，仅供对比调试。

身份对照（便于排查）：

| 位置 | 身份 | 是否稳定 |
| --- | --- | --- |
| `manifest.json` 的 `Guid` | `uuid5("skyrim2hd2." + "<name>.<护甲>.<角色>")` | 同配置重建不变 |
| HD2ModManager 库节点 id | 每次导入随机生成 | **不稳定，不能用来去重** |
| IAS 库条目 id | `sdkgroup.<md5("group|project_id")>` | 同配置重建不变 |

会变成「另一个新 Mod」的三种情况（此时旧的那份要手动停用或删除）：

1. 改了配置里的 `name`（`Name` 和 `Guid` 一起变，工具按 `Name` 匹配不到旧版）；
2. 换了目标护甲（`hd2.ias_armor`）；
3. 改了 `hd2.output_dir`（IAS 库条目记录的是绝对路径，旧条目会指向已不存在的文件）。

#### 自动入库（两条路线都支持）

```powershell
# 校验后写入 Mod 库；--add-to-profile active 顺手加进当前配置
python -m skyrim_to_hd2 build -c configs\my_outfit.json --import-apply --add-to-profile active
```

等价于在配置里写 `"hd2": { "auto_import": true, "confirm_import": true }`。

`hd2mod import apply` 在管理器运行时拒绝写库，所以工具会**自己走一遍「关管理器 → 导入 → 再打开」**：

1. 检测到 `HD2ModManager.exe` 在跑就先优雅关闭（`taskkill`，6 秒内没退再强制结束），没在跑就不动它；
2. 执行删除旧节点 + 导入；
3. 只有在第 1 步确实关掉了它的情况下，才把管理器重新拉起来（导入失败也会拉起来，不会把你晾在没有管理器的状态）。
   管理器是单实例程序，刚关掉时互斥量可能还没释放，新进程会静默退出——所以重开后会轮询约 4 秒确认进程存活，失败自动重试（最多 3 次），结果写进 `build_report.json` 的 `import_result.relaunch`。

`hd2.import_restart_manager = false` 可以关掉这个行为，退回「检测到管理器在跑就直接跳过」。
`helldivers2.exe` 永远不会被结束——游戏在跑就直接跳过入库并在日志里说明。

`hd2.import_target` 决定往库里放哪一份（默认 `auto`）：

| 取值 | 行为 |
| --- | --- |
| `auto` | 有 IAS 轨道就导 `*_ias2.zip`（1.x 下回退 `*_patch.zip`），否则导 `*_native.zip` |
| `ias` / `ias2` / `ias_patch` / `native` | 强制只导指定那一份 |
| `all` | 两份都导（同一护甲槽位互斥，一般不要用） |
| `none` | 只构建不入库 |

含半透乳胶时 `*_prereq_*.zip` 会**自动追加**导入（它不占护甲槽位，重复导入是同一个 Mod）。若走 1.x 模式，`.hd2irpack.zip` 仍需手动拖入 IAS 1.x 库。

#### 手动入库（任何情况）

自动入库本质就是下面四步，`plan` 只读、`apply` 才写库；路线 A 也可用同一套命令补导。手动跑之前同样要先关掉 `HD2ModManager.exe`（否则 `validate` 会报 `ManagerProcessRunning`），跑完再打开：

```powershell
hd2mod import inspect  "out\<name>\<name>_<护甲>_ias2.zip" --manager-root "<HD2_MANAGER_ROOT>" --json
hd2mod import plan     "out\<name>\<name>_<护甲>_ias2.zip" --output "out\<name>\hd2_import_plan.json" --manager-root "<HD2_MANAGER_ROOT>" --add-to-profile active --json
hd2mod import validate --plan "out\<name>\hd2_import_plan.json" --manager-root "<HD2_MANAGER_ROOT>" --json
hd2mod import apply    --plan "out\<name>\hd2_import_plan.json" --manager-root "<HD2_MANAGER_ROOT>" --confirm --json
```

`*_native.zip` 与 `*_prereq_*.zip` 同理各跑一遍。IAS 2.0 无需再单独拖入 `.hd2irpack.zip`；仅在切回 `--ias-format v1` 时才需要将 `.hd2irpack.zip` 拖进旧版 IAS 库。

#### 产物压缩（减小 ZIP 体积）

`*_ias2.zip` / `*_native.zip` 里绝大部分是 `.gpu_resources`，默认为了速度只用了 **deflate level 1**。两种压法，都在打包之后跑，不影响包内布局与 `manifest.json`：

| 方式 | 容器 | 实测（典型 `*_ias2.zip`，320.9 MB 原始负载） | 能否直接导入管理器 |
| --- | --- | --- | --- |
| `zip9` | ZIP / deflate 9 | 80.0 MB → **75.7 MB**（−5.4%，约 13 s） | 能，容器与成员完全不变 |
| `lzma2` | 7z / LZMA2 solid | 80.0 MB → **45.6 MB**（−43%，约 7 s，默认 `-mx=5` + 8 MB 字典） | 能，管理器自带 `7z.exe` 且导入器支持 `.zip` / `.rar` / `.7z`（`ias inspect2` = `ready`） |

LZMA2 的档位是「时间换体积」，同一份负载实测（7-Zip 25.00，含 1.2 s 解包 + 0.5 s 校验）：

| `-mx` / 字典 | 压缩耗时 | `.7z` 体积 | 相对 `zip9` |
| --- | --- | --- | --- |
| `-mx=1` / 256 KB | 1.6 s | 59.4 MB | −21% |
| `-mx=2` / 1 MB | 2.6 s | 54.3 MB | −28% |
| `-mx=3` / 4 MB | 4.8 s | 50.7 MB | −33% |
| `-mx=3` / 16 MB | 6.1 s | 48.0 MB | −37% |
| **`-mx=5` / 8 MB（默认）** | **6.6 s** | **45.6 MB** | **−40%** |
| `-mx=5` / 16 MB | 10.2 s | 44.4 MB | −41% |
| `-mx=5` / 32 MB | 18.4 s | 43.7 MB | −42% |
| `-mx=9` / 128 MB | 30.6 s | 42.8 MB | −43% |

`-mx=7` 与 `-mx=9` 在本项目负载上体积完全相同（42.8 MB），都是 30 s 上下，没有理由选更慢的。默认取 `-mx=5` + 8 MB 字典：比 `-mx=9` 快 4.6 倍，只大 2.8 MB（6%）。要更快就 `--7z-level 3`（4.8 s / 50.7 MB），要极限体积再 `--7z-level 9`。

LZX（CAB）不可行：ZIP 容器没有 LZX 编码器，管理器的导入链也没有 CAB 读取路径，只能当外部分发压缩，导入前还得解包（实测 43.2 MB / 83.5 s，体积耗时都输给 LZMA2）。

```powershell
# 构建时顺带压缩（"zip9" | "lzma2" | "both"）
python -m skyrim_to_hd2 build -c configs\my_outfit.json --compress both
python -m skyrim_to_hd2 build -c configs\my_outfit.json --compress lzma2 --compress-7z-level 3   # 更快

# 或者对已经构建好的产物补压（可传目录，会递归找 *.zip）
python -m skyrim_to_hd2 compress "out\my_outfit" --method both
python -m skyrim_to_hd2 compress "out\my_outfit\*_ias2.zip" --method lzma2 --remove-zip --7z-level 5 --7z-dict 8m
```

等价配置：`"hd2": { "package_compression": "both", "package_compression_level": 9 }`。压完的结果会写进 `build_report.json` 的 `package_compression` 字段。`lzma2` 默认保留 `.zip`（`--remove-zip` 才删，自动入库时永远保留），因为 IAS 库/管理器侧仍以 `.zip` 为主路径；`.7z` 适合直接拖进管理器或对外分发。

面向开发者的模块拓扑、基线指标与底层协议契约见 [docs/agent/README.md](docs/agent/README.md)。

---

## 开源协议与第三方致谢

- 本项目主仓库采用 **GNU Affero General Public License v3.0 (AGPL-3.0-only)** 开源协议，详见 [LICENSE](LICENSE)。
- 再次提醒：使用本工具产出的任何公开成品 Mod **必须标明来自 `SkyrimToHD2`**。
- 第三方组件（包括 vendored 的 `third_party/hd2sdk_ce`、参考及适配自 `hd2-material-workshop` 的着色器实现）与外部工具的来源及许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

### 致谢（Acknowledgments）

- **[天才の材质工坊 (`hd2-material-workshop`)](https://github.com/MCBlackWhite/hd2-material-workshop)**（**MCBlackWhite** 等，AGPL-3.0-only）：感谢该开源项目率先将 Unity **lilToon** 着色器系统性移植到 Helldivers 2。本项目切换为 AGPL-3.0 并参考、适配了其 lilToon 原生材质提取、Shader 特性管线（Shadow Ramp、RimShade、Backlight、RimLight、MatCap、AsUnlit、Opaque/Cutout 深度状态、双面半透明面序整理等）与渲染经验；同时也感谢其致谢的 **煌坂**（后续开发与改进）与 **AQ_Ex**（HD2SDK）。
- **[lilToon](https://github.com/lilxyzw/lilToon)**（lilxyzw，MIT）：VRChat 生态广泛使用的 Unity 卡通着色器规范与数学模型。
- **[HD2SDK-CommunityEdition](https://github.com/Boxofbiscuits97/HD2SDK-CommunityEdition)**（Boxofbiscuits97、kboykboy2 与 Toasted Mod 团队）：为 Helldivers 2 `.unit` / `.material` / `.texture` 解析与导出提供核心底层支持。

# 交互式转制新服装 Mod 标准流程

当用户指定天际服装 Mod（发截图、Mod 目录或名称）并要求通过问答确认选项来生成成品时，按以下六步推进：

1. **前置扫描与补丁/覆盖核查**
   - 检查 MO2 `mods\` 目录（`paths.mo2_root`）下是否存在同名修复或现代补丁目录。
   - 若补丁包含更新的 `.esp`、`.osp`、`ShapeData` 或 `Meshes`，将补丁目录设为 `outfit.mod_dir`，利用 `Mo2Vfs` 自动回落到原 Mod 读取贴图与未改动网格。

2. **部件、配色与骨架预检**
   - 运行 `select --outfit-mod "<目录>" --list-only` 与 BodySlide `SliderSets` 扫描。
   - 理清全部部件面数、槽位、同网格/同槽位冲突、`Zap` 开关，以及“按后缀拆 NIF 配色”（如 `G`/`B`/`P`/`W`）或“同 NIF 换贴图 / ESP `ARMA`/`TXST` 变种”。
   - 若包含面罩、兽耳、尾巴或特殊挂件，预先检查其骨骼父链能否回溯到标准骨架骨，并核对 `hd2_mod` 基底空闲槽位数量。

3. **结构化提问拍板**
   - 通过单轮交互提问向用户确认四个核心决策（推荐项置顶）：
     1. 素体路线与基底（默认 `hd2_mod` + `milltina lune eclipse 替换dp-8 换弹中_AR693388` + `Default Curvy 3BA` 预设 + 体重 `100`）；
     2. 配色版本；
     3. 要穿戴的部件分组（提示头饰/面罩与 `hd2_mod` 自带头发的重叠风险，以及重复变体/配件开关）；
     4. 导出模式（`both`/`ias`/`native`）与目标护甲（默认 `DP-8`）。

4. **精准生成配置防误配**
   - 将选择保存为 `configs\<name>.json`。
   - 若服装包存在易产生子串碰撞的相似部件名（如 `Ear B` 与 `Ear BH`），`outfit.include_nifs` 必须写入经 `Mo2Vfs` 解析后的精确路径列表（而非裸子串），配合 `exclude_shapes` 过滤未选子网格。

5. **构建与交付门验收**
   - 执行 `python -m skyrim_to_hd2 build -c configs\<name>.json`。
   - 按根 `AGENTS.md` 的「改动后的交付门」检查 `build_report.json`、IAS 校验、`hd2mod.exe import inspect` 严格模式及多视角预览图，再交付完整产物路径。

6. **入库与同名更新**
   - 交付门通过后默认按「已存在同 Mod 则覆盖升级」处理：
     - `*_patch.zip` / `*_native.zip` / `*_prereq_*.zip` / `*_ias2.zip` 走 HD2ModManager（支持 `--import-apply`，由 `hd2.import_target` 控制，默认 `auto`；管理器在跑时按 `hd2.import_restart_manager` 自动「关掉 → 导入 → 再打开」，游戏 `helldivers2.exe` 在跑则跳过）；
     - `*.hd2irpack.zip` 拖进「HD2综合护甲系统」的 Mod 库（无命令行入口）。
   - `hd2mod import apply` 只新增库节点（随机 id），同名覆盖依赖 `hd2.import_replace`（默认 `true`），按包内 `manifest.json` 的 `Name` 先删旧节点再导入。注意：IAS 2.0 `*_ias2.zip` 的 `Name` 为 `xxx (护甲) Patch`，与旧 1.x 节点名 `xxx (IAS 护甲)` 不一致，首次升级需先按 id 删旧节点。

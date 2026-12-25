# 底层契约：`hd2mod.exe`、IAS 1.x/2.0、差分开关与容器压缩

返回总索引：[constraints-and-protocols.md](../constraints-and-protocols.md)。

适用模块：`hd2_bridge.py`、`ias_exporter.py`、`ias_rig.py`、`ias_difference.py`、`hd2_anim.py`、`pack.py`。

## 1. `hd2mod.exe` 调用与原生替换包

- **必传参数与写库前提**：任何 `hd2mod.exe` 子命令必须显式带 `--manager-root <HD2_MANAGER_ROOT>` 且传绝对路径；执行 `import apply` 前必须确认 `HD2ModManager.exe` 与 `helldivers2.exe` 均未运行。
- **能力探测优先**：`hd2mod.exe` 的 `ias` 命令族曾随分支漂移缺失（如 2026-12-12 报 `UnknownCommand`，2026-12-14 `1.0.0+712f7658` 恢复）。遇 IAS 导出警告先跑 `hd2mod capabilities --json`，不要先改代码。
- **最小载体 VPK 骨骼绑定**：2026-12-08 起 `vpk2patch` 强制校验全部必选 ValveBiped 骨链均有权重与拓扑顺序。路线 B 的 `hd2_base_mod._compile_outfit_materials_to_hd2` 必须把哑网格拆分绑定到核心天际骨骼真实 `skel.world_mats` 世界坐标（仅绑 `Pelvis` 会 `exit=2`）。
- **原生替换包 `*_native.zip`**：必须查询目标护甲全部原版 Unit 闭包（如 `DP-8` 23 个 Unit），替换可见部位并用 `hd2mod patch hide-unit` 隐藏其余层，连同材质合入单组 `9ba626afa44a3aa3.patch_0`，附含固定 `Guid` 与 `IconPath: "preview.png"` 的 `manifest.json`。
- **单 patch 多护甲（`hd2.extra_native_armors`，2026-12-21）**：`patch_0` 只是 `(type_id, file_id)` 平表，manifest 不绑定护甲；把额外护甲的替换 Unit + 隐藏 dummy 并入同一张表即可一包替换多套护甲。额外护甲先走标准 `_plan_cross_armor_retarget` 生成完整计划，再裁剪到主动护甲 `src_to_dst` 的 active 源 Unit 集合（携带服装部件的源 Unit），其余闭包 Unit 全部隐藏 dummy；仅扩 native 轨，IAS 轨/预览/命名仍用 `ias_armor`。额外替换与主动护甲已替换 hex 冲突时保留先到条目并告警，主动隐藏 dummy 可被额外替换升级；`apply_native_joint_weights` 与膝部对齐必须在合并后的 native 映射上执行，预览/诊断只取主动护甲 hex。需两护甲原版 Unit ID 基本不相交（共享 Unit 的变体护甲会告警保留先到者）。

## 2. IAS 2.0 单包编译、校验与角色标记

- **单包结构**：`*_ias2.zip` 含 `manifest.json` 严格选项 `Addon`、`Addon/9ba626afa44a3aa3.patch_0`（材质贴图）、`Addon/9ba626afa44a3aa3.patch_1`（Lua 描述符/物理姿态/骨骼表与 `rc64_model` 原生预览宿主）以及身体/头盔归档补丁。
- **无 1.x 目录元数据回退**：`ias_exporter._load_ias_catalog` 优先读 `ArmorAssets.zip`，缺失时回退读 `app/Assets/Patch/Worker.zip` 的 `stock_catalog.json` 与 `bones.json`（4,916 条）；63 骨表内置 `skyrim_to_hd2/data/ias_source_63.json` 兜底。
- **`convert2` 与双向校验**：
  - 参数必须是**绝对路径**（子进程 `cwd` 为 `<manager-root>`）。
  - 先写同目录临时路径再原子替换（`convert.py` 对已存在输出抛 `FileExistsError`）。
  - 遇 `UnknownOption` 自动探测 `--help` 解析或回退省略 `--client` 走管理器内置 IAS。
  - 校验：`hd2mod ias inspect2` 返回 JSON **数组** `[{"kind": "ready", ...}]`；`hd2mod import inspect` 的 `mode` 在内层 `import.mode == "manifeststrict"` 且无 `isBlocking: true`。
  - `*.hd2irpack.zip` 根目录的 `mod_info.json`（`{"schema":"HD2ModInfo1","author":...}`）与 `icon.png` 会自动写入 F4 作者署名与封面（不可放入 `HD2IndependentRig/`）。
- **`hd2mod ias pack source` 要点**：`--body-archive`/`--helmet-archive` 必须传归档 hex 键；需带 `--manager-root`/`--game-data`/`--ias`/`--aqsdk`/`--texconv` 并前置 `assimp.dll` 临时目录至 `PATH`；多 FBX 压缩包须先解包喂单个 FBX。
- **IAS 页角色标记（`[IAS 2.0 角色 <id>]`，2026-12-17）**：
  - HD2ModManager IAS 页只列 `kind=standard` 且 `notes` 以 `[IAS 2.0 角色 <32位hex>]` 开头的节点（`hd2mod import apply` 不写该标记）。
  - `hd2_bridge.tag_ias2_role_nodes` 在 `import apply` 后、管理器关闭时，把 `mods/library.json` 与 `.hd2modmanager-mod.json` 的 `metadata.notes` 改写为 `[IAS 2.0 角色 <node-id:N>] <原notes>`（hex 必须等于节点自身 id；同 `sourcePackageGuid` 已有标记则跳过）。历史遗留节点可用 `hd2_bridge.backfill_ias2_role_tags(cfg)` 回填。

## 3. IAS 1.x 二进制协议（隔离、点位、剔除盒、骨架、物理）

### 3.1 `isolation.ini` 与隐藏 `sdk_point`

- **`isolation_id` 算法**：必须为 `"owned_" + blake2s(f"{project_id}\0{archive_hex}".encode("utf-8"), digest_size=12).hexdigest()`（禁用 `sha256`）。
- 每行 `unit=0x<SRC>,0x<PUB>` 强制 `source != published`；`<archive>.patch_0` 头部须写入包含全部新增 `published` Unit ID 的 Stingray `.package`（类型 `0xad9c6d9ed1e5e77a`，`fileId = 0x<archive>`）。
- **隐藏 `sdk_point` 的 `published` ID**：小端 64 位 `blake2b(f"HD2ArmorPoint1\0{project_id}\0{archive_hex}\0{int(source_hex, 16)}".encode("utf-8"), digest_size=8, person=b"HD2Point")`。
- **`_convert_unit_to_ias_point`**：将全部流的全部顶点坐标与索引归零、各网格区段收紧为 `sv_cnt=1, s_cnt=3` 并收窄 `CullingBounds`，使检出为 `validated_point`（`actual=1, face_count=1, all_zero=True`）。
- **多流 `AutoLods` 重映射**：遍历全部 `scount` 顶点流重映射 `BoneInfo` 调色板（严禁硬编码仅改 `st_i == 0` 导致 `LOD 3` 骨骼索引越界）。
- **可见 Unit 拓扑规范化**：`_normalize_ias_unit_topology` 保证 `TransformInfo` 根节点 `0` 的 `link == 0`，自指节点重挂回 `0`（`link = 1`），`Stocky`/`Slim` 共用源 Unit 时向首个非骨骼节点打唯一 Murmur32 哈希防别名碰撞。

### 3.2 `LODGroup.BoundingVolume` 视锥剔除红线

- Stingray 先读 Unit 头 `0x30` 处的 `UnreversedLODGroupListData`（每条 `BoundingVolume` 44 B：`+0..27` 7 个 `float32`，`+28` `bv_node_index u32`，`+32` `lod_scale`），再读 `MeshInfo.CullingBounds`。
- 所有可见 Unit 必须经 `ias_exporter.stabilize_unit_lod_and_culling_bounds`：把 `BoundingVolume` 重挂至实时动画骨（头盔挂 `head`，身体/衣物挂 `hips`），写各向同性包围盒 `[-1.65, +1.65]^3`（`radius = 2.86 m`），`LODStep[0].max_screen_height >= 10000.0`，并与 `MeshInfo.CullingBounds` 取并集外扩。

### 3.3 `.rigbin`（`HD2IRG1\0`）

- 32 B 头 + 63 × 120 B 源骨表 + 每 profile `28 + ntgt * 132 + 16` B，CRC32 覆盖 `data[32:]`，`profile_flags = 0x8` 启用女性步态修正，目标局部矩阵存列向量 3×4（写出前转置旋转块）。
- 63 根映射目标骨（`flags = 0x0421`）世界旋转与 `source_block_63` 误差 `< 0.05°`；`boss` 坐标锁定 `source_block_63['boss']`（`(0, -0.0215, +0.9735)`），腰高差与高跟抬升仅写入 `hips` 及子骨。
- 路线 A `ias_rig.py` 原地重写 `vpk2patch` Unit 时 `Stream#0` 索引已是 `(0, 1, 2)`，禁止二次对调；跨部件共享材质按 `cos/sin(2π·uv)` 匹配；同步更新 `bone_index#0..2` 与 `MeshInfo.TransformIndex`。

### 3.4 `.hd2phys`（`HD2PHY1\0`）

- 80 B 头 + 链记录（120 B）+ 关节记录（164 B）+ 碰撞体（188 B），CRC32 覆盖 `data[80:]`。
- **关键参数红线**：头部 `+72` capabilities 必须是 **`0x081`**（`0x001 + 0x080`），每条链 `+112` 子步数必须是 **`8`**。
  - 只写 `0x001` 时 DLL 拒 `substeps=8`；
  - 写 `0x001` + `0` 虽过校验但求解器近乎冻结（实测胸链偏角 `1.08°` / `_2` `0.55°`，改为 `0x081 + 8` 后升至 `6.89°` / `_2` `5.02°`）。
- **锚点骨与指纹**：每条链根挂世界 `+Y` 精确指向首节模拟骨的独立非模拟锚点骨 `*_rt`（`flags = 0x0120`），单节链补 `*_tp` 保证链长 `>= 3`；链按 UTF-8 字节序升序排列；关节 `+64..71` 与碰撞体 `+128..135` 用标准 64 位 FNV-1a；头 `+32..39` 骨架指纹用预折叠种子 `0xFD5E31BFADC838A7` 的 FNV-1a。
- **物理分档**：
  - 胸链（`phys_breast_*`）：`_rt → phys_breast_l → phys_breast_l_2 → _tp` 四节点，`k=14.00 / d=0.48 / g=-0.45 / 半锥角 10° / 半径 0.035`，锥角 `1.00 / 0.68 / 0.42 / 0.12` 递进（与 `shared_*.hd2phys` 反向）；`rig.ias_breast_physics = False` 可单独关胸链。路线 A 真实 3BA 骨仍走 `6.5 / 0.22 / 18° / 0.022`。
  - 外套/宽袖：`k=4.8 / d=0.24 / g=-2.00 / 20°`；前垂飘带：`k=3.6 / d=0.20 / g=-2.40 / 24°`。

### 3.5 Stingray `animation`（`0x931e336d7646cc26`）

- 骨骼状态按三位标志声明 position/rotation/scale 是否压缩，LSB-first 打包 `ceil(3 * bone_count / 8)` B（奇数补偶）。
- **同一 clip 内掩码必须均匀**（全 `0x00` 或全 `0xFF`）。混合掩码未在真实资产上出现，会导致引擎解析失败并「站立不动」。跨 clip 借用状态必须解压重写，`repair-anim-patch` 用 `hd2_anim.validate_animation` 拦截混合掩码。

## 4. `hd2free_*.difference.ini` 局内差分开关（2026-12-05）

- 头字段固定 `manifest_version=6`、`difference_logic=free_parts`、`domain`、`archive=0x<16hex>`、`equipment=0x<8hex>`（后两者须与 `owned_*.isolation.ini` 一致）。
- `free_part=<fp>,<Slot>,<默认选项 id>`：**同一 Slot 只能出现一次**（多令牌按槽位合并成双态开关）。
- `free_route=<fp>,<fo>,0x<SRC>,0x<BASE>,0x<TARGET>` 严格五段；`BASE` 须匹配 `isolation.ini` 中该 `SRC` 当前发布的 profile；同部件各 option 必须覆盖完全相同 route 集合且所有 `TARGET` 互不相同。
- **IAS 2.0 硬约束（2026-12-08）**：`off` 路线的 SDK point id 必须经 `ias_exporter.append_free_point_units` 作为零化 `validated_point` Unit 实际写入 `<archive>.patch_0` 与 `PACKAGE`，否则 `convert2` 报 `KeyError`。
- 验证：`PanelCatalog.read(diff, iso)` 返回 `mode=FREE`。

## 5. 成品包容器与压缩（2026-12-09）

- 可用容器：`ZIP`（仅 **`ZIP_STORED` / `ZIP_DEFLATED`**）、`7z`（LZMA/LZMA2 solid）、`RAR`。
- **禁用 `ZIP_LZMA` / `ZIP_BZIP2`**：.NET `ZipArchive` 无解码器，`import inspect` 虽会放行（仅读 `manifest.json`），但 `apply` 解包必败。LZX/CAB 同样不可用。
- **LZMA2 实测基准**（`cat_walker_milltina_ias2` 320.9 MB 负载）：默认取 `-mx=5 d=8m`（6.6 s / 45.6 MB；`-mx=7` 与 `-mx=9` 同为 42.76 MB，字典超过 32 MB 收益归零；`-ms=off` 更慢更差）。
- `pack.repack_zip_to_7z` 必须解包到**同盘**临时目录且输出路径 `resolve()` 成绝对路径。

# 底层契约：路线 B Blender 拟合、路线 C/D VRC 与 lilToon 烘焙

返回总索引：[constraints-and-protocols.md](../constraints-and-protocols.md)。

适用模块：`hd2_base_mod.py`、`blender_worker.py`、`hd2_base_ias_rig.py`、`joint_reweight.py`、`vrc_ias_pack.py`、`vrc_pipeline.py`、`vrc_worker.py`、`vrc_skeleton.py`、`vrc_ias_rig.py`、`liltoon_mat.py`。

## 1. 路线 B：HD2 角色 Mod 基底与 Blender 无头拟合

### 1.1 基础管线与 UV/路径约束

- 优先识别 `HD2ModManager\mods` 的 `-本体` 模块化目录并自动挂载同前缀 `-材质包` 与 `-头` 补丁，原样保留原头模、皮肤着色器、4K/8K 贴图及 `.gpu_resources` 尾部 `HD2PBX01`。
- 无头 Blender 5.3 必须设置 `HD2SDK_HEADLESS=1`；按五解剖分区构建 `BVHTree`，笼式位移场在焊接连通图上做拉普拉斯平滑，防穿模双向法线推离默认 `3.2 mm`。
- `DATA_TRANSFER`（`POLYINTERP_NEAREST`，限制 4 骨归一化）传递蒙皮权重；**写出 UV 必须按 V 轴翻转 `(u, 1 - v_nif)`**，生成 3 层 UV 与纯白顶点色层，成对覆盖 `Slim` 与 `Stocky` 空闲 Unit 槽位，外扩 `0.45 m` 视锥包围盒。
- `hd2_base_mod.extract_world_lod0_meshes_from_patch` 调 `hd2mod.exe unit show` 前必须对补丁路径执行 `.resolve()`（子进程 `cwd` 是 `hd2_manager_root`）。
- **`MeshInfo.CullingBounds` 偏移红线**：原地更新（`joint_reweight.align_route_b_units_knee_depth` / `ias_exporter.stabilize_unit_lod_and_culling_bounds`）必须严格从 `m_at + 8` 读写 `<7f`（`minx..radius`），**严禁触碰 `m_at + 0x24`（`+36` B）的 `MeshInfo.Flags`（原值 `0x109`）**；一旦 `bit 0` 清零，整块 Unit 会隐身。

### 1.2 靴子、裸脚重摆与翅膀贴合

- **严禁裁删露趾/绑带高跟靴内的基底裸脚面片**；多形状靴子按整靴最小 Z 统一贴地并合并靴组几何，禁止逐子形状贴地。
- **靴筒高度分流**：
  - 短帮踝靴（`boot_z_max - boot_z_min <= 0.28 m`）全程启用 `boot_rigid_mask` 刚体保护（跳过 Pass 1/2A/2B）。
  - **高筒靴（`> 0.28 m`）严禁在 Pass 1 扣减 `aligned - pre_align`**：会抵消 `_align_boot_coaxially_to_hd2_legs` 的同轴对齐，导致及膝靴向内歪斜（膝口挤窄 `21 px`）与外踝鼓包。
- **前掌鞋底扶正**：存在左右镜像内倾（`2.0°–11.5°`）的靴子，先隔离前半掌 Y 切片按 `z <= z_fore_min + 25 mm` 测角，再绕踝枢轴同步找平靴壳与内嵌 `feetShape`（上限 `±9.5°`）。
- **背/臀机械翅膀（`phys_tag == 8`）**：仅匹配整词 `wing`/`wings`，经 `_seat_back_wing_attachments` 刚体 `+Y` 贴合到后臀/背部，并在 `DATA_TRANSFER` 后锁定至 `hips`/`chest`。
- **双侧脚部参数合并（Step 5）**：
  - 严禁拿到首个 `foot_bearing_unit_ids` 就 `break`：像 `Milltina Lune Eclipse` 把右腿（`0xa824eaebb12e4234`）与左腿（`0xd939d51b56980ee7`）拆在两个独立 Unit，提前退出会漏掉整只左脚。
  - 由 `_compute_side_foot_pose_params` 跨 Unit 合并凑齐左右双侧后停止，Step 5A（裤腿/丝袜）与 Step 5B（裸脚）共享同一 `_eval_foot_pose_field`（双铰链 `l/r_foot` + `l/r_ball`、`collar_taper`），Step 5B 用重摆后裤腿建 `cover_bvh`。
- **负底面基底红线**：部分基底（如 `DarkDreamDesire`）脚底在负 Z（实测 `z_floor = -83.1 mm`），`_compute_side_foot_pose_params` / `_contain_side_mesh_inside_boot` / `_pose_hd2_bare_feet_into_boots` 的全部高度切片必须相对 `z_floor_cur` / `boot_sole_z` 偏移，严禁写死绝对 Z 常量。
- **闭口/露趾判定与鞋底剖面**：`_classify_closed_toe_ratios` 用 5 射线投票（不用易失效的边界边计数）；`_build_side_floor_profile` 后跟/足弓单调抬高限在鞋长 `<= 55%`，前掌按局部 Y 切片中位 X 采样向上射线（上限 `boot_sole_z + 65 mm`、75 分位 `+8 mm` 封顶 `+60 mm`）。
- **`_contain_side_mesh_inside_boot` 六条红线**：
  1. `s_out` 射线保持 `origin = p + nv * probe_out` 向 `-nv` 探测、`s_out = hit_dist - probe_out`；
  2. Step 1 靴口顶部 `16 mm` 平滑羽化防锯齿裙边；
  3. Step 5 足弓向上射线限定 `py_eff < y_shoe_front_max - 0.058` 且封顶 `z_arch_lim + 22 mm`；
  4. Step 6 无 `feetShape` 闭口靴前掌向下封顶并在平滑后锁死 `clamped_down`；
  5. 有水密 `feetShape`（`ref_bvh`）的闭口靴平滑后做 3D 表面回拉（丝袜 `ref_margin = +0.5 mm`、裸脚 `-2.0 mm`），实心皮面内侧收拢 `1.6 mm`；
  6. `ref_bvh` 鞋楦贴合封顶 `z <= boot_sole_z + 0.125 m`，平滑后再补一轮 `cover_bvh` 丝袜内收复核。
- **面罩对齐（Pass 4）**：除下颌与鼻尖外，须提取眼球底缘 `hd2_face_eye_bot_z` 并将面罩上缘（`p95`）硬限在眼底下方 `>= 8 mm`。

### 1.3 路线 B IAS 自定义女性骨骼与物理空间场（`hd2_base_ias_rig.py`）

- **共享 $C^\infty$ 空间微分同胚场**：禁止对各 Unit 分别按骨骼权重变形。必须对头盔、身体、腿脚与全部服装 Unit 共用同一个光滑空间微分同胚 $F(x,y,z)$（头部 $z > 1.59\text{ m}$、手掌 $|x| > 0.62\text{ m}$、鞋底 $z \le 0.19\text{ m}$ 纯刚体平移，法线按 $J^{-T}$ 旋转），保证零接缝误差；高跟下 `l/r_foot` 抬升 `+0.055 m`。
- **空间场门控**：权重定量为 `k / 2048` 四槽和为 `1.0`；`_smoothstep(lo, hi, x)` 须满足 `lo < hi`（递减写 `1.0 - _smoothstep`）。外扩裙摆枪套 `phys_skirt_l/r` 门控 `|x| > 0.115..0.165 m` 锁死大腿内侧。
- **胸面柱形覆盖与实测胸峰**：
  - 禁止用骨心固定偏移 `chest + (±0.076, +0.108, -0.005)`（大胸 `Milltina` 实测胸峰在骨前 `0.131 m` 皮肤 / `0.162 m` 紧身衣，导致 `83%` 权重停在 `chest`）。必须先从基底皮肤 Unit 实测胸峰（前盖 `p99.5(Y)` + `p50(X/Z)`），留 `0.22x` 旧场作下乳弱尾。
  - 胸面权重必须为柱形覆盖（`lat/ver/ant` 三门控：`0.065~0.115 m` / `0.080~0.125 m` / `0.048~0.088 m`，横纵按 `depth/0.131` 缩放），仅外层半球（`t_ax ∈ [0.25, 0.95]`）分 `24%` 给 `phys_breast_l/r_2`。
  - **宽松外套（`is_jacket_unit`）严禁注入胸面权重**，只保留后摆/侧摆/飘带/宽袖链。
- **多节物理链 `*_rt` 锚点方向**：必须沿 `j1 - j0`（首节到次节出射方向），**严禁取 `j0 - parent_canon`**（后胸壁枢轴 `chest + (±0.060, -0.055, -0.010)` 在 `chest` 后方，用 `j0 - chest` 会把 `*_rt` 放到前方导致重力反向翘起 `+4.71 cm`）。
- **腋下与肩胸破皮四条同步硬约束**：
  1. `_synchronize_girdle_and_strip_sockets` 剥离挂点骨：`support_mg -> chest`、`attach_intelpad/attach_samplepouch -> spine1`。
  2. 窄肩内收（`±0.178 m`）后，将 `|x| < 0.212 m`、`z > 1.18 m` 残留 `l/r_shoulder` 跷跷板权重平滑收归 `chest`（`|x| = 0.220 m` 归零）。
  3. 先处理 `base_skin_hexes`（`0x` 归一化）皮肤 Unit 建 `cKDTree`，再由 `_lock_garment_armpit_weights_to_skin` 对上躯干/肩腋衣物（`z ∈ [1.18, 1.60] m`、`|x| < 0.36 m`）沿法线内偏 `1.2 cm` 做 8-NN 高斯权重锁定（跳过 `head_w_sum >= 0.05` 头饰与面罩/耳饰/尾巴）。
  4. `DATA_TRANSFER` 后恢复刚性头饰（`head_w >= 0.85` 锁 `head = 1.0`）、面罩连接管（`head ↔ chest`）、悬垂前飘带（`chest = 1.0`）与尾巴/盆饰（`hips = 1.0`）。
- **笼式拟合特殊形状保护**：Pass 1 对宽松外衣/宽袖（`d_min > 1.8 cm`）屏蔽法线内缩；Pass 2A/2B 跳过固有体内顶点（`orig_signed_h < -6 mm`）与刚性内嵌机械装置（`phys_tag ∈ {6, 7}`），严禁逐顶点推穿胸口拉爆面。

### 1.4 HDT-SMP `.mover` 剔除与刚性胸饰（`phys_tag == 6`）

- **`body_cull.is_smp_mover_shape`**：`_filter_outfit_shapes` 最前段剔除全部 `*.mover` 碰撞体副本（其骨表在 HD2 不可解析，会以错误角度重叠 Z-fighting）。
- **刚性胸饰旋正与落位（Pass 3）**：
  - 用“后 15% → 前 15% 弦长方向”估挂件凸出轴（禁协方差主特征向量），用 `_swing_rot_clamped(..., max_deg=45)` **单次刚体旋转**到乳尖法线（取**最前点单顶点法线**，禁 `1.2 cm` 圆盘均值）叠加 `rig.breast_attach_out_deg` / `down_deg`（`evilfall_re_b_milltina` 实测 `30°/12°`、`protrusion_mm=22`）。
  - 沿挂件自身轴向 `n` 分解落位（前盖压到 `乳尖 + 0.65~0.8 cm`），判断朝向只看露出体外部分。
  - 世界空间胶囊（`a`/`b`/`r`/`side`，半径 `+2 mm` 夹到 `75 mm`）写入 `_blender_worker_result.json`；`hd2_base_ias_rig._capsule_mask` 先过同一微分同胚，仅改写胶囊内且原权重纯 `chest`（`>= 0.985`）的顶点为统一混合值（默认 `cap=0.90`：`0.684` `phys_breast` / `0.216` `_2` / `0.100` `chest`）。

## 2. 路线 D：`vrc_ias_pack` 素体与材质重写（2026-12-15）

- **占位材质/贴图必须整体替换**：`ias pack` 输出含 5 个占位材质（`0xEAC0B497876ADEDF`）与 6 个占位贴图（`0xCD4238C6A0C69E32`，`gpu_data` 仅 16 B）。必须用 `MaterialCompiler` 编译真实 VRC 材质替换。
- **Unit 材质绑定表（TOC `0x70`）**：`u32 count` → `count × u32` 索引 → `count × u64` 材质 ID（起始 `off + 4 + 4 * count`），`vrc_ias_pack._rewrite_unit_material_ids` 只做**等长原地替换**。
- **头盔 20 槽按 LOD0 段三角数分类**：解码头盔 Unit LOD0（stream info `0x5C`、`n_comp@+328`、`n_verts/stride@+352`、`n_idx/idx_type@+392`、`v_off/i_off@+416`；mesh table `0x64`；MeshInfo `lod@+56`/`stream@+60`/`nsec@+120`/`sec_off@+124`；section `<6I>`），与 `vrc_import` 的 `tri_mat`/`mats` 按精确或 `max(4, 2%)` 容差匹配；角色名 `face` 须映射为编译键 `head`。
- **`ias pack source` 调用约定**：
  - `%LOCALAPPDATA%\Temp\.net\hd2mod\<random>\`（`assimp.dll`）须用 Windows 风格路径 + `os.pathsep` 前置进 `PATH`。
  - `--body-archive` / `--helmet-archive` 必须传归档 hex 键（`UF-16`：`19b5a68e61d7a9d7` + `fb025c06b0408e5f`；`DP-8`：`d2fde496226be96f` + `59d238094a164c88`）。
  - 需显式写 `hd2.ias_armor`（新 ID 反推不出护甲）；`resolve_hd2_base_mod` 对 `extra_head_patch` 也要计入 `helmet_units`。
  - 骨架识别候选固定为 `ValveBiped.Bip01_*`，非标准骨名通过 `body.vrc_bone_rename` 在 `_blender_strip` 先改顶点组再改骨名。
  - `body.vrc_shape_keys` 在 `_blender_strip` 按 `basis + Σ (key - basis) × value` 烘进静态顶点并 `shape_key_clear()`。
- **`.7z` 与贴图匹配**：加密 7zAES 包传 `body.vrc_archive_password`（无密码时 `stdin=DEVNULL` 防挂起）；贴图匹配先排除 `Mask`/`Normal`/`Clipping`/`UV` 目录与辅助词元。
- `*.hd2irpack.zip` 的 `import inspect` 报 `heuristicfolder blocking 1` 属预期，交付门只验 `*_native.zip` 与 `*_ias2.zip`。

## 3. 路线 C：VRC 服装（`vrc_outfit_fbx`）与 HD2 彩色预览（2026-12-15）

- **骨名归一化与配饰骨 warp 继承**：`vrc_skeleton.VRC_BONE_NAME_ALIASES` + `canonical_vrc_bone_name` 归一化非标准骨名；无 humanoid 对应的配饰/道具骨必须经 `extend_vrc_warps(warps, bones)` 克隆最近已映射祖先的完整 warp（禁单位旋转，防刘海埋入头皮）。
- **服装包解包缓存**：`resolve_vrc_outfit_source` 用 `blake2s(source + size + mtime + avatar)` 做缓存目录后缀并写 `_resolved.json`，命中即复用，**禁止每次 `rmtree` 重建**（宿主 safe-delete 钩子按每回合删 ≥50 项中断进程）。
- **VRC 服装走同一套 warp**：`body.vrc_outfit_fbx` 非空时跳过 Skyrim 服装加载，`expand_mesh_by_uv`（`v' = 1 - v`）后套 `extend_vrc_warps`；`vrc_fit_body` 与 `vrc_hide_feet_in_boots` 不执行。
- **HD2 彩色预览**：`hd2_bridge.extract_hd2_patch_unit_sections` 解 LOD0 section 与 UV 流（已是 DirectX 左上原点，`flip_v=False`），结合 `sections.json` 在三角 UV 质心采样 `CompiledMaterial.diffuse_rgba` 出 2×2 四视图。

## 4. 路线 C 仅 IAS 轨与 lilToon 材质分层烘焙（2026-12-15 / 12-17）

- **VRC 比例自定义骨架（`vrc_ias_rig.py`）**：`output_mode in ("both", "ias")` 且 `vrc_outfit_fbx` 非空且 `rig.ias_custom_skeleton=true` 时启用，Source 骨直接摆在 VRC 比例上（warp 退化为近恒等 ~1e-13），`extra_bones=[]`、`jiggle_bone_names=[]`（不产 `.hd2phys`）。
- **A-pose 摆臂注意点**：`_arm_bind_pose` 中 `posed[..._Hand]` 必须取 `(D_el @ p_wr)`（前臂旋转后手腕位），不能取上臂旋转后位置。
- **IAS 彩色预览合并全部补丁**：`_export_ias_track` 需遍历 `ias_patch_dir` 下除 `9ba626afa44a3aa3.patch_0` 外的所有 `*.patch_0` 合并预览（否则缺头/发）。
- **lilToon 分层烘焙公式**：
  - `main = base × _Color`；
  - `color2nd.a = _Color2nd.a × tex.a × _Main2ndBlendMask.r × _Main2ndEnableLighting`；
  - `_Main2ndTexBlendMode`：`0 Normal=src`、`1 Add=dst+src`、`2 Screen=max(dst+src−dst·src, dst)`、`3 Multiply=dst·src`，再 `lerp(dst, out, alpha)`；第 3 层同理；跳过视角相关 MatCap/AO/法线。
  - 由 `vrc_worker._composite_liltoon_material` 烘至 `<work>/vrc_outfit/composited/comp_<mat>_<digest>.png`。
- **Unity `.mat`/`.meta`/`.prefab` 逐 Renderer 解析**：`liltoon_mat.parse_prefab_material_bindings` + `resolve_unity_material_chain`（带循环保护展开 `m_Parent`）结合 `resolve_vrc_outfit_renderer_materials` 先按 `(mesh_name, slot_idx)` 精确匹配再回退 `<Slot>_<Color>.mat`。
- **半透明三角排序**：对 `BLEND` 层，必须在 `expand_mesh_by_uv` 之后、打包前执行 `vrc_worker.reorder_translucent_triangles(positions, triangles)`，严禁排序后再改三角索引。
- **White Board 官方封面配色**：对应 `body.vrc_outfit_color = "Sax_and_Black"`（`White` 变体近乎全白）。

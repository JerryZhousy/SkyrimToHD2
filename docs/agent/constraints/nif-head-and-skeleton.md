# 底层契约：天际 NIF、头模、骨骼与基础材质

返回总索引：[constraints-and-protocols.md](../constraints-and-protocols.md)。

适用模块：`nif_reader.py`、`mo2.py`、`bodyslide.py`、`jslot_head.py`、`skeleton.py`、`source_writer.py`、`body_cull.py`。

## 1. 天际 NIF 格式与空间对齐

- **SE 顶点宽度**：Skyrim SE (`stream == 100`) 的 `BSTriShape` 与 `NiSkinPartition` 顶点位置恒为 `float32[4]`（16 字节），严禁按 `VF_FULLPREC` 标志切成 `float16`。
- **CharGen 雕刻顶点**：`BSDynamicTriShape` 雕刻顶点位于块尾 `r.end - n_verts * 16`，紧挨其前的 4 字节等于 `n_verts * 16`。
- **LE 资产字段差异**：LE 资产（如 `ninieyes\eyesfemale3.nif`，`stream == 83`）的 `NiAVObject` 标志段占 4 字节（`u16 flags + u16 unk`），无旧版 `num_properties` 字段。
- **单骨头模高度差门槛**：CharGen 单骨部件常处于头骨局部原点（`z ≈ 0`），需乘 `skeleton_world[b] @ bone_inv_bind[b]` 搬回世界空间。但部分 LE 风格头模顶点已在 `z ≈ 120` 却带单位阵 `inv_bind`，因此 `skeleton.align_shape_to_skeleton` 必须保留 `abs(shape_z_mean - bone_z_mean) >= 40.0` 天际单位阈值；取消该门槛会把头二次抬高到 `z ≈ 240`。
- **过滤男性目录须带分隔符**：`mo2._is_ignored_nif` 与 `bodyslide.find_outfit_slidersets` 必须匹配 `\\male\\` 或 `/male/`，严禁用裸子串 `"male\\"`（会把所有含 `\female\` 的女性服装误滤跳过）。
- **连续体重后缀归一**：连续体重配置（如 `weight = "50"`）的 NIF 文件名后缀须先经 `_nif_weight_suffix` 归一为 `"0"` 或 `"1"`，仅在 `bodyslide.py` 变形插值阶段保留连续浮点权重。

## 2. RaceMenu `.jslot` 与 `ErinRace` 动态头模

- **五层脸型叠加**：
  1. `femaleheadraces.tri` 种族基底变形（例如 High Poly Head 以帝国人为底，部分 `.jslot` 雕刻点建立在 `nordrace` 变形之上）；
  2. 0-based `morphs.default.presets`（必须 **+1** 后再匹配 `NoseType1..N`、`LipType1..N`、`EyesType1..N`）；
  3. `morphs.default.morphs`：第 12、13 项在 `femaleheadchargen.tri` 中的真实键名为 `LipMoveDown`/`LipMoveUp` 与 `LipMoveIn`/`LipMoveOut`（写成 `LipsIn`/`LipsUp` 会漏掉 `-1.0` 收嘴滑条退化成宽嘴诺德脸）；
  4. `morphs.custom` 双向滑条；
  5. `morphs.sculpt`。
- **`.tri` 按 `(role, n_verts)` 隔离并剔除胡须库**：必须严格隔离 `face`/`eyes`/`brows`/`mouth`/`eyelash` 并剔除 `/Male/Beards/` 目录。反例：`EFM\Male\Beards\humanbeardlong14chargen.tri` 恰好同为 `176` 顶点，一旦混入 `EyesFemale`（`176` 顶点）会冲掉 `EFM_Eyes_Height` 眼眶下移变形，导致蓝瞳和 3D 睫毛悬在额头高度。扫描结果缓存于 `_tri_slider_cache_v4.pkl`。
- **`MuErinRace`（`艾琳种族-Erin Race`）**：
  - `jslot_head.py` 解析 `ErinRace.esm\morphs.ini` 扩展链与 `SKSE\Plugins\ErinRace\Preset\*.ini`，重建虚拟堆 FormID `0xC7FFxx`（含 `3DEyes.nif` + `3DEyeBase.nif` 双层凹面 3D 眼球、`4_0.ini` 的 `#2F1717` 3D 睫毛染色与 `.ec` 肤质）。
  - 过滤运行时隐藏的 `EmoEyes*`、`Erinicon_*`、`Erin_AnimeNose` 表情网格与 `VirtualBody`/`VirtualHead`/`VirtualGround` 碰撞体。
  - 将 648 根细丝组成的 `BrowsHighpoly.nif` 切换为同 UV 连续眉卡 `Brows.nif` 以消除二值镂空断眉。
  - 围绕 `NPC Head [Head]` 按 `head.head_scale * jslot_head_scale` 做蒙皮权重缩放时，须同步缩放头部附属 SMP 物理骨世界坐标原点，颈底边界锁死 `1.0x`，再交由 `align_head_to_body_neck` 在 360° 斜向开边界焊接顶点并平均法线。
- **`tintInfo` 遮罩通道判定**：
  - **禁用** `a_ch.min() < 245`：`lips_07.dds`、`BeautyMark_03.dds` 等灰度遮罩经 BC7 压缩后 Alpha 会出现 `216`–`231` 噪点。
  - 必须按透明背景占比 `(a_ch < 128).mean() > 0.50` 识别稀疏 Alpha Overlay，其余贴图读取 RGB 均值。
  - 深色眼线（RGB 峰值 `< 0.18`，如 `FemaleNordEyeLinerStyle_01.dds`）一律走正片叠底；缺失外部唇膜时回退 `FemaleHeadNord_Lips.dds`。
  - 烘焙成品同步输出 512px 核验副本至 `_work\_jslot_baked_face_512.png`。

## 3. 骨骼重定向、肩臂比例与三角形绕序

- **空间坐标系差值**：天际世界空间为 `+X` 右、`+Y` 前、`+Z` 上；Source L4D2 为 `+X` 左、`-Y` 前、`+Z` 上。两者严格差绕 `+Z` 轴 180° 旋转（行列式 `+1`，不镜像）。
- **路线 A 手臂姿态与腋下断崖羽化**：
  - 天际默认绑定手臂下垂 `65.6°` 且掌心朝内。路线 A 必须在折叠 `UpperarmTwist1/2` 与 `ForearmTwist1/2` 前，先在原天际骨架上用 DQS 重摆到掌心朝 `-Z`、拇指朝 `+Y` 的水平 T-pose。
  - 对 A-pose 自动刷权重产生腋下断崖（单条焊接边两侧 `|Δtorso_w| > 0.35` 且 `|Δarm_w| > 0.35`）的宽松外套，DQS 抬臂前必须由 `skeleton.smooth_armpit_weight_cliffs` 仅对肩关节 `18` 天际单位内断崖邻域做局部拉普拉斯权重羽化，避免抬臂后出现 `12~18 cm` 腋下拉丝尖刺（无断崖网格零改动）。
  - 路线 A 原生包轨随后由 `align_arms_to_ramune` 按 `Ramune-战术女仆(bill).vpk` 比例（`nx = 0.080`、上臂 `0.165`、小臂 `0.162`、`nz = 0.905`，锁骨与上臂同 `Y/Z`，手腕以外纯刚体平移）平滑重映射手臂，避免 `BuildArmScratchPose` 压皱上臂袖子或顶成猩猩肩。
- **VTX 顺时针绕序**：Source `.dx90.vtx` 按 Valve 惯例存顺时针 CW 索引，`RetargetedMeshBuilder.cs` 转换时会把 `(A, B, C)` 翻成 `(A, C, B)`。因此 `source_writer.py` 写 VTX 时必须把天际 CCW 三角形翻为 `(0, 2, 1)`，否则正面全被背面剔除。
- **`vpk2patch` 必传 `--head-scale 1.0`**：阻止其默认的 `8/7`（`1.1429`）仅放大主权重在 `head` 的顶点而撕裂下颌与脖颈交界。

## 4. 素体裁剪、高跟贴地与手套内嵌裸手

- **`body.cull_hidden_triangles` 默认 `False`**：蕾丝镂空紧身衣与半指手套带 `alpha_test`，当实心遮挡体会把皮肤和手掌裁空；即便手动开启，`body_cull.py` 与 `pipeline.py` 也强制跳过手脚并排除所有带透明通道的衣物。
- **路线 A 高跟贴地抬升**：检测到天际 37 号槽位靴子时自动跳过平脚 `femalefeet`、保留靴子内嵌高跟弓脚网格，并在 `vpk2patch` 后由 `lift_patch_sole_to_ground` 对 `z < 0.88 m` 顶点做 smoothstep 抬升，抵消 `vpk2patch` 固定 `-0.090 m` 下移使鞋跟落于 `z = +0.004 m`，同时原样保留 `gpu_resources` 尾部的 `HD2PBX01` 物理容器。
- **手套内嵌裸手去重（`body_cull.is_hand_skin_shape`）**：
  - 手套 NIF 常内嵌裸手 `Hands`（`SBP_33_HANDS`、`shader_type == 5`、`FemaleHands_1.dds`）。两条路线素体已自带手，不剔除会出现双层手/双套指甲叠穿。
  - **判据只能取 `shader_type == 5`**：手套本体同占 33 号槽位，但使用 `shader_type == 1/2`（envmap/glow），按槽位一刀切会误删整只手套。
  - 路线 B 由 `_filter_outfit_shapes` 打 `is_hand_skin_v` 标记后交由 worker 从 Unit 剔除且不编译材质；路线 A 由 `_split_outfit_part_shapes` 在 `body.include_hands = False` 时保留服装手作为唯一手源。
- **手套含切向贴附（`blender_worker._lift_glove_off_hand`）**：
  - `_compute_sky_to_hd2_cage_delta` 对 `|x| > 0.63 m` 的手部直接 `continue`（避开指尖开放边界），导致手套护片/腕口/小环偏移 1~2 cm。
  - 正解：对手部区域每个顶点取最近皮肤点重新落位，把「原始离皮高度」夹到 `[0.4 mm, 3.5 mm]`，随后做 2 次轻量拉普拉斯平滑消除台阶。
  - 已否决方案：① `3.2 mm` 净空整体推离（顶离腕口滚边）；② 仅沿手轴平移小环（`rig.hand_strap_shift_mm`，仍悬在手背上方）；③ 把小环质心吸到手指束质心并放大内径（环内径小于 HD2 手指束，整圈埋进手指）。

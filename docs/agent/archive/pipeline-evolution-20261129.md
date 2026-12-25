# 建仓至双管线成型演进与实机复盘（2026-11-29）

本篇为按时间归档的历史快照，汇总 2026-11-28 至 2026-11-29 共 11 轮开发与实机调试会话的关键脉络、故障根因及被推翻的过渡方案，供后续排查对照，避免重走已证伪的老路。当前生效代码结构与协议以 `docs/agent/status-and-handover.md` 和 `docs/agent/constraints-and-protocols.md` 为准。

## 1. 纯 Python VPK 原型与首轮实机六连坑

项目最初面向 MO2 天际环境启动，目标是替代早期废弃的 `silentcode` 方案（该旧方案卡死在手臂扭曲弯折与材质发黑反光两处），将 MO2 服装 Mod、3BA/Erin 素体与 RaceMenu 头模转为 `HD2ModManager` 可导入包。首版纯 Python 实现了 NIF 解析、DQS A-pose 转 ValveBiped T-pose、DDS 解码转无损 VTF v7.2 `RGBA8888`、Source `.mdl`/`.vvd`/`.dx90.vtx`/`.vpk` 编译、BodySlide `Vanta Luxe` 实时变形引擎以及初版 IAS 双包与 ZIP 打包。

随后在首轮进游戏实测 `DP-8` 时连续暴露出六个真机问题，全部在当天定位修通：

1. 安装 `*_native.zip` 后游戏内仍显示原版护甲：根因是直接打包了 `vpk2patch` 生成的合成 Unit ID（`0x497728d5d8ec0001..0007`），游戏内无任何原版护甲引用。改为由 `export_native_armor_patch` 查出目标护甲归档全部原版 Unit（`DP-8` 身体 22 个加头盔 1 个共 23 个），11 个可见槽位换成自定义模型、12 个多余原版肩甲/胸甲/挂袋用 `hd2mod patch hide-unit` 隐藏占位顶掉，并与材质合进单组 `9ba626afa44a3aa3.patch_0`。
2. 进游戏只能看见衣服内壁、身体与外表面全透明：根因是天际 NIF 为逆时针 CCW 绕序，而 Source `.dx90.vtx` 标准为顺时针 CW，`RetargetedMeshBuilder.cs` 转换时会统一翻一次绕序，未预先写成 CW `(0, 2, 1)` 导致进游戏全部正面被背面剔除。
3. 绕序修好后裸露躯干与手掌仍消失（只剩最外指节）：根因是 `Dark Rebel` 的紧身衣带蕾丝镂空、手套为半指手套，均开启了 `alpha_test`，自动遮挡裁剪把它们当成实心盔甲裁掉了 91% 的躯干面片和整个手掌。遂将 `body.cull_hidden_triangles` 默认改为 `False`，并禁止裁剪手脚或拿透明衣物当遮挡体。
4. 平脚穿出高跟鞋外且鞋跟陷进甲板下 `8.8 cm`：检测到天际 37 号槽位靴子时自动跳过平脚 `femalefeet` 并保留靴内弓脚 `feetShape`；同时针对 `vpk2patch` 固定的 `MeshShift.Z = -0.090 m`，新增 `lift_patch_sole_to_ground` 对 `z < 0.88 m` 顶点平滑抬升至 `z = +0.004 m`。
5. 眼睛全白与颈部折痕：新增 MO2 同名贴图跨目录回退与 `fallback_eye_dds` 兜底，并将颈部对齐升级为 360° 开放边界环最近点焊接加跨接缝法线平均。
6. 外套呈灰白数码迷彩长方形色块、裙子双层重叠：`Jacket_1.nif` 默认指向迷彩贴图 `DR Jacket_BlackArmy_D.dds`，Mod 内另有 `BrownBlackRed`、`BlackLatex` 等 11 套纯色皮质贴图且含重叠件 `Dress Overlay_1`。据此新增 `selector.py` 与 `select` 子命令自动识别部件冲突与配色变种。

## 2. RaceMenu `.jslot`、Erin 头模与比例攻坚

将头模输入从静态导出的 `.nif` 升级为直接解析 RaceMenu `.jslot` 预设后，经历了三轮从写实诺德底模到 `MuErinRace` 动漫成年比例的修正：

第一轮实机表现为「下颌宽方像诺德男脸，且额头脸颊糊满黑斑」。排查确认只套 `morphs.sculpt` 会丢失决定脸型的 89 个 EFM/CME 滑条与原版滑条，补齐 `FRTRI003` `.tri` 解析后又踩中三处隐蔽陷阱：`femaleheadraces.tri` 的 `nordrace` 种族基变形未先叠加、`morphs.default` 里第 12/13 项真实键名是 `LipMoveDown/Up` 与 `LipMoveIn/Out`（且 `presets` 为 0-based 需加 1），以及 `EFM\Male\Beards\humanbeardlong14chargen.tri` 恰好也是 `176` 顶点，按顶点数聚合时污染了同为 `176` 顶点的 `EyesFemale`，把蓝瞳与 3D 睫毛留在额头高度。同轮还发现 `hd2mod.exe vpk2patch` 默认带 `HeadScale = 8/7`，只放大 `head` 主权重顶点而把跨 `Spine2` 的下巴底拉出一圈黑锯齿，遂固定传 `--head-scale 1.0`。

第二轮切换至 `艾琳种族-Erin Race`：High Poly Head 脱离天际 ENB 次表面散射后在 HD2 硬光下仍显写实鼻翼骨骼阴影。切入 `MuErinRace` 后解析 `SKSE\Plugins\ErinRace\Preset\*.ini`，重建运行时虚拟堆 FormID `0xC7FFxx` 的双层凹面 3D 眼球（`3DEyes.nif` + `3DEyeBase.nif`）与 `#2F1717` 3D 睫毛染色，过滤 `EmoEyes*`、`Erinicon_*`、`Erin_AnimeNose` 与 `Virtual*` 碰撞体，把 648 根细丝 `BrowsHighpoly.nif` 换成连续眉卡 `Brows.nif`，并按 `SkinTone` 提亮曲线同步对齐脸部与全身皮肤贴图。

第三轮解决「头偏小、五官偏下、圆脸显幼态」：复用早期带幼态雕刻的 `.jslot` 预设时把面宽高比撑到 `0.938`、眼位压到 `0.365`，且此前限制头骨缩放在 `1.008x` 导致头顶仅高出头枢轴 `0.162 m`（同类动漫模组为 `0.20~0.21 m`）。最终改用无幼态膨胀的成年比例 `.jslot` 预设将面宽高比收回 `0.68`、眼位回到 `0.50`，并将 `head_scale` 放开至 `1.19`（同步缩放头部 SMP 物理骨原点，颈底锁定 `1.0x` 焊接）。

## 3. IAS 伴随包部署失败排错（`declared_assembly` 契约）

初版 `.hd2irpack.zip` 虽然通过了 C++ `PanelCatalog.validate_isolation_set` 检查，但拖入 IAS 客户端点击部署时在 `declared_assembly.py` 第 29 行抛出 `ValueError: SDK point declaration has no project metadata`。

拆解 `Generator.zip` 源码后定位出四项此前未覆盖的伴随编译链约束：`declared_assembly.py` 通过 `"owned_" + blake2s(project_id + "\0" + archive_hex, digest_size=12)` 反查 `rig/` 目录下的项目元数据，旧代码用 `sha256` 截断导致匹配为空；无 `rig_profile` 的隐藏部件（`sdk_point`）其 `published` Unit ID 必须按小端 64 位 `blake2b("HD2ArmorPoint1\0...", digest_size=8, person=b"HD2Point")` 固定派生，且几何须归零为单点退化面 `validated_point`（`actual=1, face_count=1, all_zero=True`）；`vpk2patch` 导出的网格节点存在 `parent == i` 自指链接，且 `Stocky`/`Slim` 共用源 Unit 时会触发 `visual_assets` 副本别名碰撞。修复后将 `library_catalog -> declared_assembly -> scene_catalog -> runtime_bundle -> unit_geometry` 全链路编入 `validate_irpack_with_ias_dll`，实跑 IAS `runtime_generation.py` 返回 `PASS`。

## 4. 双路线扩展：Blender 现成角色基底与 IAS 真女性自定义骨骼

2026-11-29 下午并行完成了两项核心架构升级，并在同日合流：

第一项是新增路线 B（`hd2_base_mod.py` + `blender_worker.py` + `third_party\hd2sdk_ce`）：支持直接从 `HD2ModManager\mods` 提取 `milltina lune eclipse`、`VRC Shinano` 等现成角色的 LOD0 身体、头模与 4K/8K 材质包，在无头 Blender 5.3 内用解剖分区笼式位移场加 `BVHTree` 防穿模把天际服装穿戴到基底角色身上并传递 4 骨权重。

第二项是打通 IAS 自定义女性骨骼与软体物理：路线 A 新增 `ias_rig.py`，跳过男潜兵关节吸附，直接写入真实天际女性窄肩（`0.371 m`）、臂长（`0.556 m`）、Twist 骨 4 槽 `k/2048` 权重、3BA 胸臀弹簧链与 188 字节球形碰撞体；路线 B 紧接着新增 `hd2_base_ias_rig.py`，用跨全部视觉 Unit 共享的双射光滑微分同胚场 $F(x,y,z)$ 升级基底与全套服装（肩宽 `0.356 m`、双踝跨度 `0.270 m`、跨 Unit 接缝零误差），同步注入 28 个胸臀发裙物理节点并通过 `Core.frame` 步态与双手持枪 IK 实时帧自检。

## 5. 已被推翻的过渡方案备忘（勿重新引入）

以下做法均在实测中证实有害并已从现行代码淘汰：

1. 肩部顶点硬下压补偿（`hd2.shoulder_drop_m = 0.040` 配 `-8°` 下倾 T-pose）
> [已过时 2026-11-28]：三重下压会导致斜方肌与肩峰塌陷过低。路线 A 原生包现改由 `skeleton.align_arms_to_ramune` 在 Source 空间直接对齐 `Ramune` 锁骨与 50/50 大小臂比例，`hd2.shoulder_drop_m` 默认归零；IAS 包直接走自定义女性骨骼。

2. 用 `a_ch.min() < 245` 区分 RaceMenu Alpha Overlay 与灰度 TintMask
> [已过时 2026-11-29]：BC7 压缩会在原本不透明的灰度遮罩 Alpha 通道留下 `216~231` 噪点，导致唇膜和美人痣被误判走错通道。现行代码统一按透明背景像素占比 `(a_ch < 128).mean() > 0.50` 分流，并对峰值 `< 0.18` 的深色眼线强制正片叠底。

3. 在路线 B 中遇到长靴时直接按高度裁删靴筒以下的基底裸脚三角面
> [已过时 2026-11-29]：`Dark Rebel` 等天际高跟靴带有鱼嘴露趾、后跟开口与前后交叉绑带镂空，裁掉裸脚会导致靴口内部悬空穿帮。现行 `blender_worker._pose_hd2_bare_feet_into_boots` 保留全部裸脚面片（`culled_body_triangles = 0`），按靴内嵌 `feetShape` 鞋楦做双铰链踮脚重摆并仅对实心皮面覆盖区向内收拢 `1.6 mm`。

4. 在 IAS `.hd2phys` 中直接拿 `hips`、`chest` 或 `head` 当作物理链首节 `Joint[0]`，或为球形碰撞体写 `capabilities = 0x002 / 0x201`
> [已过时 2026-11-29]：`Joint[0]`（`sim=0`）固定以自身世界 `+Y` 轴为锥角中心轴，直接用躯干骨当首节会在第 1 帧把臀部或头发往腹侧硬掰数十厘米；且无碰撞过滤表时带球形碰撞体 capabilities 仍必须写 `0x001`。现行代码统一在链根插入 `+Y` 轴指向首节模拟骨的独立 `*_rt` 非模拟锚点骨（单节链另补 `*_tp` 末端骨）。

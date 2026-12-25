# NightveilTrancer × DarkDreamDesire 交接文档（2026-12-11）

> 状态：**已结案（2026-12-13，V4.8 `50521d5` 最终复验）**——原 P0（脚踝裤腿与皮肤错位/V 口露粉）、P1（鞋底 ±8.6° 镜像内倾）、P2（闭口靴露趾/足弓漏袜/前掌紫丝袜外溢）及新增反馈（短靴靴筒扭歪、背后翅膀悬浮、`Dark Rebel` 高筒靴向内歪斜回归）全部修复并通过 `NightveilTrancer`（`e32a79a2faf1`）、`Cat Walker`（`222f5beab580`）、`Dark Rebel`（`343677730048`）三套服装的 3x 放大验图回归。
> 下文保留原始取证与排查记录供追溯，最终约束已同步写入 `docs/agent/constraints-and-protocols.md` 第 4 节。

## 1. 任务与产物

把天际服装 `NightveilTrancer 夜幕幻舞`（`source/NightveilTrancer 夜幕幻舞 2026.11.21更新（2K材质）.7z`）套到 HD2 现成角色 `VRC Milltina 【幻艶夢欲 DarkDreamDesire】` 上，输出 IAS 2.0 单包。

| 项 | 值 |
| --- | --- |
| 配置 | `configs/nightveil_trancer_milltina.json`（按 `configs/*` 忽略规则不入库） |
| 产物目录 | `out/nightveil_trancer_milltina/` |
| 主交付 | `nightveil_trancer_milltina_DS-191_ias2.zip`（97,421,759 B） |
| 前提包 | `nightveil_trancer_milltina_prereq_ee6b1ba7e22d71ed.zip`（82,786 B，共享半透渲染器） |
| 预览 | `*_preview_source.png` / `*_preview_hd2.png` / `*_preview_ias.png`（1440×1440，四视图） |
| 报告 | `build_report.json` |

素体：`VRC Milltina 【幻艶夢欲 DarkDreamDesire】 替换 CPG-48` 的 `-本体` + `-材质包-白色材质包`，跨护甲重映射到 **DS-191**。
服装：`Black White` 配色全套 6 件（Jacket / Inner / Boots / Tail / Wings / Horns），解包在 `_work/_extract_nightveil`。

> [已过时 2026-12-18]：解包目录已归档到 `source/mods/NightveilTrancer`（`configs/nightveil_trancer_milltina.json` 已同步更新）；文中 `out/<name>/_work/` 下的中间产物与取证文件已清理，重建会自动再生成。

复现命令：

```bash
python -m skyrim_to_hd2 build -c configs/nightveil_trancer_milltina.json
```

## 2. 当前验收指标

| 指标 | 值 |
| --- | --- |
| 顶点 / 三角面 | 170,190 / 214,819 |
| 骨骼 | 193（62 物理节点） |
| `culled_body_triangles` | 0 |
| IAS 2.0 单包 | `25` 模型部件 / `8` 份物理与姿态配置 / `13` native hosts |
| `ias2_validation` | `ok=True`、`inspect2=ready`、`import=manifeststrict`、无 `isBlocking` |
| `warnings` | `[]` |
| 材质数 | 4（inner / inner_t 半透 / jacket / wings+horns 共用） |
| 共面发光层合并 | 8 个（`.mg`/`.tg`/`.meg` 并入基材 `emissive_overlays`） |

## 3. 已提交的改动

| commit | 内容 |
| --- | --- |
| `552d8d4` | 新增本配置与跨护甲基线；`.m2/.t2/.t3/head_horn.h*` 死壳与 `*CollisionBody`/`VirtualGround` 显式排除 |
| `20033a5` | `calf_fade` 衰减上限由固定 `0.12→0.40 m` 收敛到靴筒开口，修「裸小腿顶破紧身裤」 |
| `587a756` | 腿部覆件跟随踮脚位移场（`calf_records` 出参 + 踮脚后重存 Unit），修「靴口台阶」 |

### 3.1 素材侧的结构性发现（重要）

`NightveilTrancer` 每件 NIF 由三层同几何形状组成：

- `.m` 主材质（`bl_wh/main|mecha|trans/diffuse.dds`）
- `.m2` / `.t2` / `.t3` 纯黑共面壳（`shared/black.dds`，4×4 BC7，alpha 全 255；顶点/法线/UV 与 `.m` 完全一致）
- `.mg` / `.tg` / `.meg` 发光层（`BSEffectShaderProperty`，`emissive_mult ≈ 7.9`）

`.m2` 的 `NiAlphaProperty flags = 4609 (0x1201)` 会被 `NifShader.has_alpha_test` 判真（该属性用 `flags & 0x0200` 近似），且 diffuse 与 `.m` 不同 → `deduplicate_coplanar_overlays_and_glass_sheaths` 会把它当「alpha_test 贴花叠层」并进基材，生成一张纯黑贴花。**必须在 `outfit.exclude_shapes` 里显式排除**：

```
jacket.m2, jacket_details.m2, inner.m2, inner.t2, inner.t3, leg.m2, boots.m2, tail.m2, head_horn.h
```

（`head_horn.h` 是子串匹配，会连带吃掉 `h2`/`h3`/`hg`。）

另外两个排除项：`collisionbody`（`is_smp_mover_shape` 只认 `.mover` 后缀，抓不到 `*CollisionBody`）、`virtualground`。内衬内嵌的 `3BA`/`3BA_Vagina`/`3BA_Anus`、靴子的 `Feet` 由 `is_body_skin_shape` 自动处理，**不要**排除 `Feet`（要留作鞋楦参考）。

## 4. 问题解决与最终验收（2026-12-13 V4.7 已全部结案）

全部外观问题（4.1 脚踝错位/V 口露粉、4.2 鞋底 ±8.6° 倾斜与短靴靴筒扭歪、4.3 闭口靴露趾/前掌紫丝袜外溢、以及背后翅膀悬浮）已在 `skyrim_to_hd2/blender_worker.py` 与 `skyrim_to_hd2/hd2_base_mod.py`（含 `tests/test_pipeline_regressions.py` 回归单测）中统一收口并经本机实机构建 + 3x 放大预览图逐项验过：

| 验证服装 | 任务 ID | 网格指标 | 脚部/靴口/翅膀实测 |
| --- | --- | --- | --- |
| `nightveil_trancer_milltina.json` | `aa4a09105a5c` | `170,190v / 214,819t / 193` 骨 | `sole-level` 找平 `-8.59°/+8.61°`（残差 `±0.91°`）靴口笔直、鞋底水平、细高跟垂直；`wing-seat dY=+153.2 mm` 紧贴臀上无悬空；`toe-box=closed (1.00/1.00/1.00)`、`ref_clamped=609` 左右完全对称；`skin_out(0.20..0.42)=0.00%`、`skin_out(0.12..0.24)=0.00%`；3x 特写零紫丝袜外溢、零台阶、零穿皮 |
| `example_cat_walker_milltina_hd2mod.json` | `6a21be449d9b` | `80,223v / 127,803t / 206` 骨（与基线完全一致） | 拆分左右腿 Unit（`0xa824eaebb12e4234` + `0xd939d51b56980ee7`）双侧全部重摆；`floor-profile fore_max=+27.8 mm` 紧贴上翘厚齿鞋底；`tights_out_boot=0/9020` & `0/9023`，3x 放大双靴零露趾/零穿模 |
| `example_dark_rebel_milltina_hd2mod.json` | `e3536c8b0e1b` | `210,758v / 360,919t / 206` 骨 | `toe-box=closed=False (0.00/0.00/0.00)`、`ref_clamped=0`、跳过鞋底找平；`skin_out(0.20..0.42)=0.00%`，3x 放大露趾脚趾与前后交叉绑带高跟完好保留 |

> 以下为 2026-12-11 原始取证存档（保留以记录排查脉络）：

### 4.1 脚踝处裤腿与皮肤仍未对齐（P0，已解决）

**现象**：`*_preview_ias.png` 侧视图里，粉色紧身裤下缘与靴口露出的蓝色皮肤之间有一道明显横向台阶，皮肤面板相对裤腿向前（+Y）偏出约一个裤腿壁厚。

**取证**（`out/nightveil_trancer_milltina/_work/*_native`，`extract_world_lod0_meshes_from_patch` 取 body 与 Inner 两个 Unit）：

- 踝段 `z 0.12~0.24 m`，裤腿质心比身体质心**靠后 15~20 mm**。
- `z > 0.20 m` 仍有 **5.0%** 身体顶点落在裤腿外侧（`z 0.09~0.42 m` 整体 11.3%）。

**根因**：`_pose_hd2_bare_feet_into_boots` 对基底顶点做的是加权混合

```
p_blended = wf_s * p_foot_posed + (1 - wf_s) * p_calf_lifted
```

- 踝部以下（`wf_s ≈ 1`）走 `p_foot_posed`：绕踝轴 `A_cur` 做 `theta_plantar` 旋转 + `delta_foot` 平移。
- 小腿段（`wf_s ≈ 0`）走 `p_calf_lifted`：`p + calf_fade(z) * delta_calf`。

而 `587a756` 让裤腿跟随的只是 **`calf_fade` 那一路**。靴口处 `calf_fade ≈ 0`，裤腿原地不动，但皮肤的踝部顶点已被踮脚姿态转走 → 两者分家。**裤腿缺的是「脚部那一路变换」。**

**下一步实现方向**（`blender_worker.py`，约 40 行）：

1. 在 `_pose_hd2_bare_feet_into_boots` 的 `calf_records` 里补出脚部变换的完整参数，建议扩展为
   `(side_sign, A_cur, R_plantar, delta_foot, z_ankle_lo, z_ankle_hi, z_lo, z_hi)`，
   其中 `R_plantar` 即 `_rot_x(theta_plantar)`，`A_cur` 是踝枢轴，`z_ankle_lo/hi` 建议取 `0.10 / 0.16`。
2. 调用方的重放循环里，对裤腿顶点做与基底同构的双路混合：

```python
w_foot = 1.0 - _smoothstep01((z - z_ankle_lo) / max(z_ankle_hi - z_ankle_lo, 0.02))
p_foot = (p - A_cur) @ R_plantar.T + A_cur + delta_foot
p_calf = p + (1.0 - _smoothstep01((z - z_lo) / span)) * delta_calf
p_new  = w_foot * p_foot + (1.0 - w_foot) * p_calf
```

3. 保留 `587a756` 已有的两条护栏：跟随掩码剔除靴壳（`leg_cov_v_m & ~is_boot_v`）、`z < 0.11 m` 用 `_smoothstep01((z-0.11)/0.05)` 压回 0——否则鞋被平移成歪鞋、藏在鞋里的裤腿被推出鞋面。

**验收方式**：重建后跑第 4.1 节的质心对比脚本，踝段 `dY` 应降到 `±3 mm` 内；`z > 0.20 m` 外露率应 ≤1%；侧视图台阶消失。

### 4.2 鞋底 ±3.4° 内旋倾角（P1，源自源资产）

**现象**：正视图两只鞋底向内倾斜，像内八字。

**取证**：直接量 `NightveilTrancer Boots Black White_1.nif` 的 `boots.m` 前掌鞋垫——内侧比外侧低 **5.3 mm**，左右完全镜像（≈3.8°）；产物量出 ±3.3°，一致。因为靴子在 `z < 0.125 m` 段被 `boot_trim_z` 冻结、不参与笼式拟合，原样保留作者几何。作者是照「脚踝内旋」的参考体建的模。

**已试过且失败的方案**：新增 `_level_boot_soles()` 绕靴口质心做 roll 校正（鞋楦 `feetShape` 同步旋转）。前掌残差能从 5.3 mm 降到 1.5 mm、正面鞋底变水平，但**裤腿不跟着转**（裤腿在靴子之前拟合保存），从鞋帮侧面顶出一片粉色平板，比原问题更糟。相关代码已 `git checkout` 回退，未入库。

**下一步方向**：与 4.1 同一套机制——把 roll 校正当作一次额外的「变换」，和脚部姿态一起在踮脚后统一重放到靴子 + 裤腿 + 鞋楦上。也可以直接复用 4.1 实现的双路混合框架，把 `R_roll` 乘进 `p_foot`。

### 4.3 靴头前下缘露出脚趾（P2）

**现象**：正视/侧视靴头前下缘有 5 个小脚趾凸起。

**取证**：基底素体的脚比鞋楦大，脚趾未被鞋头包住。`dy_foot` 前向钳制无效——鞋底平台比脚更靠前，`(b_sv[:,1] p99.5 - 0.008) - posed_toe_y` 不 binding（实测钳制后几何零变化）。

**已试过且失败的方案**：用「边界边是否出现在鞋头带」判「闭口/露趾」——这双靴的鞋面是大量开放碎壳（5890 面里有 3376 条边界边），判据失效。

**下一步方向**：先解决「闭口」判据（可试：从脚趾尖沿 +Y 打射线看是否命中靴面；或统计鞋头带内靴面三角的覆盖面积占比），再对闭口靴把脚趾吸附到鞋头内壁（`boot_bvh.find_nearest` + 面法线符号判内外，沿 `-n` 推入 `d_out + 3 mm`）。

## 5. 环境与坑

| 项 | 值 / 说明 |
| --- | --- |
| 素体材质包 | `DarkDreamDesire ... -材质包` 是 **LogicalContainer**，目录里没有 `patch_0`；自动探测会落到 `-材质包-白色材质包`（`option:8/option:1`，即该 Mod 默认外观）。要指定必须写**绝对路径** |
| 预览配色 | `preview.py` 的 `render_hd2_units_preview_sheet` 按 **Unit 索引** 取 `palette[idx % 7]`，HD2 图与 IAS 图配色不一致，**不能跨图比对颜色**。当前 IAS 图：蓝 `(135,165,225)` = 基底皮肤，粉 `(210,140,170)` = 内衬，绿 = 外套，紫 = 靴+翅膀+头角，青 = 尾巴 |
| 构建日志 | `hd2_base_mod.py` 目前**没有**把 worker 的 `heel_follow_logs` 转进 `build_report.json` 的钩子（`git checkout` 回退 leveling 时一并清掉了）。要看请直接读 `out/<name>/_work/_blender_worker_result.json` |
| 基线回归 | `configs/example_cat_walker_milltina_hd2mod.json` 重建后必须仍是 `80,223` 顶点 / `127,803` 三角面 / `206` 骨、`warnings=[]`。它的靴子不含 `feetShape`，走 `ref_sv is None` 分支，位移被钳在 ±8 mm |
| 已知无关噪声 | `ankle_span=0.270 m`（vanilla `0.382 m`）是基底素体的窄站距，不是缺陷 |

## 6. 建议的接手顺序

1. 先做 4.1（P0，用户当前唯一反馈），用第 4.1 节的 `dY` 指标做定量验收，不要只靠看图。
2. 4.1 的框架打通后，4.2 基本是同一套代码多乘一个 `R_roll`，可一并处理。
3. 4.3 需要先解决闭口判据，独立做。
4. 每轮都要重建 `cat_walker_milltina` 基线确认无回归，并按 `AGENTS.md` 的交付门同步 `status-and-handover.md` 与 `constraints-and-protocols.md` 后再 commit。

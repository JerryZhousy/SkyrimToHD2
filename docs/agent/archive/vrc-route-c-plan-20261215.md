# 路线 C 计划：VRChat FBX 直出 HD2 成品包（2026-12-15）

本文件是路线 C（`body.preset = "vrc_fbx"`）的规划与实施台账。路线 C 不依赖 `HD2ModManager\mods` 里任何现成角色 Mod，直接以 VRChat 模型（FBX + 贴图，或同目录 zip）为素体源，配合天际服装 Mod，输出 `*_native.zip` 与 `*_ias2.zip`。仅限自用，不对外分发成品。

> [已过时 2026-12-18]：文中 `_work/_vrc_inspect/`、`_work/_hd2mod_ias/`、`_work/_wb_probe/` 等一次性探针与中间数据，以及 `out/<name>/_work/` 中间产物已在 2026-12-18 整理时清理；复现实验需按对应步骤重跑脚本重新生成，脚本已归档在 `tools/experiments/`。

## 1. 背景与可行性结论

- 验证对象：`D:\Downloads\Milltina_ミルティナ__ver1.01.1.zip`（`Milltina.fbx`：25 网格 / 296 骨 / 身体 `Milltina_body` 15,803v·31,584t / 头脸 `Body` 13,506v / 身体 50 + 脸部 738 形态键 / T-pose 1.18 m）。
- 验证方法：Umeyama 相似变换（躯干 + 腿 13 关节，`scale=1.6935`、绕 Z `-180°`）+ 逐骨 FK 刚体（上臂 30.1°、前臂 48.1°、脚 22.3° 等）+ 线性混合蒙皮，对齐到 HD2 63 骨参考骨架；脚本归档在 `tools/experiments/vrc_milltina_feasibility/`，中间数据在 `_work\_vrc_inspect\`，汇总图 `out\_vrc_milltina_feasibility.png`。
- 结果：VRC 对齐后身体表面到 HD2 基底素体（`milltina lune eclipse 替换dp-8 换弹中_AR693388`，5 个身体 Unit 83,884v）中位偏差 **26.0 mm** / 平均 40.5 mm / P90 115.4 mm，≤20 mm 占 40.9%；仅全局相似变换时中位 52.7 mm / P90 393.6 mm。分区：腿 14.6 / 臂 22.7 / 躯干 39.0 / 脚 97.2 / 颈头 52.1 mm。
- 结论：VRC 网格可作为素体源，但需经非刚性贴合（复用路线 B 的 RBF / 笼式 / BVH 拟合）才能与服装与 HD2 比例协调；头脸 `Body` 是无后脑的面部壳，必须配头发网格。

## 2. 入口与配置

- `body.preset = "vrc_fbx"` 时走路线 C（优先于路线 B 的 `base_hd2_mod` 分支）。
- 新增 `BodyConfig` 字段：
  - `vrc_fbx`：FBX 路径或含 FBX/PNG 的 zip 路径；
  - `vrc_texture_dir`：贴图目录（留空则自动用 zip 内 `PNG/` 或 FBX 同目录 PNG）；
  - `vrc_mesh_map`：`{"body": [...], "head": [...], "hair": [...]}` 显式指定网格名（留空按默认命名规则）；
  - `vrc_shape_keys`：形态键烘焙字典 `{name: value}`，默认 `{}` 即 Basis；
  - `vrc_physbones`：`"none"` / `"basic"` / `"full"`（默认 `basic`）；
  - `vrc_texture_scale`：贴图边长上限（默认 `2048`）。
- 新增 CLI 子命令 `list-vrc-meshes <fbx|zip>`（`--json` 可选），输出网格、骨骼、形态键与材质清单。

## 3. 阶段与模块归属

| 阶段 | 新/复用模块 | 产出 |
| --- | --- | --- |
| C1 资产导入 | 新增 `skyrim_to_hd2/vrc_worker.py`（Blender 5.3 无头 `--background --factory-startup`，Python 侧负责 zip 解包与子进程调度） | `_work/<name>/vrc_import/`：`mesh_<name>.npz`（顶点、法线、三角面、逐角 UV、4 骨权重、材质槽）、`vrc_bones.json`（296 骨 head/tail/parent）、`vrc_import_manifest.json` |
| C2 骨架映射与变形 | 新增 `skyrim_to_hd2/vrc_skeleton.py` | 解码 `data/ias_source_63.json` 的 HD2 63 骨参考骨架（`boss`/`hips`/`spine1..chest`/四肢/手指/twist/`l_ball`/`support_mg` 等）；VRC 人形骨 → HD2 骨映射；`fit_similarity_transform`（Umeyama）；`build_vrc_to_hd2_transforms`（逐骨 FK 刚体）；`warp_vertices`（LBS，按权重裁 4 骨）；`hd2_world_to_source`（米/+Y 前 → 英寸/-Y 前） |
| C3 材质编译 | 新增 `skyrim_to_hd2/vrc_materials.py`（复用 `materials.py` / `native_shader_mat.py` 的 DDS 编码与 VMT/VTF 写出） | 材质名 → PNG 映射（body→skin、face→face+alpha、hair→hair alpha、costume 可选）；新增 `anime_skin` / `anime_face` / `anime_hair` 预设；无 PBR 贴图时用常量粗糙度或生成法线兜底 |
| C4 服装拟合 | 复用 `blender_worker.py` 拟合与 `hd2_base_mod._deform_nif_shape_to_hd2` 的 FK+RBF 预摆，新增“目标身体来自 `vrc_import` npz 而非 HD2 Unit”分支 | 天际服装 + VRC body/head/hair 统一为 Source 空间 `RetargetedPart` |
| C5 打包导出 | 复用 `source_writer.compile_source_model` / `write_vpk`、`hd2_bridge.run_vpk2patch`、`ias_exporter.export_native_armor_patch` / `export_ias_dual_packages` / `convert_to_ias2_package`、`hd2_base_ias_rig.upgrade_merged_units_to_ias_custom_rig` | `*_native.zip`、`*_ias2.zip`、`hd2free_*.difference.ini`、预览图、`build_report.json` |

C5 与路线 B 的关键差异：目标护甲原版 Unit 闭包改由 `paths.hd2_game_data` 直接查询（`ias_exporter._fetch_vanilla_archive_units` / `_fetch_vanilla_archive_assets`），骨架由 C2 的 63 骨参考表提供，不读 `HD2ModManager\mods`。

## 4. 里程碑与验收

- **M0 数据探针产品化**（2026-12-15 完成）：`vrc_skeleton.py` + `vrc_worker.py` + 配置字段 + `list-vrc-meshes` + `tests/test_vrc_route.py`。验收：真实 `Milltina.fbx` 经 `vrc_worker` 导入后，`vrc_skeleton` 对齐身体/头脸权重映射覆盖 100%（未映射骨为空），表面偏差中位 **12.7 mm**（`mean 20.4 / P90 55.5 mm / ≤20 mm 60.6%`，较验证脚本 26.0 mm 改善来自 `Toe_*` 改映射 `l_ball`/`r_ball` 球关节）；全量 `pytest` 160 通过 / 6 跳过。
- **M1 最小可跑通（native 包）**（2026-12-15 完成）：VRC body + head 经 VPK → `vpk2patch` → 合并目标护甲（`DP-8` 与 `UF-16` 均已实跑），服装用 `Cat Walker` 验几何，不带头发/物理。实现为 `skyrim_to_hd2/vrc_pipeline.py`（`run_vrc_fbx_pipeline`，`pipeline.run_pipeline` 在 `body.preset == "vrc_fbx"` 时分流）；本地配置 `configs/vrc_milltina_cat_walker.json` / `configs/vrc_milltina_cat_walker_uf16.json`。验收：两套均 `build_report.json warnings=[]`、`hd2mod import inspect` 为 `mode=manifeststrict` / `blocking=0`、多视角预览正常（VRC UV 需按 DirectX 约定 `v=1-v` 翻转）。
- **M2 贴合与穿模修正**（2026-12-15 完成）：VRC 身体先贴合到随服装 BodySlide 预设变形的 3BA 参考素体（6 遍最近面投影 + 平滑 + 头部保护区），再对服装包络做 25 轮向内推挤（`near_mm=25`、`smooth=1`）并用 `measure_body_outside_outfit` 量化，最后按靴子判定剥离裸脚三角面；实际实现见 `vrc_pipeline.py` 的 `fit_body_to_reference` / `fit_body_inside_outfit` / `strip_foot_triangles`，配置字段 `vrc_fit_body` / `vrc_fit_clearance_mm` / `vrc_fit_smooth_iters` / `vrc_hide_feet_in_boots`。穿模（身体在服装外或 25 mm 邻近带外露）由 42.4% 降至 **0.9%**，剩余红色经掩码图核对为设计性露肤（腰/大腿/颈/手臂），非穿模。PR#35 肩/膝权重修正与靴内裸脚踮脚重摆（`joint_reweight.py` / `blender_worker._pose_hd2_bare_feet_into_boots` 改吃 npz）尚未开始。
- **M3 IAS 轨与物理**：`basic` = 63 骨 + 胸/臀链（VRC `Breast_*` / `Butt_*`）；`full` = 裙摆/尾巴/双马尾/丝带 PhysBone 链 → 自定义 IAS 骨 + `.hd2phys`（capabilities `0x081`、子步数 8、根部 `*_rt` 锚点、单节 `*_tp`）。验收：`inspect2=ready`、`import=manifeststrict`、`physics > 0`。
- **M4 头部与材质精修**：动漫脸贴图 alpha / 睫毛、头发 `alphaclip`、高光与肤色调校；决定头发保留范围。
- **M5 回归与文档**：`tests/test_vrc_route.py` 扩到端到端；新增 `configs/example_vrc_milltina.example.json`；同步 `status-and-handover.md`、`constraints-and-protocols.md`、`README.md`。

## 5. 风险与前置依赖

- **PhysBone 参数缺失**：FBX 不带弹簧参数，`full` 物理需解析 `.unitypackage` 中 prefab 的 PhysBone 组件（YAML），否则用默认刚度/阻尼。
- **面部壳**：VRC `Body` 无后脑，必须配头发；HD2 头发透明排序与头盔槽位需单独验证。
- **材质风格**：动漫平涂进 HD2 PBR 容易塑料感，M4 前观感偏灰。
- **形态键不可逆**：738 个表情键丢弃，50 个身体键只能烘焙一次，配置里固化体型参数。
- **权重宽度**：VRC 每顶点最多 6 骨影响，导出裁到前 4 骨并重归一化。
- **授权**：Milltina 为付费 VRC 模型，仅自用、不分发成品。

## 6. 与路线 B 的关系

路线 C 跑通后，路线 B 保留为“直接吃现成 HD2 移植包”的快速通道；两者共用 C4/C5 的拟合与导出后端。中途若需降级，可只替换路线 B 的基底网格（“换皮不换架”），不另起炉灶。

## 7. 实施台账

| 日期 | 里程碑 | 结果 |
| --- | --- | --- |
| 2026-12-15 | M0 完成 | 新增 `skyrim_to_hd2/vrc_skeleton.py`（HD2 63 骨参考表解码、`VRC_WEIGHT_BONE_MAP`、Umeyama、逐骨 FK + LBS、`hd2_world_to_source`、`measure_surface_distance`）、`skyrim_to_hd2/vrc_worker.py`（`resolve_vrc_source` / `match_texture_for_material` / `run_vrc_import` / `load_vrc_import`，Blender 无头导出 `vrc_import/`）、`BodyConfig` 六个 `vrc_*` 字段、`list-vrc-meshes` 子命令与 `tests/test_vrc_route.py`（13 项）。实跑 `D://Downloads//Milltina_ミルティナ__ver1.01.1.zip`：25 网格 / 296 骨 / 7 PNG，主 FBX 自动选 `Milltina.fbx`，材质→贴图 7/7 命中；`Milltina_body` 15,803v 与 `Body` 13,506v 权重覆盖均 100%；对齐参数 `s=1.6869`、`yaw=-180°`；偏差中位 12.7 mm / mean 20.4 / P90 55.5 / max 95.4 mm；中间产物在 `_work/_vrc_route_c_m0/`。 |
| 2026-12-15 | M1 完成 | 新增 `skyrim_to_hd2/vrc_pipeline.py`：复用路线 A 的 `_load_outfit_shapes` / `_compile_all_materials` / `build_source_rig_and_retarget` / `compile_source_model` / `write_vpk` / `run_vpk2patch` / `_export_native_track`；VRC 网格经 `vrc_skeleton`（新增 `HD2_TO_VALVEBIPED`、`valvebiped_target_positions`、`warp_normals`）映射到路线 A 的 ValveBiped Source 骨架（`scale=68.4317` Source 英寸），PNG 经 `texconv` 转 BC7 DDS 后由 `MaterialCompiler`（`_VrcVfs` 适配 `vrc/*`）编译为 `vrc_body_vrc_body` / `vrc_head_vrc_head`；`expand_mesh_by_uv` 按 `(vertex,u,v)` 拆分并按 `v=1-v` 翻转 UV。实跑 `Cat Walker`：90,872v / 145,382t / 88 骨（35 jiggle）/ 13 材质 / 18 部件，`DP-8` 与 `UF-16` 原生 ZIP 均 `warnings=[]`、`inspect manifeststrict blocking=0`，产物在 `out/vrc_milltina_cat_walker/` 与 `out/vrc_milltina_cat_walker_uf16/`；新增 5 项 M1 辅助函数测试，全量 `pytest` 165 通过 / 6 跳过。 |
| 2026-12-15 | M2 完成 | `vrc_pipeline.py` 增 `fit_body_to_reference`（最近面采样 + 法线方向内缩净空 `vrc_fit_clearance_mm=2.5` + 拉普拉斯平滑 + `Head1=1.0`/`Neck1=0.7` 保护掩码，6 遍收敛）、`fit_body_inside_outfit`（25 轮，把落在任意服装壳外的顶点沿壳内法线推入，`near_mm=25`、`smooth_iters=1`）、`measure_body_outside_outfit`（`near_frac/outside_frac/outside_of_near/uncovered_frac`）与 `strip_foot_triangles`（靴内裸脚剥离，`vrc_hide_feet_in_boots=True`）；`BodyConfig` 增 `vrc_fit_body`/`vrc_fit_clearance_mm`/`vrc_fit_smooth_iters`/`vrc_hide_feet_in_boots`。实跑 `Cat Walker` 两套：穿模（outside/near）`42.4% → 0.9%`，剥离裸脚 `5,644 tris / 3,300 verts`，最终 `87,572v / 139,738t / 88 骨 / 13 材质 / 18 部件`，`DP-8` 与 `UF-16` 均 `warnings=[]`、`inspect manifeststrict blocking=0`；新增 3 项 M2 测试，全量 `pytest` 168 通过 / 6 跳过。 |

## 8. 附：`hd2mod ias pack source` 原生 VRC 转换能力实测（2026-12-15）

用户指出本机 `D:\Modding\HD2ModManager` 可直接转换 VRC 模型，实测确认：`hd2mod.exe` 隐藏命令 `ias pack hd2|l4d2|source <输入>` 能把 FBX/VRChat 模型直接打成 HD2 IAS 成品包，不走 Blender，全程约 **21–23 s**（管理器 GUI 的 VRC 转换与库内 `VRC Milltina 【Night In】` 系列即出自此命令）。

可用调用（PowerShell）：

```powershell
$exe = "D:\Modding\HD2ModManager\bin\hd2mod.exe"
$assimpDir = (Get-ChildItem "$env:LOCALAPPDATA\Temp\.net\hd2mod" -Recurse -Filter assimp.dll | Sort-Object LastWriteTime -Descending | Select-Object -First 1).DirectoryName
$env:PATH = "$assimpDir;$env:PATH"
& $exe ias pack source "<解包后的 Milltina.fbx>" `
  --manager-root "D:\Modding\HD2ModManager" `
  --game-data "d:\program files (x86)\steam\steamapps\common\Helldivers 2\data" `
  --output "<新目录>" `
  --ias "<解压后的 Generator.zip 目录>" `
  --aqsdk "D:\Modding\HD2ModManager\ias\dependencies\aqsdk-86b7252" `
  --texconv "D:\Modding\HD2ModManager\third_party\hd2sdk\deps\texconv.exe" `
  --body-archive d2fde496226be96f --helmet-archive 59d238094a164c88 `
  --name "VRC Milltina Test" --rig-gender female --auto-ias-physics --json
```

关键坑与实测结果：

- **`--body-archive` / `--helmet-archive` 必须传归档 hex 键**（`DP-8`：`d2fde496226be96f` + `59d238094a164c88`；`UF-16`：`19b5a68e61d7a9d7` + `fb025c06b0408e5f`，可用 `python -m skyrim_to_hd2 list-ias-armors` 查）；传 `.patch_0` 全路径会报「不在绑定目录与当前游戏数据的交集中」。
- 直接吃原始 VRChat zip 会报「需包含一个可选定的人形模型，找到 8 个」（zip 内含 `FC_*` / `Kisekae/` 变体），须先解包并喂单个 FBX（同目录需带 PNG 贴图）；`assimp.dll` 需按上方方式加进 `PATH`；`--ias` 指向 `HD2ArmorSystem\HD2IntegratedArmorSystem\ExternalRuntime\Generator.zip` 解压目录（730 个文件，含 `python/python.exe` 与 `runtime_generation`）。
- 输出：`IAS_MainMod.zip`（`d2fde496226be96f.patch_0` 身体归档 + `59d238094a164c88.patch_0` 头盔归档 + `9ba626afa44a3aa3.patch_2` 7 材质/7 贴图条目）+ `IAS_Companion.hd2irpack.zip`（两归档的 `*.rigbin`、`owned_*.isolation.ini`、`mod_group.json`）；`hd2mod import inspect` 为 `manifeststrict`，仅 `ArchiveExtracted`/`ManifestWrapper`/`ManifestStrict` 三条非阻断诊断。`--auto-ias-physics` 对纯 FBX 无效（无 PhysBone 数据，全部 skipped），并提示「输入中没有可编译的 IAS 物理链」。
- 几何规模：身体归档 10 个可见 Unit（6 个去重网格，每 Unit 内嵌 LOD0–3 四层），合计约 `491k verts / 786k tris`；头盔归档 1 个 Unit `162k verts / 224k tris`；多视角预览 `_work/_hd2mod_ias/out_milltina/ias_pack_preview_full.png` 显示为完整角色（含 Milltina 自带连衣裙、靴子、手套、双马尾头发）。
- **与路线 C 的定位差异**：`ias pack source` 把 VRC 模型按自带服装整体转成独立 HD2 角色 Mod（不套天际服装），路线 C 则是把 VRC 身体/头脸当素体穿天际服装（`Cat Walker`）；两者互补，若只是想把 Milltina 原样转进 HD2 直接用 `ias pack` 即可，若要穿天际服装仍走路线 C。

## 9. 备选架构实测：`ias pack` 素体 + 路线 B 套服装（2026-12-15，跑通但未产品化）

> [已产品化 2026-12-15]：本节为当时的实验记录，已正式化为路线 D（`body.preset = "vrc_ias_pack"`），现行流程、修复点与验收指标见第 10 节。

用户提出「能否走 `ias pack` 后像路线 B 一样提取身体再套服装」，实测结论：**可行且已跑通**，链路比路线 C 的手搓 Umeyama+LBS 更短，可复用成熟的路线 B 拟合与导出。

1. **过滤素体 FBX**：Blender 无头导入 `Milltina.fbx`，只保留 `Milltina_body`、`Body`（脸）、`Milltina_hair_*`（5 个头发网格），删除 18 个 `Milltina_cloth_*`/`Milltina_cow_*` 网格后导出（脚本归档在 `tools/experiments/vrc_body_only_strip/make_body_only.py`，原始工作目录 `_work/_hd2mod_ias/body_only/` 同目录放 3 张 PNG），约 10 s。
2. **`hd2mod ias pack source` 素体 FBX**（参数同第 8 节，DP-8 底子）：18.6 s 产出 `IAS_MainMod.zip`（6.6 MB）与 `IAS_Companion.hd2irpack.zip`。身体归档 `d2fde496226be96f.patch_0`：10 个视觉 Unit（躯干/左右臂/左右腿/髋，5 个槽位 × Slim/Stocky 重复）+ 12 个 4 顶点备用槽位；头盔归档 `59d238094a164c88.patch_0`：1 个 Unit（脸 + 双马尾，约 12.6 万顶点含 LOD）。预览 `_work/_hd2mod_ias/out_bodyonly/preview_bodyonly.png` 为完整 Milltina 素体 + 头 + 双马尾。
3. **按路线 B 目录摆好**（`_work/_hd2mod_ias/base_body_mod/`）：`MilltinaVRC-本体/` 放身体 patch、`MilltinaVRC-头/` 放头盔 patch（路线 B 的 `extra_head_patch` 会自动并进成品）、`MilltinaVRC-材质包/` 放材质 patch（`9ba626afa44a3aa3.patch_2` 改名 `patch_0`）。`resolve_hd2_base_mod` 直接接受 `.patch_0` 绝对路径，能正确识别 10 个视觉身体 Unit + 12 个备用槽位。
4. **路线 B 构建**：复制 `configs/cat_walker_milltina_o3_uf16.json`，改 `body.preset="hd2_mod"`、`body.base_hd2_mod=<本体 patch>`、`hd2.output_mode="native"`、`hd2.auto_import=false`，实跑 1 分 15 秒成功：`77,233v / 122,741t / 154 骨`、16 部件、10 材质、`warnings=[]`、`hd2mod import inspect` 为 `manifeststrict` blocking 0、23 个 Unit；预览 `_work/_hd2mod_ias/test_routeb_out/vrc_iaspack_body_cat_walker_test_preview_hd2.png` 显示 Cat Walker 套在 VRC 素体上且保留了 Milltina 头 + 双马尾。产物在 `_work/_hd2mod_ias/test_routeb_out/`。

实测发现、产品化前要补的点：

- **素体贴图缺失（关键）**：本机 `hd2mod` 1.0.0+526e46c 的 `ias pack` CLI 输出里，材质补丁的 6 个贴图条目 `gpu_data` 只有 16 字节占位（`9ba626afa44a3aa3.patch_2.gpu_resources` 仅 336 字节，DDS 头声明 1024×1024 BC7 但无像素数据；身体/头盔 `gpu_resources` 也恰好只等于各 Unit 几何之和），路线 B 成品里对应 7 个贴图条目仍是 16 字节（其余 39 张 Skyrim 服装贴图为 4 MB 正常）→ 实机素体/脸/发会变灰。需用路线 C M1 已有的 VRC 材质编译链（PNG→BC7 DDS→`MaterialCompiler`）自行编译素体/脸/发材质替换占位条目，或核对 GUI 转换路径是否带贴图。
- **头盔统计**：`resolve_hd2_base_mod` 的 `helmet_units` 只统计本体 patch（日志显示 `0 helmet`），但 `-头` 补丁的头盔 Unit 实际被 `_merge_base_units_stage` 并入成品且预览可见；需把 `-头` 的 Unit 也计入 helmet 统计。
- **`detected_armor_code=None`**：Unit 是 ias pack 新发布的 ID，无法反推目标护甲，配置里 `hd2.ias_armor` 必须显式写 `UF-16`/`DP-8`（不走 cross-armor retarget 分支）。
- **素体 FBX 过滤**：须先剔除 VRC 自带服装/配饰网格，否则会被 ias pack 并进身体 Unit；产品化时可放进 `vrc_worker.py` 作为 `vrc_strip_meshes` 步骤。

## 10. 路线 D 正式化：`ias pack` 素体 + 路线 B 套服装（2026-12-15 完成）

第 9 节的实验已产品化为 **路线 D**（`body.preset = "vrc_ias_pack"`）：新增 `skyrim_to_hd2/vrc_ias_pack.py`（`run_vrc_ias_pack_pipeline`），`pipeline.run_pipeline` 在 `preset == "vrc_ias_pack"` 且 `body.vrc_fbx` 非空时优先于路线 B 分流。本地配置 `configs/vrc_iaspack_milltina_cat_walker_uf16.json`（`UF-16`、`output_mode="both"`、`auto_import=false`）。第 9 节列出的四个缺口全部补齐：占位贴图改为编译真实 VRC 材质、`-头` 补丁 Unit 计入头盔统计、显式 `hd2.ias_armor` 查归档键、FBX 过滤内置为 `vrc_worker.strip_vrc_fbx`。

### 10.1 流程（`run_vrc_ias_pack_pipeline`）

1. **VRC 源与选网格**：`resolve_vrc_source` + `run_vrc_import`（全量 manifest）→ `select_vrc_meshes_for_ias` 按 `vrc_mesh_map` 选 body/head/hair；`hair` 留空时只按**网格名**含 `hair` 自动补（不按材质名扩散，避免 `Milltina_cow_ears` 之类配饰被并进头盔 Unit）。Milltina 实测选 7 网格（`Milltina_body`、`Body`、`Milltina_hair_base/front/front_side/side/twintail`），剔除 18 个。
2. **FBX 过滤**：`vrc_worker.strip_vrc_fbx`（Blender 无头 `strip` 子命令：移除未保留 mesh 后以 `object_types={"ARMATURE","MESH"}` 重导出）→ `_work/<name>/vrc_body_fbx/<stem>_body_only.fbx`；每个角色复制一张对应 PNG 到 FBX 同目录，`texconv` 转 BC7 DDS 供第 5 步编译材质。
3. **`hd2mod ias pack source`**：`_run_ias_pack` 自动准备运行环境——`_ensure_generator_dir` 从 `paths.ias_root/ExternalRuntime/Generator.zip` 解压 `_work/<name>/_ias_generator`（可用 `body.vrc_ias_generator_dir` 覆盖），`_find_assimp_dir` 取 `%LOCALAPPDATA%\Temp\.net\hd2mod\*\assimp.dll` 最新目录并**以 Windows 路径前置进子进程 `PATH`**（`os.pathsep`；Git Bash 下 POSIX 写法会报 `Error loading unmanaged library ... assimp.dll`），`_find_aqsdk_dir` / `_find_texconv` 定位管理器自带依赖；`--body-archive`/`--helmet-archive` 由 `list_ias_armors` 按显式 `hd2.ias_armor` 查 hex 键（`UF-16`：`19b5a68e61d7a9d7` + `fb025c06b0408e5f`），`--rig-gender` 取 `body.vrc_ias_rig_gender`（默认 `female`），`--json` 结果写 `ias_pack/ias_pack_result.json`。约 22 s 产出 `IAS_MainMod.zip` 与 `IAS_Companion.hd2irpack.zip`。
4. **定位补丁**：解压 `IAS_MainMod.zip` → `_locate_ias_outputs` 按归档 hex 找出 `body` / `head` / `material`（`9ba626afa44a3aa3.patch_*`）三个 patch。
5. **编译真实 VRC 材质**：`compile_vrc_role_materials` 按 body/head/hair 三个角色复用路线 C 的 `MaterialCompiler` + `build_source_rig_and_retarget` + `compile_source_model` + `write_vpk` + `run_vpk2patch`（`--id-namespace <name>_vrc_body`；`vrc_cfg` 关闭 `material_profile`/`auto_material_presets`/`zero_prereq_presets`/`bake_facetint`），从 `sections.json` 的 `sourceMaterial → materialId` 得到 `Milltina_body → vrc_body_vrc_body`、`Milltina_face → vrc_head_vrc_head`、`Milltina_hair → vrc_hair_vrc_hair`，连同 `9ba626afa44a3aa3.patch_1` 条目与头一起返回。
6. **重写 Unit 材质绑定表**：Unit TOC `0x70` → `u32 count` → `count × u32` 索引（忽略）→ `count × u64` 材质 ID（`off+4+4*count`）；`_rewrite_unit_material_ids` 等长原地替换。身体 Unit 引用 1 个占位材质，头盔 Unit 引用 5 个占位材质（20 槽 = 4 LOD × 5）。占位材质旧 ID 不是源名哈希，改按**头盔 Unit LOD0 各材质段三角数**分类（`_classify_head_slots`）：
   - `_unit_lod0_sections` 复用 `extract_hd2_patch_unit_meshes` 的解码偏移（stream info `0x5C`、`n_comp@+328`、`n_verts/stride@+352`、`n_idx/idx_type@+392`、`v_off/i_off@+416`，组件记录 20 B，格式尺寸 `{0:4,1:8,2:12,3:16,4:4,24:16,28:4,29:4,30:4,33:4,35:8}`；mesh table `0x64`；MeshInfo `lod@+56`、`stream@+60`、`nsec@+120`、`sec_off@+124`；section 24 B `<6I>` = `(mat_slot, v_off, v_cnt, i_off, i_cnt, group)`）。
   - 与 `vrc_import` 的 `tri_mat`/`mats`（per-(mesh,material) 与 per-material 三角数）精确或 `max(4, 2%)` 容差匹配；与身体共享的旧 ID 归 `body`；未匹配回退包围盒宽度（`> 0.22 m` 归 hair，否则 face）并记 warning。
   - Milltina 实测：`16846 → Milltina_face`、`5717 → Milltina_face_alpha`、`78 → body`（共享）、`19974 → hair`（twintail/base/side/front_side）、`1218 → Milltina_hair_alpha`。
   - 分类器角色名是 `"face"` 而编译角色键是 `"head"`，映射写 `role_target_ids.get("head" if role == "face" else role)`；共重写身体 48 处 + 头盔 20 处绑定。
7. **按路线 B 摆基底**：`_stage_base_mod` 写 `_work/<name>/vrc_ias_base/<name>_VRC-本体/<body>.patch_0`、`-头/<helmet>.patch_0`（经 `write_patch_triad` 写回重写后的 Unit）与 `-材质包/9ba626afa44a3aa3.patch_0`（编译材质条目 + header）。
8. **路线 B 构建**：派生 `rb_cfg`（`preset="hd2_mod"`、`base_hd2_mod=<body patch>`、`base_hd2_material_mod=<材质包 patch>`、`ias_armor=<显式护甲>`）→ `run_hd2_base_mod_pipeline(rb_cfg)`；把路线 D 的 logs/warnings 前置进 `report.hd2_logs`/`report.warnings` 并重写 `build_report.json`，另写 `vrc_ias_pack_report.json`（`route`/`elapsed_sec`/`selection`/`stripped_fbx`/`ias_pack`/`armor`/`vrc_materials`/`staged_base_mod`/`logs`/`warnings`）。

### 10.2 配套代码改动

- `skyrim_to_hd2/hd2_base_mod.py`：抽出 `_classify_units_via_hd2mod(cfg, patch_path)`；`resolve_hd2_base_mod` 对 `extra_head_patch` 也调用它并把 `-头` 补丁的 Unit 计入 `helmet_units`（修复原日志 `0 helmet`）。
- `skyrim_to_hd2/vrc_worker.py`：新增 `strip_vrc_fbx` / `_blender_strip` 与 Blender `strip` 子命令。
- `skyrim_to_hd2/config.py`：`BodyConfig` 增 `vrc_ias_generator_dir`（默认空，自动解压 `Generator.zip`）、`vrc_ias_rig_gender`（默认 `female`）。
- `skyrim_to_hd2/pipeline.py`：`run_pipeline` 新增 `vrc_ias_pack` 分流（先于 `hd2_mod` 分支）。
- `tests/test_vrc_route.py`：新增 `VrcRouteDTests` 6 项（按名称自动补 hair 不按材质扩散、Unit 材质表与等长重写、按三角数分类头盔槽位、包围盒回退记 warning、源材质三角数候选、路线 D 配置字段与分流），该文件共 27 项；全量 `pytest` **174 passed / 6 skipped**。

### 10.3 验收（`out/vrc_iaspack_milltina_cat_walker/`，`UF-16`，`both`）

- 全流程 **166.6 s**（`ias pack` 约 22 s）。
- 几何 `77,233v / 122,741t / 216 骨（62 jiggle）/ 16 部件 / 10 服装材质`；`culled_body_triangles = 0`。
- 材质：`vrc_body_vrc_body`（4 MB BC7 albedo）、`vrc_head_vrc_head`、`vrc_hair_vrc_hair`；仅 VRC 法线/辅助贴图为 16 字节（与路线 C 一致，与服装共用）。原生包 86 条目、19 Unit、13 材质、52 贴图，3 个 VRC 材质分别被引用 52 / 8 / 8 次。
- 校验：`ias_validation.ok=True`、`ias2_validation.ok=True`、`inspect2=ready`；`*_native.zip` / `*_ias2.zip` / 中间 patch 的 `hd2mod import inspect` 均 `manifeststrict`、blocking 0。唯一 warning 为 `ias pack: 输入中没有可编译的 IAS 物理链，配套包仅包含骨架和绑定。`
- 产物：`vrc_iaspack_milltina_cat_walker_UF-16_ias2.zip`（51.1 MB）、`vrc_iaspack_milltina_cat_walker_UF-16_native.zip`（36.2 MB）、预览图与两份报告。
- 注意：`ias pack` 吃 zip 输入虽可跑通但贴图仍为占位，正式路线只喂过滤后的单个 FBX；`*.hd2irpack.zip` 的 `import inspect` 报 `heuristicfolder blocking 1 (NoImportablePayload)` 属预期（irpack 不是可导入模型包），交付门只检查 `*_native.zip` 与 `*_ias2.zip`。

### 10.4 备用素体基座（`vrc_base_only` + `source/vrc_bases/`，2026-12-15）

为后续任意服装预留多个 VRC 素体，路线 D 增「只做基座、不套服装」模式：配置 `body.vrc_base_only = true` + `body.vrc_base_out_dir`（本仓库 `D:/Projects/SkyrimToHD2/source/vrc_bases`），`pipeline.run_pipeline` 在 `vrc_ias_pack` 分支内转调 `run_vrc_ias_base_pipeline(cfg)`。该函数复用 `_prepare_vrc_ias_base`（第 10.1 节步骤 1–5）后跳过 `run_hd2_base_mod_pipeline`，把暂存的 `<name>_VRC-本体/-头/-材质包` 复制到 `<vrc_base_out_dir>/<name>/`，写 `vrc_base_report.json`（含 `vrc_archive`、`selection`、`armor`、`vrc_materials`、`base_files`、`warnings`），`out/<...>/build_report.json` 同步记录 `vrc_base_dir` / `vrc_base_files`；`source/vrc_bases/index.json` 汇总全部基座。

配套改动：

- `vrc_worker.resolve_vrc_source` 支持 `.7z`：经 `7z.exe`（优先 `HD2ModManager\bin\third_party\7zip\7z.exe`）仅解出 `*.fbx`/`*.png`/`*.txt` 到 `_work/<name>/vrc_source/<archive>/`；加密包用 `body.vrc_archive_password`（`-p<pw>`），未给密码时以 `stdin=DEVNULL` 防挂起并抛清晰 `ValueError`。贴图根目录回退为解包根递归找 PNG，适配 `FBX/` 与 `Textures/` 分离的包结构。
- `vrc_worker.match_texture_for_material` 跳过辅助贴图（路径含 `Mask`/`Normal`/`Clipping`/`UV` 等目录，或文件名含 `normal`/`mask`/`outline`/`rimlight`/`matcap`/`ao`/`light` 等词元），无主候选时才回退全量；避免 `Mask/Hair_Alpha_Cian.png` 抢过 `Textures/Another_1/PNG/Hair_cian_Another_1.png`。
- `vrc_worker.strip_vrc_fbx` / `_blender_strip` 增 `bone_rename`（配置 `body.vrc_bone_rename`，旧名→新名字典）：过滤网格后先把顶点组按映射改名，再对每个 `ARMATURE` 进 EDIT 模式改骨名（只改映射命中的骨，手指等其余骨不动），返回 `renamed_bones`。用于骨架命名不是 `ValveBiped.Bip01_*` 的 VRC 模型：`hd2mod ias pack source` 的骨架识别候选表固定为 `ValveBiped.Bip01_` + `Pelvis/Spine/Spine2/Spine4/Neck1/Head1/L_Clavicle/L_UpperArm/L_Forearm/L_Hand/R_*/L_Thigh/L_Calf/L_Foot/L_Toe0/R_*`（手指 `thumb/index/middle/ring/pinky`），缺骨时报 `骨架识别把握不足。左前臂：缺少候选骨 ValveBiped.Bip01_L_Forearm …`。
- `vrc_worker.strip_vrc_fbx` / `_blender_strip` 增 `shape_keys`（复用 `body.vrc_shape_keys`，`{形态键名: 值}`）：过滤网格后按 `basis + Σ (key − basis) × value` 把请求的非零形态键烘进顶点坐标并 `shape_key_clear()` 清键，保证 `hd2mod ias pack source` 读到调整后的静态几何；请求的键在保留网格里一个都没命中时抛 `ValueError`（提示用 `list-vrc-meshes --json` 查 `shape_key_names`），`_strip_result.json` 记录 `shape_keys_applied` / `missing_shape_keys`。
- 新增配置 `configs/vrc_base_milltina.json`、`configs/vrc_base_cian.json`、`configs/vrc_base_airi.json`（目标护甲 `UF-16`，`preview.enabled=false`）。

已生成基座（`source/vrc_bases/`，均 `resolve_hd2_base_mod` 识别为 19 Unit = 10 视觉身体 + 8 备用 + 1 头盔，材质包与 `-头` 自动发现）：

| 基座 | 源 | 选网格（body / head / hair） | 耗时 | 材质角色 | 备注 |
| --- | --- | --- | --- | --- | --- |
| `milltina` | `Milltina_ミルティナ__ver1.01.1.zip` | `Milltina_body` / `Body` / 5 个 `Milltina_hair_*` | 47.7 s | `Milltina_body`→`vrc_body_vrc_body`、`Milltina_face`→`vrc_head_vrc_head`、`Milltina_hair`→`vrc_hair_vrc_hair` | 唯一 warning 为 ias pack 无物理链提示 |
| `cian` | `Cian_PC_v1.1.2_by_septem47.7z` | `Body_Base` / `Body` / `Hair` | 50.5 s | `Body`→`vrc_body_vrc_body`（body+head 共用 `Body_cian_Another_1.png`）、`Hair`→`vrc_hair_vrc_hair` | 选 `Textures/Another_1/PNG` 配色；头盔 `0x218bc6615d032c20`（5254 tris）按最近三角数近似到 `Body:Body` 记 warning，5 个头盔占位材质全部映射；剔除 19 个自带服装/配饰网格。**2026-12-15 21:44 按 `vrc_shape_keys={"Breasts_big": 1.0}` 重建**（日志 `Applied VRC shape keys: Breasts_big=1`；体型变化后头盔占位材质哈希变为 `0x97311a2d54ef7af1`，仍 5254→5290 tris 近似到 `Body:Body`；19 Unit = 10 视觉 + 8 备用 + 1 头盔） |
| `airi` | `Airi Ver1.01.7z`（7zAES 加密包，密码填 `vrc_archive_password`） | `Body all` / `Body` / 5 个 `Hair_*`（`ahoge`/`back`/`bangs`/`half twin tail`/`side hair`） | 33.5 s | `Body all`→`vrc_body_vrc_body`（`Body all.png`）、`Body`→`vrc_head_vrc_head`（`Body.png`）、`Hair`→`vrc_hair_vrc_hair`（`Hair.png`） | 骨架名非 ValveBiped（`Left elbow`/`Left leg` 等），`vrc_bone_rename` 重命名 21 骨后 `ias pack` 通过（保留 7 网格 / 移除 14 网格）；4 个头盔占位材质按三角数分类：`0xe89488fe2bde2c8d`（10968 tris）→face、`0x0ccb7a0b183c002c`（3944 tris）→face、`0x61e691172a2bba7e`（140 tris）→body、`0xfce0b8cafd1e8381`（13868 tris）→hair；48 身体 + 16 头盔绑定重写；唯一 warning 为 ias pack 无物理链提示 |

### 10.5 VRC 形态键（快捷调整体型）与路线 D 支持（2026-12-15）

VRChat 模型常见的「快捷调整」（胸部大小、腰臀、高跟/裸足、衣服开关等）全部来自 FBX 自带的 **Shape Keys / Blendshapes**：建模时把「基准网格 + 每项调整的顶点偏移」一起导出，Unity 里拖 Blendshape 滑块即可预览；游戏内则是 Expression Parameters（float，`0..1`）+ FX Layer Animator（驱动对应 Blendshape 的权重）+ Expressions Menu 的 Radial Puppet，通常由 Modular Avatar / VRCFury 之类工具自动生成。本项目两条 VRC 路线都在构建期把选中的形态键**烘焙成静态顶点**，HD2 Unit 本身没有 morph target，因此不支持游戏内实时拖动滑块，但改配置里的数值重跑即可（基座构建 33–51 s；完整路线 D 会在基座之后自动重新拟合服装）。

- 路线 C（`vrc_fbx`）：`body.vrc_shape_keys` 在 `vrc_worker._blender_import` 里设置 `key_block.value` 后取 evaluated mesh 烘焙（原有能力）。
- 路线 D（`vrc_ias_pack`，含 `vrc_base_only`）：`_prepare_vrc_ias_base` 把 `body.vrc_shape_keys` 传给 `strip_vrc_fbx` → `_blender_strip` 在过滤网格后把请求的非零键按 `basis + Σ (key − basis) × value` 烘进顶点坐标并清除形态键（`ias pack` 只读静态几何，FBX 里的 morph 通道会被忽略）；键名必须与 FBX 完全一致（含括号说明，如 `Breasts_Gather_1 (use with big)`），未命中会直接报错并提示 `list-vrc-meshes --json` 的 `shape_key_names`（manifest 现已输出完整键名表）。

三个备用基座身体网格自带的可调键（`list-vrc-meshes` / `vrc_import_manifest.json` 实测）：

| 基座 | 身体网格（键数） | 体型/胸部相关键 |
| --- | --- | --- |
| `milltina` | `Milltina_body`（50） | `Breasts_Flat`、`(No bra)Breasts_Small`/`Breasts_Cow`、`(Wear bra)Breasts_Normal`/`Breasts_Big`/`Breasts_Cow`、`Nipple_*`、`Belly_Big`、`Waist_wide`、`Thigh_small`、`Foot_heel`/`Foot_heel2`、`Fingers_thick`/`Finger_sharp`、`Nail_cat claw`；另有 `Shrink_*`（按 VRC 服装部位收缩素体，非体型键） |
| `cian` | `Body_Base`（46） | `Breasts_big`、`Breasts_small`、`Hutomomo`（大腿）、`Finger_size`、`Highheels`、`Neck_long`；另有 `Cian_*`/`Mafuyu_*` 服装开关与 `Shoulder_OFF_L`…`Toe_OFF_R`（Mesh_OFF 隐藏部位） |
| `airi` | `Body all`（69） | `Breasts_Big`、`Breasts_Small`、`Breasts_Flat (use with small)`、`Breasts_Gather_1 (use with big)`、`Breasts_Gather_2 (use with big)`、`Nipple_*`、`Waist_Corset`、`Waist_Thick`、`High heels_ON`/`OFF`/`Toe`、`Nail_*`/`Toenail_*`；`Body`（脸，584 键）为表情/眨眼/口型，不建议在素体基座里开启 |

用法示例（`configs/vrc_base_airi.json` 的 `body` 段）：

```json
"vrc_shape_keys": {"Breasts_Big": 1.0, "Breasts_Gather_1 (use with big)": 1.0}
```

实测（Airi 探测构建，未覆盖 `source/vrc_bases/airi`）：`Breasts_Big=1.0` 使 `Body all` 的 2470/18050 顶点移动，平均 3.31 mm、最大 36.11 mm，包围盒前向（Blender `-Y`）从 `-0.124 m` 变 `-0.152 m`；叠加 `Breasts_Gather_1 (use with big)=1.0` 可进一步聚拢；完整 `vrc_base_only` 构建日志出现 `Applied VRC shape keys: Breasts_Big=1, Breasts_Gather_1 (use with big)=1`，产物结构与默认基座一致。注意 Milltina 的 `(No bra)*` 与 `(Wear bra)*` 是互斥分支，同开会叠加变形；`Shrink_*` / `Mesh_OFF` / `Body_Delete` 类键用于隐藏 VRC 自带的穿衣部位，与本项目 Skyrim 服装的 Blender 贴合无关，默认不要开。

**在 Blender GUI 里先调体型**：打开 `out/vrc_bases/<name>/_work/vrc_body_fbx/<Name>_body_only.fbx`（已过滤掉 VRC 服装、保留形态键；Milltina 身体网格 `Milltina_body`、Cian `Body_Base`、Airi `Body all`），选中身体网格后在「物体数据属性 → 形态键」拖值（0–1 可叠加，按 `(use with ...)` 说明组合）；调好后在 Blender 脚本区运行 `tools/blender_dump_vrc_shape_keys.py`，它会把非零键值以 `{键名: 值}` JSON 复制到剪贴板（同时写 `%TEMP%/vrc_shape_keys.json`），粘贴进配置 `body.vrc_shape_keys` 后重建基座（`python -m skyrim_to_hd2 build -c configs/vrc_base_<name>.json`，33–51 s）或完整路线 D 配置即可。`*_body_only.fbx` 保留全部形态键（Milltina 身体 50 / 脸 738 / 发型 2–5；Cian 46 / 223 / 3；Airi 69 / 584 / 3–13），与原始 FBX 调参等价。

### 10.6 彩色 HD2 预览 + 路线 C 接入 VRC 服装（Airi × White Board，2026-12-15）

**彩色预览**：`hd2_bridge.extract_hd2_patch_unit_sections(cfg, patch_file)` 从 post-vpk2patch 的 `9ba626afa44a3aa3.patch_0` 里解每个 Unit 的 LOD0 mesh sections（`<6I>` = `(mat_slot, sv_off, sv_cnt, si_off, si_cnt, grp)`）与 `uv` 流（`vec2_float` / `vec2_half`），`patch_section_material_names(patch_file)` 读同目录 `sections.json` 的 `materialId → sourceMaterial`（编译材质名）；`preview.render_hd2_textured_preview_sheet(sections, materials_by_id, out, panel_size, flip_v=False)` 用 `_sample_part_tri_colors` 在三角 UV 质心采 `CompiledMaterial.diffuse_rgba`（alpha<16 丢弃）后交给 `_ModernglSheetRenderer(coord_mode="hd2")` / `_render_panel_cpu` 出 2×2 四视图（Front / Back / Side / Upper Body & Hands）。`pipeline._render_hd2_post_retarget_preview(..., compiled_materials=...)` 有材质时走彩色图，否则回退旧调色板图；路线 C 已传入。实测旧产物 31 个 section、13 个材质名全部解析成功。

**路线 C 扩展**：`body.vrc_outfit_fbx`（+ `vrc_outfit_avatar` / `vrc_outfit_color` / `vrc_outfit_meshes` / `vrc_outfit_exclude_meshes` / `vrc_outfit_materials`）非空时 `run_vrc_fbx_pipeline` 不再读 Skyrim NIF 服装：`vrc_worker.resolve_vrc_outfit_source` 解 `.rar`（7z 列成员，按 avatar 过滤 `*_<Avatar>_v*.zip` 与共享 `*Material*.zip`，解 zip 再解 `.unitypackage` 到 `<work>/vrc_outfit/<archive>_<digest>/unpacked/`，按源路径+size+mtime+avatar 缓存避免重复删除触发 safe-delete 阈值）；`resolve_vrc_outfit_materials` 按 color 选 prefab，精确 `.mat` → prefab GUID 引用（`Glasses`/`Lens`）→ 模糊名 → 模糊贴图，无 `_BaseMap` 的用 `_BaseColor` 生成纯色 PNG，alpha≤0.05 跳过。`_build_vrc_outfit_parts` 按 (mesh, material) 拆子集、`expand_mesh_by_uv` 翻 V、用 `extend_vrc_warps` 后的 warp 表做 LBS 与调色板映射，每个材质槽用 1 三角形合成 `NifShape` 走 `vrc_compiler.compile_shape_material(..., "vrc_outfit")`（重名退 `vrc_outfit2`）。`vrc_fit_body` 对 VRC 服装不执行，`has_boots` 仅来自 Skyrim 服装。

**骨架修正**：`vrc_skeleton` 增 `VRC_BONE_NAME_ALIASES` / `canonical_vrc_bone_name` / `canonical_bone_dict`（`Left arm`→`Upper_arm_L`、`Left leg`→`Upper_leg_L`、`Thumb_Proximal_L`→`Thumb Proximal_L`、`breast_L`→`Breast_L`、`Twist elbow_L`→`Upper_arm_Twist_L` 等）；无 humanoid 对应的配饰骨（`Hair`/`Bangs.*`、`White Board_*`）改为**克隆最近已映射祖先的完整 warp**（rotation/src_head/dst_head，`hd2_bone`=祖先骨），不再用单位旋转——之前 Head 骨 warp 带朝向修正而刘海只做全局对齐，导致头顶变秃。`extend_vrc_warps(warps, outfit_bones)` 把同规则应用到服装 FBX 骨架。

**实测（`configs/vrc_airi_white_board.json`，Airi 素体 `source/vrc_bases/airi_src` + `White_Board.rar` Airi/White，`UF-16`，`native`）**：

- 构建 38–49 s；`174,236v / 268,855t / 53 骨`；27 个 `VRC_Outfit_*` 部件（13 个服装网格 × 材质子集：Belt/Chest/Dress/Earring/Glasses/Gloves/Jacket/Knee pad/Leg belt/Name tag/Shoes/Shorts/Socks/Stocking）+ 7 个 VRC 素体部件（Body/Head/5 Hair）；8 个材质（`vrc_body_vrc_body`、`vrc_head_vrc_head`、`vrc_hair_vrc_hair`、`vrc_outfit_outfit_uv1..uv5`；`Glasses` 透明跳过）。
- 材质映射：`UV1`→`UV1_White.png`、`UV2`→`UV2_White1_a.png`、`UV3`→`UV3_White1.png`、`UV4`→`UV4_White1.png`、`UV5`→纯色 `[244,246,255]`、`Glasses`→`Lens/Normal.mat`（a=0）跳过。
- `warnings = []`；`vrc_airi_white_board_UF-16_native.zip` 31.4 MB，`hd2mod.exe import inspect` → `manifeststrict`、blocking 0；彩色预览 `vrc_airi_white_board_preview_hd2.png` 与 Source 预览（1080×720 3×2，含脸部特写）均正常显示白发双马尾、白色外套/短裙/长袜/鞋与刘海。
- 测试：`tests/test_vrc_route.py` 新增 5 项（骨名别名+配饰骨继承+`extend_vrc_warps`、unitypackage 服装解析与材质/纯色/跳过、配置字段、彩色预览着色），全量 `pytest tests -q` **183 passed / 6 skipped**。

### 10.7 路线 C 仅 IAS 轨（VRC 比例自定义骨架）+ 服装配色 `Sax_and_Black`（2026-12-15）

**问题 1（比例不协调）**：`native` 轨会把 VRC 网格对齐到 HD2 写实骨架，预览里 Airi 的动漫头身比被拉成脖子/腰过长、腿偏短。**解决**：`vrc_pipeline` 在 `output_mode in ("both","ias")` 且 `vrc_outfit_fbx` 非空且 `rig.ias_custom_skeleton=true` 时改走**仅 IAS 轨**（`vrc_ias_rig.py`）：Source 骨按 VRC 关节比例摆放（warp 近恒等，服装/素体保持 VRC 比例），手臂从 VRC A-pose 用最小弧旋转摆回原版下垂绑定姿态，再生成 63 规范骨的自定义骨架数据交给 `export_ias_dual_packages(..., custom_rig_data=...)` 重写 Unit。条件不满足时记 warning 回退 `native`。`_export_ias_track` 新增 `textured_materials`：合并 `ias_patch_dir` 下全部 `*.patch_0`（身体 + 头盔）的 section 渲染彩色 IAS 预览；`output_mode == "ias"` 时不再渲染 native 后重定向预览。详细契约见 `constraints-and-protocols.md` §13。

**问题 2（服装全白）**：`White` 变体的基础贴图本就近乎全白，且 `resolve_vrc_outfit_materials` 只取 `_BaseMap`/纯色，忽略了 lilToon 的 `_Color` 乘色与 2/3 层（`_Main2ndTex`×`_Color2nd` 走 `_Main2ndBlendMask`、`_Main3rdTex`×`_Color3rd` 走 `_Main3rdBlendMask`）；同时多数 `UV5_*.mat` 没有 `_BaseMap`，所有网格的 UV5 槽都落到 `UV5_White` 的纯色 `[244,246,255]`。**解决**：`vrc_worker._composite_liltoon_material` 按 `lilGetMain2nd`/`lilGetMain3rd`/`lilBlendColor` 公式烘焙 albedo 到 `<work>/vrc_outfit/composited/comp_<mat>_<digest>.png`（缓存命中复用，无 tint/分层直接复用原贴图，无 `_BaseMap` 才走纯色 PNG）。封面图配色对应 `Sax_and_Black`（`UV4_White3.png` 蓝牌/青标签/红星 → `UV4_Sax_and_Black`；`UV5_Sax_and_Black_BaseColor.png` 深色五金+蓝金属；`UV3_Sax_and_Black` 黑内衬/手套/长袜；`UV1_Sax_and_Black` 白外套+灰内衬），配置 `body.vrc_outfit_color = "Sax_and_Black"`。

**实测（`configs/vrc_airi_white_board.json`，Airi 素体 + `White_Board.rar` Airi/`Sax_and_Black`，`UF-16`，`output_mode="ias"`）**：

- 构建约 40 s；`174,236v / 268,855t / 53 骨`；`warnings = []`；`ias_custom_skeleton = true`；日志 `IAS custom VRC skeleton built: shoulder_span=0.226m, arm_len=0.575m, head_z=1.679m, hips_z=1.207m, foot_z=0.153m, ground_shift=+0.0876m, shapes=33`，7 条 `Upgraded IAS Unit … transform_nodes=72, extra_phys=0`。
- 产物：`out/vrc_airi_white_board/vrc_airi_white_board_UF-16_ias2.zip`（`ok=True, inspect2=ready, import=manifeststrict, custom_skyrim_rig=True`）；`_work/` 下 `*_UF-16_patch.zip`、`*.hd2irpack.zip` 与 `*_ias_patch/{19b5a68e61d7a9d7, fb025c06b0408e5f, 9ba626afa44a3aa3}.patch_0`；彩色预览 `vrc_airi_white_board_preview_source.png` 与 `vrc_airi_white_board_preview_ias.png`（1440×1440，2×2 四视图）。
- 材质：`UV1`→`comp_UV1_Sax_and_Black`（白外套 + 灰内衬 + 深色饰边）、`UV2`→`UV2_Sax_and_Black.png`、`UV3`→`comp_UV3_Sax_and_Black`（黑内衬/手套/长袜）、`UV4`→`comp_UV4_Sax_and_Black`（蓝灰带子 + 深色带子 + 蓝牌）、`UV5`→`UV5_Sax_and_Black_BaseColor.png`（深色五金 + 蓝金属）、`Glasses`→`Lens/Blue.mat`（a=0）跳过。对比：`White` 变体五槽几乎全白（`UV5` 为纯色 `[244,246,255]`）。
- 已知差异：官方封面是插画（白外套/白裙/黑内衬/黑带/蓝牌，腿部偏白）；`Sax_and_Black` 实机配色为白外套 + 白裙 + 黑内衬/黑手套/黑长袜 + 蓝灰/深色带子 + 深色五金。prefab 逐 renderer 覆写（如 `Sax_and_Black` 的 Jacket 第 3 槽绑 `UV1_Sax_and_Black`、一个 UV3 网格绑 `UV3_Base`）当前未解析，按槽名解析可能让 Jacket 的 UV5 小五金偏深。
- 测试：`tests/test_vrc_route.py` 新增 `test_resolve_vrc_outfit_materials_composites_liltoon_layers`（`_liltoon_blend` 四种模式、2nd 层遮罩局部替换、纯 `_Color` 乘色、无遮罩 Multiply 全幅生效），全量 `pytest tests -q` **184 passed / 6 skipped**（190 项）。

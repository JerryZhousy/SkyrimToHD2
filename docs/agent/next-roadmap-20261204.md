# 后续可推进事项与技术演进路线（2026-12-04）

> 基线锚点：分支 `refactor/split-stage-functions`，提交 `276ef25`（已落地阶段 1–3：`imagecodecs`、`bethkit`、`moderngl`、`meshopt`、`libigl` 可选加速内核，50 项 `unittest` 全通，路线 A / 路线 B 均通过 IAS DLL 与 `hd2mod import inspect` 严格校验）。

本文档汇总当前可继续推进的工程事项，按**实机闭环 → 架构提速 → 生态扩展 → 工程打磨**分为四档优先级，方便按需取用。

---

## P0：实机验收与核心玩法闭环（最高优先级）

1. **游戏内动态实机复验**
   - 重新导入最新构建的双路线成品（`dark_rebel_self_use` 与 `evilfall_re_b_milltina`），重点实机核验：
     - 路线 B 腋下与肩胸交接处在跨胸持枪、冲刺、飞扑等大动作下是否保持零破皮（验证 `libigl` 表面重心坐标权重锁定的实际手感）；
     - `EvilFall Re` 刚性胸饰胶囊（`phys_breast_l/r`）与前飘带/外套/尾巴的随动是否自然、无 `.mover` 重影；
     - 路线 A 与路线 B 成品的面部、材质、半透 PVC 与高跟踩地表现。

2. **打通 `hd2free_*.difference.ini` 局内可脱穿服装开关**
   - **现状**：IAS 伴随包目前仅生成 `owned_*.isolation.ini` 基础隔离路由，`outfit.toggleable_parts` 在原生包中靠 `"blank"` 变体生效，尚未生成 IAS `hd2free_*.difference.ini` 差分开关。
   - **目标**：在 `skyrim_to_hd2/ias_exporter.py` 与 `skyrim_to_hd2/hd2_base_mod.py` 补齐 `hd2free_*.difference.ini` 生成与校验逻辑，打通 IAS 轨局内可脱穿/可切换配件能力。

3. **评估 `.hd2pose` 角度驱动修型与非头部 `.jslot` 骨骼缩放**
   - 评估在 `ias_exporter.py` / `ias_rig.py` / `hd2_base_ias_rig.py` 接入 `.hd2pose`（`HD2POSE1`）关节角度驱动修型曲线，进一步缓解极限弯肘/深蹲/抬肩时的极端变形。
   - 评估将 `.jslot` 中非 `NPC Head [Head]` 的局部身体节点 `transforms` 与 `bodyMorphs` 按需叠加到 BodySlide 基底之上。

---

## P1：路线 B 性能突破与几何进阶（阶段 3 续篇）

4. **评估路线 B 局部或彻底脱离无头 Blender**
   - **现状**：重型 44 材质服装全链路约 `104~109 s`，其中启动无头 Blender 5.3 + `hd2sdk_ce` 仍占约 `27 s`（主要用其读写 `.unit`、`BVHTree` 笼式拟合和 `DATA_TRANSFER` 4 骨传递）。
   - **演进路径**：
     1. 从 `third_party/hd2sdk_ce/stingray/unit.py` 抽离不依赖 `bpy` 的纯 Python `.unit` 读写层（可与现有 `skyrim_to_hd2/hd2unit.py` 合并增强）；
     2. 结合已引入的 `libigl`（`point_mesh_squared_distance`、`signed_distance`、`barycentric_coordinates`）与 `scipy` RBF，在纯 Python 里实现笼式拟合、防穿模推离与 4 骨权重传递；
     3. 先做混合开关（常规服装走零 Blender 纯 Python 快路径，带 `feetShape` 或复杂封闭高跟靴暂留 Blender 回退），经多套高跟实机对照无退化后再切换默认。

5. **按需评估真实 LOD1 / LOD2 减面（`pyfqmr` / `fast-simplification`）**
   - **现状**：阶段 2 已确认 `pyfqmr 0.5.0` 与 `fast-simplification 0.2.0` 均有 Python 3.14 Windows 预编译 wheel；当前因 `hd2sdk_ce` 使用 `AutoLods=True` 共用 LOD0 缓冲且 `stabilize_unit_lod_and_culling_bounds` 将 `LODStep[0].max_screen_height` 锁至 `10000.0`，未写入异构低模。
   - **后续方向**：若未来多高模同屏存在显存或帧率瓶颈，可研究跨 Unit 边界顶点锁定（保持颈/腕/踝接缝不裂）的保边界减面方案，仅在远距离 LOD 档位启用降模。

6. **Blender 无头进程（如继续保留时）的同步优化**
   - 若短期仍保留 `blender_worker.py` 处理复杂靴型，可排查其启动与 `hd2sdk_ce` 重复解析开支，评估将高频只读基底 Mod 身体/骨架预处理结果缓存到 `_work/` 或共享缓存目录。

---

## P2：阶段 4 生态标准化与新特性拓展

7. **用 `sourcepp`（`vtfpp` / `vpkpp` / `mdlpp`）梳理路线 A 中间资产链路**
   - **现状**：`skyrim_to_hd2/materials.py` 当前手写未压缩 VTF v7.2 RGBA8888 编码（4K 贴图占磁盘较重），`skyrim_to_hd2/source_writer.py` 手写 `.mdl`/`.vvd`/`.dx90.vtx`/`.vpk`。
   - **目标**：先验证 `sourcepp` 在 Python 3.14 Windows 下的 wheel/可用性，评估以 `vtfpp` 输出压缩格式 VTF 缩小 `_work/` 中转体积，并用 `vpkpp` / `mdlpp` 做交叉校验或精简编译器代码（必须守住 `.dx90.vtx` CW `(0, 2, 1)` 绕序与 60k 顶点分块红线）。

8. **引入 `PyNifly`（`nifly`）作为边界校验与 `.hkx` 姿态底座**
   - 当前手写 `nif_reader.py` 已稳定支持 SE/LE NIF，但遇到冷门节点、复杂 `NiController` 或未来想直接读取天际 `.hkx` 动作做姿态对齐（替代/校准默认 A→T-pose 参数）时，可将 `PyNifly`（底层 `ousnius/nifly` C++ DLL）作为只读解析与对照工具。

9. **借助 `filediver` & `Helldivers2-Hashlist` 深化 Stingray 资产解析**
   - 反查原版护甲的材质模板隐藏字段（金属/清漆/双面/次表面）、未知挂点与差分 Unit 结构，为新目标护甲快速适配与 `hd2free_*.difference.ini` 开发提供标准样本。

10. **扩展 `moderngl` 调试预览模式**
    - 在现有 `preview.py` 的 `_ModernglSheetRenderer` 基础上，增加可选 CLI/配置开关输出：**穿模/贴合距离热力图**、**法线朝向诊断色**与**肩腋权重断崖高亮图**，进一步减少依赖进入游戏目检才能发现的问题。

11. **按需补充 `quicktex` / `bc7enc_rdo` 与 `xatlas`**
    - 若未来需要直接在 Python 侧将烘焙贴图（`SkinTone`、`alphaclip` 贴花等）压缩为 BC7/BC5 DDS，可评估 `quicktex`；若后续遇到多岛破损网面自动重拆 UV 打包，再评估 `xatlas-python`（注意确认 Python 3.14 Windows wheel 或本地 MSVC 编译需求）。

---

## P3：工程化收尾与测试健壮性

12. **分支合并与仓库分支整理**
    - 当前主开发均在 `refactor/split-stage-functions` 分支（已包含阶段 1–3 与超长函数拆分全部改动）。待老大实机复验满意后，决定是否合回 `main`、是否推送 `origin`，以及将仓库内现存多套个人调试配置与临时 `_work` / `out/` 做一次盘点清理。

13. **无可选依赖纯回退路径（Fallback）回归覆盖**
    - 目前 `tests/` 在安装了 `imagecodecs` / `bethkit` / `moderngl` / `meshopt` / `libigl` 的环境下默认走加速分支；后续可在 CI 或本地测试中增加一组 mock 禁用全部可选库的对照测试用例，确保纯 `numpy + scipy + Pillow` 零扩展环境下 100% 不退化。

14. **`nif_reader.py` / `hd2_base_mod.py` 可维护性继续拆解**
    - 延续本分支 `split-stage-functions` 的拆分节奏，将体量仍较大的 `hd2_base_mod.py`（116 KB）与 `ias_exporter.py`（91.9 KB）中的独立子阶段继续拆细并补充契约单测。

# 2026-12-08 更新后的自定义材质失效（服装异常高亮）快照

最后更新：2026-12-09。相关代码：`skyrim_to_hd2/native_shader_mat.py`、`materials.py`；临时交付：`out/evilfall_re_b_milltina_compat/`。

## 1. 现象

`evilfall_re_b_milltina` 进游戏后，**面罩、腹部紧身衣、袖子、靴子**等部位整块发白过曝，皮肤、头发与其它走 `vpk2patch` 编译材质的部件正常。用截图逐块取样确认：这些白色区域是材质本身输出白，不是泛光溢出（同一画面里背景与皮肤亮度正常）。

## 2. 取证

| 项 | 12-08 之前 | 现在 |
| --- | --- | --- |
| 半透明乳胶载体 `material 0x26f45179d9fce2b7` | 存在（TOC 2548 B / GPU 4,263,376 B） | **`GameDataAssetNotFound`** |
| 不透明自发光载体 `material 0x8798da02f15ceb89` | 存在（TOC 2372 B / GPU 3,559,640 B） | **`GameDataAssetNotFound`** |
| 材质 TOC 头 `+0` | `288`（我们与旧载体一致） | 当前原版同类材质为 **`290`** |
| 材质贴图槽数 `toc+64` | `12` | 当前原版为 **`13`** |
| 全库最大材质 GPU 体积 | 4.2 MB（我们的载体） | **1.45 MB**（不再有内嵌多 pass 大载体） |
| 我方材质引用的原版贴图（slot4 cutout + slot6..11） | 存在 | 全部 `GameDataAssetNotFound`（同法查询当前原版材质引用则返回 `Ambiguous`，说明查询方式本身有效） |

结论：12-08 把整套材质重新出版了一遍——我们 `native_latex` / `native_anim_emissive` 所依赖的两个「39 block / 119 pass」载体被删除，材质头布局与贴图槽数也变了。我们包内随货发的材质仍指向旧载体里的原版贴图（现已不存在），采样返回白色，于是只有走自定义着色器的部件发白；`gpu=0`（由 `vpk2patch` 现场编译）的部件不受影响。

这也解释了为什么这次发白与 `render_config` 前置包无关：前置包只影响半透队列排序，不改变材质采样。


## 2.1 复核（用户反馈：胸部半透乳胶正常）

按部件逐个对照 `build_report.parts` 后修正了结论：**半透乳胶载体（`0x26f45179`）在 12-08 上仍然可用**，胸前的 `EFR_MainSuit.t__sheer` 正常；发白的全部是走 **不透明自发光载体（`0x8798da02`）** 的 `.l` / `.m` 面片——面罩主体、紧身衣主体、袖子、靴筒都在这一类，它们的顶点数远大于同部件的 `.t` 片（如靴子 `.l` 1584 + `.m` 21955 vs `.t` 1238）。

这些面片走的是 `materials.py` 的 **整面自发光** 分支（`use_uniform_selfillum`，`*.l` 用 `Light B.dds` + `emissive_color` 的霓虹管/灯芯），算出来的强度是 `clip(emissive_mult * 2.5, 1.8, 4.5)`——实测写进材质的是 `2.5`（合并发光分支是 `0.64`）。12-08 的光照/泛光响应变强后，这个量级直接把整面推成纯白并大量泛光；乳胶材质不写 `o5`、也不整面自发光，所以不受影响。

**新增可调项**：`materials.emissive_gain`（默认 `1.0`，CLI `--emissive-gain`）统一缩放上述三个分支算出的自发光强度，便于在新管线下一轮轮调。试验值 `0.2` 会把 `2.5 → 0.5`、`0.64 → 0.128`，其余字节不变（仅 3 个材质的 4 字节浮点变化，可 diff 验证）。

## 3. 临时方案（已产出，未入库）

```powershell
python -m skyrim_to_hd2 build -c configs\evilfall_re_b_milltina.json `
  --no-native-latex --no-anim-emissive --out-dir out\evilfall_re_b_milltina_compat
```

产物 `out/evilfall_re_b_milltina_compat/`：18 个材质全部 `gpu=0`（纯 `vpk2patch` 编译，不再引用旧载体）、`warnings=[]`、`inspect2=ready`、`import=manifeststrict`，几何与旧基线一致（`260,867` 顶点 / `345,281` 三角面）。代价是失去半透乳胶（改回标准 `alpha_blend`/`translucent.material` 观感）与实时自发光动画。

新增 CLI 开关 `--no-anim-emissive`（与 `--emissive-gain`）（`materials.native_animated_emissive = False`），与既有 `--no-native-latex` 配对使用。

**注意**：本次构建 `IAS C++ DLL validation` 被跳过（`IAS Generator.zip or native validator DLL not found`）。IAS 安装目录在 12-08 14:08 被升级过，`ExternalRuntime/Generator.zip` 仍在，但校验 DLL 已找不到；需按新版 IAS 的目录结构重新定位后再跑一次完整交付门。

## 4. 后续（真正的修复）

要把半透乳胶/自发光做回来，必须把自定义着色器迁移到 12-08 的新材质体系：

1. 在游戏里找出新的等价载体（同样带 World/LOD/Thumb/UI 多 pass 的材质），拿到新的 TOC 头布局（`+0 = 290`、13 个贴图槽）与槽位 `usage_hash` 顺序。
2. 重新标定 `cb8`/`cb1`/`cb0` 偏移与 `desired_states` 的状态键值（状态键 `1/10/11/13..94` 的含义可能随管线调整）。
3. 重新验证 DXBC 拼接点（`_splice_world_or_lod_ps` / `_splice_thumb_or_ui_ps` 的寄存器契约）与 `_isolate_carrier_gpu_identity` 的技术描述符重写。
4. 交付门照旧：`d3d11.dll` WARP 12 变体 + `import inspect` + 实机观感。

在那之前，`native_translucent_latex` / `native_animated_emissive` 应视为**在 12-08 上不可用**，构建含半透乳胶的服装时显式关闭，避免产出白色过曝的包。

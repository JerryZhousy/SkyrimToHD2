# 归档：12-08 更新后的自定义材质失效（服装异常高亮）— 已根治并实机复验通过

最后更新：2026-12-09 13:20。相关代码：`skyrim_to_hd2/native_shader_mat.py`、`materials.py`、`config.py`、`cli.py`、`tests/test_native_shader_mat.py`。

> **一句话结论（2026-12-09 13:20 实机复验通过并结案）**：全表面发白/发青的**真实根因已通过 DXBC 反汇编定位**——不是 `Base_color_glow` 全白遮罩（`ne_a6bbbcef3a739650_ems.dds` 原本就是 4.41% 稀疏遮罩），而是 `native_shader_mat.py` `_find_opaque_emissive_hook_span` 把世界着色器（`world b=25..33, p=0`）的 `mul_sat` 操作码误写成了 `0x32`（`MAD`）而非 `0x38`（`MUL`），导致拼接代码提前插入第 398 行 `mad r11.xyz, r7.wwww` 并被第 413–435 行原版 `idata` 完全覆盖回 `TOC_intensity * TOC_color * albedo.a(1.0)` 整面发光；同时修复 `_imm_tokens` 单分量标量立即数编码缺陷（`thumb` `mov r41.z` 吞下一条指令）并将 `emissive_toc_intensity` 默认改回 `0.0`。新包已实机复验通过并替换 `out/evilfall_re_b_milltina` 与 HD2ModManager 库内旧包（`warnings=[]`、`inspect2=ready`、`manifeststrict`、101 项 `unittest` 全通），过程试验包已移至 `D:\待删除\SkyrimToHD2_evilfall_fix_20261209\`。

## 0. 根因复盘与修复（2026-12-09 11:20）

对 `out/evilfall_re_b_milltina` 内 `hipdress_m`（`0xa6bbbcef3a739650`）贴图与 DXBC 像素着色器实测反汇编证伪了先前第 4.4 节与第 6.a 节的推测：

1. **贴图原本就是稀疏的**：`ne_a6bbbcef3a739650_ems.dds`（`hipdress_m`）实测均值 `3.1/255`、仅 `4.41%` 像素 `>20`（来自 `MainBlack.UV_Emissive.dds`）；`ne_a3b0cd63611a407d_ems.dds`（`mainsuit_t`）均值 `7.6/255`、仅 `8.71%` 像素 `>20`；只有纯灯管 `hipdress_l`（`0xa228c4ad1b96175c`）才是全白。
2. **真凶 1（`native_shader_mat.py` `_find_opaque_emissive_hook_span`）**：`world`（`b=25..33, p=0`）目标指令 `mul_sat r0.xyz, r7.yzwy, l(0.007812...)` 的 SM5 操作码是 **`0x38`（`MUL`）**，旧代码误写为 **`0x32`（`MAD`）**。于是拼接点倒退 160 条指令落在第 398 行 `mad r11.xyz, r7.wwww, r13.xyzx, r11.yzwy`，带来双重破坏：
   - 提前覆写 `r7.yzw` 破坏了第 398/407/411 行的底色混色/清漆/金属度；
   - 紧接着第 413–435 行原版逻辑从 `idata` 读出 `TOC 0x02f6dc5b`（`emissive_intensity`）× `TOC 0xc985395a`（`emissive_color`）× `r6.w`（`op_alb.a = 255/255 = 1.0` 全表面），彻底覆写了我们拼接的稀疏动画 `r7.yzw`（且因载体 `cb1[29].w = 0`，第 427 行 `sample t16` 被跳过）。
   - 这完美解释了此前全部实验现象：原包 `toc=0.64` 整面过曝发白 → `emissive020` `toc=0.128` 整面均匀青蓝 → `toc1`（把 `toc` 提高到 `1.0`）画面反而**更亮** → `soft` 只降 `hipdress_l` 未改 `hipdress_m` 故观感不变。
3. **真凶 2（`native_shader_mat.py` `_imm_tokens`）**：`op0 = 2 | ... | (num_comp & 0x3)` 对单分量标量 `(0.0,)` 输出了 `0x4002`（4 分量头）却只写 1 个 dword，导致 `thumb`（`b=0..4, p=4`）中 `mov r41.z, l(0, 0.0, 0x00100072, 35)` 吞掉后续指令；同时 4 分量时 `2 | 3 = 3` 落入非法 `N_COMPONENT`。
4. **修复落点与验收**：
   - `_find_opaque_emissive_hook_span`：`world` 改为匹配 `0x38`（`MUL`）+ `_sat` 位（`bit 13`）+ `dst == r0` + 后 3 条内出现 `exp`（`0x19`）；反汇编实测 `mov r7.yzw, r38.xxyz` 紧贴第 558 行 `mul_sat r0.xyz, r7.yzwy, l(0.007812...)` 之前。
   - `_imm_tokens`：单分量写 `0x4001`（2 dwords），2–4 分量写 `0x4002`（5 dwords）；`thumb` 反汇编恢复干净 `mov r41.z, l(0)`。
   - `config.py` / `materials.py`：`emissive_toc_intensity` 默认改回 `0.0`（对齐原版载体），防止任何未拼接 pass 泄漏 `idata` 全表面自发光。
   - 验证：`python -m unittest discover -s tests -v` **101/101 全通**（新增 SM5 立即数与 `world` 拼接点紧邻 `mul_sat` 回归断言）；`out/evilfall_re_b_milltina_opfix` 全套重建通过（`warnings=[]`、`inspect2=ready`、`manifeststrict`、全部 3 个不透明自发光材质在 `_ias2.zip` 与 `_native.zip` 中 `toc_0x02f6dc5b=0.0`、`world_WARP=True`、`thumb_WARP=True`）。

以下为早期排查过程原始记录（留档）：

## 1. 现象演变

1. 12-08 更新后首次进游戏：面罩 / 腹部紧身衣 / 袖子 / 靴子**整块发白过曝**，皮肤、头发、以及走 `vpk2patch` 编译材质的部件正常。
2. 用户补充「胸部半透乳胶仍正常」后缩小范围：发白只出现在走**不透明自发光载体**的 `.l` / `.m` 面片。
3. 把自发光强度降到 0.2 倍后：不再刺眼，但整件衣服呈**均匀青蓝色**，与更新前的观感不同；继续降到整面分支 0.05 时「没有变化」（原因见 4.3）。
4. 目前状态：亮度问题已可控，**色调/发光范围**未解决。

## 2. 已确认的硬事实（可直接引用，不必重查）

| 项 | 12-08 之前 | 现在 |
| --- | --- | --- |
| 半透乳胶载体 `material 0x26f45179d9fce2b7` | 存在（TOC 2548 B / GPU 4,263,376 B） | **`GameDataAssetNotFound`** |
| 不透明自发光载体 `material 0x8798da02f15ceb89` | 存在（TOC 2372 B / GPU 3,559,640 B） | **`GameDataAssetNotFound`** |
| 材质 TOC 头 `+0` | `288`（旧载体与我们的包一致） | 当前原版同类材质 **`290`** |
| 材质贴图槽数 `toc+64` | `12` | 当前原版 **`13`**（实测有 7 / 12 / 13 / 14 槽多种） |
| 材质 GPU 段版本 | `179`（`_parse_and_verify_gpu_blocks` 的期望值） | **新材质版本不是 179**，现有解析器直接抛 `Unsupported Stingray GPU material version` |
| 全库最大材质 GPU 体积 | 4.2 MB（我们的载体） | **1.45 MB**（不再有内嵌多 pass 的大载体） |
| 我方材质引用的原版贴图（slot4 cutout + slot6..11） | 存在 | 全部 `GameDataAssetNotFound`（同法查询当前原版材质引用返回 `Ambiguous`，证明查询方式有效） |
| IAS 离线校验器 | `Runtime/**/hd2ias_native_bridge_pluginw64_release.dll` | 随运行时部署，IAS 2.0 不装 → **不适用**（已改为报 `n/a`） |

**但要注意反例**：乳胶载体虽然也被删了，可它编出来的材质在 12-08 上**仍然正常显示**。所以「载体被删」本身不足以解释发白，引擎仍然吃旧格式字节码。

## 3. 材质分支与部位对应（排查起点）

`build_report.parts` 里每个 shape 的顶点数说明谁是主体面：

| 部位 | 主体面 | 材质分支 | 12-08 后 |
| --- | --- | --- | --- |
| 胸前 `EFR_MainSuit.t__sheer` | `.t` 1757 | 半透乳胶（`0x26f45179`） | **正常** |
| 靴子 | `.l` 1584 + `.m` 21955（`.t` 仅 1238） | 不透明自发光（`0x8798da02`） | 发白/发蓝 |
| 紧身衣 | `.l` 9349 + `.m` 37253 | 同上 | 发白/发蓝 |
| 面罩 | `.l` 330 + `.m` 8394 | 同上 | 发白/发蓝 |
| 袖子（`EFR_Jacket.j*`） | 各 9969 | 同上 | 发白/发蓝 |

自发光强度在 `materials.py` 里分三支算出（都是**烘焙进 HLSL** 的常量）：

- 整面自发光 `use_uniform_selfillum`（无发光遮罩）：`clip(emissive_mult * 2.5, 1.8, 4.5)` → 实测 `2.5`
- 合并发光 `merged_glow_mask`：`clip(max(merged_mult,1)*0.16, 0.40, 0.75)` → 实测 `0.64`
- 其余（贴花/镂空）走 `native_cutout_emissive`，同一份 `emissive_intensity`

## 4. 关键结论与被证伪的假设

1. **与 `render_config` 前置包无关**：前置包只影响半透队列排序，不改变材质采样。
2. **「双重相乘」被证伪**：强度既烘焙进 HLSL，又写进材质 TOC 变量 `0x02f6dc5b`。曾假设 12-08 开始认这个变量（2.5² = 6.25 过曝），于是把 TOC 变量改成中性 1.0（提交 `7d2d3c7`）。结果画面**更亮**——说明 TOC 变量不参与乘法，亮度只跟烘焙值走。TOC 变量现在固定写 1.0（无害，但也无用）。
3. **`soft` 构建「没有变化」的原因**：`emissive_gain_uniform` 只作用于 `hipdress_l`（整面分支），而覆盖面积最大的是 `hipdress_m` / `breasttoy_m`（合并发光分支），那一支当时仍是 0.128，所以看不出差别。
4. **贴图实测（这是继续排查的关键）**：

   | 贴图 | 实测 |
   | --- | --- |
   | `MainBlack.UV_Base_color.dds` | 近黑：均值 RGB ≈ 4.7 / 4.0 / 4.4，中位数 3 |
   | `MainBlack.UV_Base_color_glow.dds` | **整张全白**：均值 255 / 172 / 255，100% 面积点亮 |
   | `MainBlack.UV_Emissive.dds` | 只有 **1%** 面积点亮（均值 2.2） |

   即：底色本来是对的（黑），整面发光来自「全白的 glow 遮罩 + 青色 `emissive_color`」，真正的细线图案在 `Emissive.dds` 里没被用上。12-08 之前自发光更多表现为泛光，整面只是淡淡一层；12-08 之后直接叠到表面色，0.64 / 2.5 的量级就变成整片青蓝。

## 5. 迭代记录（按时间顺序，全部未入库）

| 目录 | 参数 | 结果 |
| --- | --- | --- |
| `out/evilfall_re_b_milltina` | 原基线（12-07 构建） | 发白过曝 |
| `out/evilfall_re_b_milltina_compat` | `--no-native-latex --no-anim-emissive` | 18 材质全部 `gpu=0`；不白，但**失去乳胶与自发光**（兜底方案） |
| `out/evilfall_re_b_milltina_latex_only` | `--no-anim-emissive` | 保留乳胶，自发光改静态；用户未测 |
| `out/evilfall_re_b_milltina_emissive020` | `--emissive-gain 0.2` | 「没那么亮，但整件还是蓝」 |
| `out/evilfall_re_b_milltina_toc1` | 默认（TOC 变量 1.0，烘焙 2.5） | **更亮**，证伪双重相乘 |
| `out/evilfall_re_b_milltina_nouniform` | `--emissive-gain 0.25 --emissive-gain-uniform 0.0` | `hipdress_l` 退回标准材质；用户未测 |
| `out/evilfall_re_b_milltina_soft` | `--emissive-gain 0.2 --emissive-gain-uniform 0.1` | 「还是蓝，没有变化」（见 4.3） |
| `out/evilfall_re_b_milltina_g05` | `--emissive-gain 0.05` | 合并发光 0.032 / 整面 0.0025；**待测** |

所有构建均：`warnings=[]`、`inspect2=ready`、`import=manifeststrict`、`validated=n/a`，几何不变（`260,867` 顶点 / `345,281` 三角面 / 198 骨）。

## 6. 下一步候选（按优先级）

**a. 把自发光遮罩从 `Base_color_glow` 换成 `Emissive`（推荐先做）**
`Base_color_glow` 全白是「整面发光」的根源，而真正的图案在 `MainBlack.UV_Emissive.dds`（1% 面积）。若能把这批 shape 的 `glow_stem` 指向 `Emissive`，就会得到「黑底 + 只有细线发光」，同时保留呼吸/流水动画。落点在 `materials.py` 选贴图的那一段（`glow_stem` / `merged_glow_mask`），需要先确认 NIF 里 `Emissive.dds` 落在 `NifShader.textures` 的哪个槽位（`slots 0..8`），以及在 `.l` / `.m` shape 上是否都可用。

**b. 继续降增益**
`--emissive-gain 0.02`（合并发光 0.013）。只是把蓝色压暗，不会变回「黑底细线」，属权宜。

**c. 查 12-08 gbuffer 的 emissive 通道语义**
确认 `o5` 现在是否直接叠加到表面色（更新前更像只喂泛光）。若是，需要在拼接的 PS 里改写输出通道或改用新的 bloom 通道；这一步要拿新材质的 GPU 段（版本不是 179）反推 MRT 布局。

**d. 完整迁移到新材质体系（大工程，前三项都不行才做）**
新载体（`+0 = 290`、13 槽、新 GPU 版本）→ 重新标定 `cb8`/`cb1`/`cb0` 偏移、`desired_states` 状态键、DXBC 拼接点，再走 `d3d11.dll` WARP 12 变体 + `import inspect` 交付门。

## 7. 复现与继续的方法

> [已过时 2026-12-18]：`out/*/_work/` 下的中间缓存（含 `_tex_cache/_carrier_cache`）已清理，重建时按需重新生成即可，无需再从旧目录拷贝。

```powershell
# 1) 新目录必须先拷贝旧载体缓存，否则会去已部署的 patch 里取载体（污染）或报权限错
mkdir -p out\<name>\_work\_tex_cache\_carrier_cache
cp -a out\evilfall_re_b_milltina\_work\_tex_cache\_carrier_cache\. out\<name>\_work\_tex_cache\_carrier_cache\

# 2) 构建（约 3 分钟）
python -m skyrim_to_hd2 build -c configs\evilfall_re_b_milltina.json --emissive-gain 0.05 --out-dir out\<name>

# 3) 核对自发光是否真的改了（对比两个包的 gpu 段字节差异）
#    hipdress_m = 0xa228c4ad1b96175c；soft vs g05 有 589 字节差异即为生效
```

环境注意：
- `hd2mod.exe` 在 `D:\Modding\HD2ModManager\bin\hd2mod.exe`；Mod 库在 `D:\Program Files (x86)\Steam\steamapps\common\HD2ModManager\mods`；游戏数据在 `...\Helldivers 2\data`。
- 游戏数据里存在**已部署的 patch**（如 `9ba626afa44a3aa3.patch_0`），`_load_material_carrier_pair` 会从这些 patch 里取载体；不要用空缓存目录直接构建。
- IAS 运行时未安装，`IAS DLL validated=n/a` 是预期值，不是失败。
- 库内 `evilfall_re_b_milltina` 仍是 12-07 的旧包，**没有**被任何试验包替换。

## 8. 相关提交

| 提交 | 内容 |
| --- | --- |
| `ff362e9` | 记录 12-08 材质重出版取证；新增 `--no-anim-emissive` |
| `3a9e800` | 新增 `emissive_gain`（`--emissive-gain`） |
| `8175b15` | 拆分整面自发光增益 `emissive_gain_uniform`（`--emissive-gain-uniform`） |
| `7d2d3c7` | `EmissiveAnimParams.toc_intensity`，TOC 变量默认写 1.0（双重相乘假设，已证伪但保留中性值） |
| `f211384` | IAS 离线校验器在 IAS 2.0 下报 `notApplicable`，CLI 显示 `n/a` |

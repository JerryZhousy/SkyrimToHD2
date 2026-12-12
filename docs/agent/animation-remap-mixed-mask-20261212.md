# 12-08 动作 Mod 修复的第二轮：混合压缩掩码导致资源整份不加载（快照）

最后更新：2026-12-12。相关代码：`skyrim_to_hd2/hd2_anim.py`（`remap_animation` / `animation_mask_is_uniform` / `validate_animation`）、`skyrim_to_hd2/cli.py`（`repair-anim-patch` 交付门）、`tests/test_hd2_anim.py`。前置快照：`animation-mod-12-08-breakage-20261208.md`。

## 1. 上一轮的结果与失败现象

`bef6ed5` 交付的重映射补丁（三个 clip 全部 91 骨、90 根骨被动画、索引 22 静态、编解码往返一致）实机验收**不通过**：

| 版本 | 实机表现 |
| --- | --- |
| Mod 原始文件（90 骨） | 姿势完全错乱、人物异常（引擎按索引把 90 条 track 压到 91 骨骨架的前 90 根上） |
| `bef6ed5` 修复版（91 骨） | **站立不动**：表情动作播放了，但没有任何骨骼被驱动，人物停在静止姿势 |

「错乱 → 静止」这个转变本身就是定位线索：**姿势数据并没有被驱动到错误的骨头上，而是整份资源没有被加载**。若只是映射错，看到的应该是扭曲的姿势而不是静止姿势。

## 2. 根因：索引 22 的静止状态引入了全库唯一的「混合压缩掩码」

`animation` 每个骨骼状态的 position/rotation/scale 各有一位「是否压缩」标志，按 LSB-first 打包成 `ceil(3 * bone_count / 8)` 字节（奇数长度补齐到偶数）的位掩码。上一轮的做法是把 90 骨 clip 的状态搬进 91 个槽位，空出来的索引 22 用**原版 clip 的 donor 状态**填充；而原版 clip 的状态是**全压缩**的（所有资产都是），Mod 作者的 Blender 导出却是**全裸 f32** 的。于是输出文件里 90 根骨 raw + 1 根骨 compressed：

```
author original   0x39250e5b6313a0b2  bones=90 mask=34B setbits=0
author original   0xe32b270524630569  bones=90 mask=34B setbits=0
author original   0x070b422612518deb  bones=90 mask=34B setbits=0
bef6ed5 修复版    三个 clip 全部       bones=91 mask=36B setbits=3   <-- 全库唯一
```

实测取证：本机游戏数据里 15 个 `animation` 资产（含三个原版敬礼 clip 与 12 个随机 clip）**全部是均匀掩码**（原版全 `0xFF`，Blender 导出的 Mod clip 全 `0x00`）；库里唯一一个实机可用的 91 骨动作 Mod（`Win Pose -`，`0xe32b270524630569`，0.6667 s / 2480 entries / 62 骨被动画）也是全 `0x00`。也就是说：

- 均匀掩码只有一种走法，位序对不对都无所谓（全 0 / 全 1 时位序不可观测），**这个位序从未被任何真实资产验证过**；
- `hd2_anim` 的编解码往返一致只能证明「自己和自己一致」，对混合掩码毫无约束力——`tests/test_hd2_anim.py::test_mixed_mask_does_not_desync_tracks` 当时也是这么过的；
- 混合掩码一旦位序与引擎不符，索引 22 的三个标志位会落到别的骨头上，从那里开始每个状态的字节宽度都错，整份 clip 解析失败 → 引擎没有动画可播 → 人物静止。

**结论：`animation` 资源必须保持均匀压缩掩码。** 任何跨 clip 借用状态（donor / 静止姿态补齐）都必须先解压再按调用方的风格重写。

## 3. 修复

`remap_animation`：

- donor 状态一律解压后以 **raw** 写出（`compress_* = False`），保证 91 个状态与作者原始 clip 完全同风格，掩码恒为全 0；
- **不再对 entries 重排**。作者文件是 30 fps 时间序（`sorted(key=time)`，与 `hd2sdk_ce/stingray/animation.py::load_from_armature` 一致），原版是「按类型分组 + 骨序」，两种引擎都吃；上一轮改成骨序纯属无收益的额外偏离，已删除。

新增交付门：

- `animation_mask_is_uniform(buf)`：便宜的「引擎会不会加载」嗅探；
- `validate_animation(data, expect_bones=...)`：检查 `bone_count`、状态数、混合掩码、entry 骨索引越界、编解码往返一致性，`repair-anim-patch` 任一项不过直接 `exit 3`，不会再把可疑 clip 打进 patch。

## 4. 本轮产物与验收

`out/anim_repair/双手比耶pose姿势替换敬礼/`（同时已复制到库 `mods\双手比耶pose姿势替换敬礼`）：

| 项 | 结果 |
| --- | --- |
| 三个 clip | `0x39250e5b6313a0b2` / `0xe32b270524630569` / `0x070b422612518deb`，均 91 骨、90 根骨被动画、`max bone index = 90`、索引 22 静止 |
| 与作者原件的差异 | 仅 `bone_count` 90→91、`+1` 个索引 22 状态、entry 的 `bone` 字段按映射改写；times / values / `length` / 状态数值**逐项相同** |
| 掩码 | 三个 clip 均 `uniform_mask=True`（全 0），与作者原件、`Win Pose -` 完全同风格 |
| 交付门 | `validate_animation(..., 91)` 无问题项；`pytest tests` 109 通过 / 6 跳过 |
| 映射正确性复核 | 映射后 87/90 根骨的静止偏移与目标骨吻合到 `0.5 mm` 以内（例外是 `attach_intelpad` 119 mm、`attach_samplepouch` 43 mm 两根被重新挂父的骨，以及 `boss` 83 mm 的根位移），说明 12-08 那轮按静止偏移做的指派前提成立 |

## 5. 仍未证伪的风险

- 混合掩码是本轮唯一有实证的差异项，但**没有实机复验前不能算结案**。若实机仍为静止，则说明引擎对 91 骨自建 clip 还有别的约束（下一步应把 `Win Pose -` 的 clip 直接换进本 patch 做对照实验，它的格式与骨架数都与本产物一致）。
- 30 根 `offset-tie` 骨（手指节、披风）的目标索引仍靠链内保序推断，手型需在游戏内确认。

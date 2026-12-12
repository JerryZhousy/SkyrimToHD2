# docs/agent 索引与维护约定

现行双管线口径（2026-11-29）：路线 A（纯 Python 天际自建素体 → Source VPK → `vpk2patch` → `ias_rig.py`）与路线 B（无头 Blender 5.3 + `hd2sdk_ce` 提取现成 HD2 角色身体 → 拟合天际服装 → `hd2_base_ias_rig.py`）并存，默认 `--mode both` 同时输出 IAS 自定义女性骨骼双包与单组原生替换包。具体模块拓扑与最新基线见 `status-and-handover.md`，底层二进制不变量见 `constraints-and-protocols.md`。

## 两类文档的更新纪律

本目录把高频改动的现行事实与按时间沉淀的排障快照拆开维护，避免根目录 `AGENTS.md` 和 `README.md` 堆积过程记录而失真。

第一类是每次改动必更的活文档，共两份：`status-and-handover.md` 记录当前有效成品基线、模块职责与体积、`out/` 目录状态、待验收边界与变更台账，凡增删改 `skyrim_to_hd2/` 模块、调整配置默认值或重跑基线产物后必须在同一轮同步改写；`constraints-and-protocols.md` 记录已验证的 NIF、`.jslot`、Blender、Stingray Unit 与 IAS 二进制契约，凡新踩出底层坑或修改导出协议后必须同步更新。

第二类是历史快照文档，统一按 `<主题>-<YYYYMMDD>.md` 命名，记录某次大型架构演进、实机排障或专项实验在写作当时的取证与判断。历史快照遵循归档不改写原则：若某条旧判断后续被推翻，保留原文逐字不动，单句在紧邻下行补一行 `> [已过时 YYYY-MM-DD]：<现行口径>`，整节则在上方加声明并用 `<details><summary>原文（保留备查，勿照此实现）</summary> ... </details>` 包裹，整篇失效在篇首加 `> [状态 YYYY-MM-DD]：...` 横幅，并把新增快照登记到下方索引表。代码注释引用本目录文档时写相对根路径，例如 `docs/agent/constraints-and-protocols.md`。

## 文档清单索引

| 文档 | 类型与维护方式 | 内容范围 |
| --- | --- | --- |
| `status-and-handover.md` | 活文档（每次改代码/配置/基线必更） | 双路线当前有效基线指标、管线数据流、核心模块清单、`out/` 目录台账、待实机验收项与最近几轮的一行变更摘要 |
| `constraints-and-protocols.md` | 活文档（每次新踩坑/改协议必更） | 天际 SE/LE NIF、`.jslot`/`MuErinRace`、骨架绕序、材质法线、Blender 拟合与高跟裸脚重摆、原生包与 IAS 二进制及伴随装配硬约束 |
| `next-roadmap-20261204.md` | 规划文档（2026-12-04） | 阶段 1–3 提交后后续可推进事项路线图（P0 实机/差分/pose、P1 去 Blender 与 LOD 评估、P2 阶段 4 开源生态扩展、P3 工程化收尾） |
| `changelog-archive-20261203.md` | 历史快照（2026-12-03，归档不改写） | `status-and-handover.md` 第 5 节压缩前 28 条逐轮长记录原文（2026-11-28 建仓 ~ 12-03），含各轮根因、偏移与实测数字；现行做法是 Git 记录 + 活文档一行摘要 |
| `animation-mod-12-08-breakage-20261208.md` | 历史快照（2026-12-08） | 12-08 更新把玩家骨架从 90 骨改成 91 骨并重排索引后，动作 Mod 全部失效的取证（37/90 索引重合）、17 个精确锚点的来源、`data/bone_map_hd2_90_to_91_20261208.json` 映射方法与 `scan-anim-mods` / `repair-anim-patch` 用法（该轮交付的 91 骨补丁实机为「静止不动」，根因见 `animation-remap-mixed-mask-20261212.md`） |
| `animation-remap-mixed-mask-20261212.md` | 历史快照（2026-12-12，待实机结案） | 上一轮重映射补丁实机「站立不动」的根因：索引 22 借用原版 donor 状态，把 90 根 raw + 1 根 compressed 混在一起，产生全库唯一的**混合压缩掩码**（原版全 `0xFF`、Blender 导出全 `0x00`，混合掩码的位序从未被真实资产验证），引擎整份 clip 解析失败；修复为 donor 状态一律解压后按 raw 写出、entries 保持作者时间序，并新增 `animation_mask_is_uniform` / `validate_animation` 交付门 |
| `material-set-12-08-breakage-20261209.md` | 历史快照（2026-12-09，已实机结案） | 12-08 后不透明自发光服装整面发白/发青的排查与根治：实测反汇编证实 `native_anim_emissive`（`0x8798da02`）的 `world` 拼接误匹配 `MAD(0x32)` 而非 `MUL(0x38)` 被原版 `idata` 覆盖回全表面发光，同时修复 `_imm_tokens` 单分量标量立即数编码并将 `emissive_toc_intensity` 默认改回 `0.0`，已实机复验通过并替换 `out/evilfall_re_b_milltina` 与库内旧包 |
| `pipeline-evolution-20261129.md` | 历史快照（2026-11-29，归档不改写） | 汇总建仓至双管线成型共 11 轮会话的演进脉络、实机报错根因以及被推翻的早期方案（含 `shoulder_drop_m = 0.040`、`a_ch.min() < 245`、脚部面片直接裁切等反例） |
| `nightveil-trancer-handover-20261211.md` | 交接快照（2026-12-11，未结案） | `NightveilTrancer × DarkDreamDesire → DS-191` 的产物与验收指标、三层共面壳（`.m/.m2/.mg`）排除清单、已修三项（死壳剔除、`calf_fade` 收敛、腿部覆件跟随位移场）的根因与实测，以及**仍未解决**的脚踝裤腿/皮肤对齐（含 `wf_s` 双路混合缺口的实现方案）、鞋底 ±3.4° 内旋倾角、靴头露趾三项的取证与下一步方向 |

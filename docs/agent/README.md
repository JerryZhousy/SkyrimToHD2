# docs/agent 索引与维护约定

现行管线口径（2026-12-25）：路线 1（VRChat：`vrc_ias_pack` / `vrc_fbx`）与路线 2（HD2 Mod 素体：`hd2_mod`，默认推荐）并存，默认 `--mode both`。原纯 Python 天际自建素体/捏脸路线已移除。

本目录**只放当前活跃文档**；历史快照、旧变更日志与早期规划已隔离在 [archive/](archive/README.md)（日常任务无需读取）。

## 活跃文档清单

### 每次改动必更的活文档

- [status-and-handover.md](status-and-handover.md)：当前成品基线、管线分流、`out/` 台账、未结案待办与已结案汇总。
- [constraints-and-protocols.md](constraints-and-protocols.md)：底层二进制契约总索引与按模块查表路由。
  - [constraints/nif-head-and-skeleton.md](constraints/nif-head-and-skeleton.md)：天际 NIF、`.jslot`/`ErinRace`、骨骼重定向、绕序、手套裸手去重与贴附。
  - [constraints/geometry-and-materials.md](constraints/geometry-and-materials.md)：Unit 顶点格式白名单、`material_profile` 镂空判定、DXBC 半透乳胶、`render_config`、自发光、`lilTooning`。
  - [constraints/blender-and-vrc.md](constraints/blender-and-vrc.md)：路线 B Blender 拟合与靴子/物理/胸饰、路线 D `ias pack`、路线 C VRC 服装与 lilToon 分层烘焙。
  - [constraints/ias-and-packaging.md](constraints/ias-and-packaging.md)：`hd2mod.exe`、原生包、IAS 2.0 单包与角色标记、`.rigbin`/`.hd2phys`、动画掩码、`difference.ini`、容器压缩。

### 按需流程

- [interactive-outfit-workflow.md](interactive-outfit-workflow.md)：交互式转制新服装 Mod 的 6 步流程。

### 归档区（日常无需读取）

- [archive/README.md](archive/README.md)：8 份历史快照、旧变更日志与早期规划文档。

## 维护纪律

- 代码改动 / 新基线后同步更新 `status-and-handover.md`。
- 新踩底层坑或改二进制协议后同步更新 `constraints/` 对应领域专文（代码注释仍可引用 `docs/agent/constraints-and-protocols.md`）。
- 新增阶段复盘或大型重构快照一律放进 `docs/agent/archive/<主题>-<YYYYMMDD>.md` 并登记到 `archive/README.md`，归档不删改原文。

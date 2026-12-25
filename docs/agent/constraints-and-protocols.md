# 底层二进制契约与硬约束索引

最后更新：2026-12-18。

本文件为总索引。已验证的 NIF、`.jslot`、Blender、Stingray Unit、原生 DXBC、VRC 与 IAS 二进制硬约束已按领域拆分至 `docs/agent/constraints/` 目录，方便 Agent 按改动模块精准加载，避免单文件过长遗漏关键数值。

发现新坑或修改二进制协议后，必须在同一轮同步更新对应领域专文。

## 按改动模块查表路由

| 你正在改动的模块 / 问题域 | 必读专文 | 覆盖要点 |
| --- | --- | --- |
| `nif_reader.py`、`mo2.py`、`bodyslide.py`、`jslot_head.py`、`skeleton.py`、`source_writer.py`、`body_cull.py` | [nif-head-and-skeleton.md](constraints/nif-head-and-skeleton.md) | SE/LE 顶点宽度、`.jslot` 与 `ErinRace`、`tintInfo`、骨架重定向、VTX 绕序、手套裸手去重与贴附 |
| `native_shader_mat.py`、`materials.py`、`material_presets.py`、`material_advisor.py`、`joint_reweight.py` | [geometry-and-materials.md](constraints/geometry-and-materials.md) | Unit `Stream#0` 格式白名单、`material_profile` 镂空判定、DXBC 乳胶载体 `0x26f45179`、前提包 `0xee6b1ba7`、自发光 `0x8798da02`、`lilTooning` |
| `hd2_base_mod.py`、`blender_worker.py`、`hd2_base_ias_rig.py`、`vrc_ias_pack.py`、`vrc_pipeline.py`、`vrc_worker.py`、`vrc_skeleton.py`、`vrc_ias_rig.py`、`liltoon_mat.py` | [blender-and-vrc.md](constraints/blender-and-vrc.md) | 路线 B Blender 拟合、靴子与裸脚重摆、负底面红线、共享微分同胚、胸面柱形物理、`.mover` 与刚性胸饰、路线 D `ias pack` 材质重写、路线 C VRC 服装与 lilToon 烘焙 |
| `hd2_bridge.py`、`ias_exporter.py`、`ias_rig.py`、`ias_difference.py`、`hd2_anim.py`、`pack.py` | [ias-and-packaging.md](constraints/ias-and-packaging.md) | `hd2mod.exe` 调用、原生包、IAS 2.0 单包编译与角色标记、`isolation`/`sdk_point` 哈希、`BoundingVolume` 剔除盒、`.rigbin`、`.hd2phys`（`0x081 + 8`）、动画均匀掩码、`difference.ini`、容器压缩 |

历史反例与早期架构演进脉络见 [pipeline-evolution-20261129.md](archive/pipeline-evolution-20261129.md)。

# experiments — 一次性验证/排障脚本归档

从 `_work/` 临时目录里整理出来的实验脚本，按主题分目录存放，供后续复现或回溯取证。脚本保留原始内容与硬编码路径（原数据目录 `_work/<对应目录>/` 已于 2026-12-18 清理，按文档步骤重跑前需先重新生成对应中间数据）。

- `vrc_milltina_feasibility/`（原 `_work/_vrc_inspect/*.py`）：2026-12-15 VRC Milltina FBX → HD2 基底素体可行性验证——`inspect_fbx.py` / `uv_check.py` 探查 FBX，`step1_extract_hd2.py` 提 HD2 基底网格与骨骼，`step2_export_fbx.py` / `step2b_export_weights.py` 导出 VRC 网格与权重，`step3_align_stats.py` Umeyama 对齐，`step4_warp_stats.py` 逐骨 FK + LBS 偏差统计，`step4b_prep_render_data.py` / `step5_render.py` / `step6_compose.py` 渲染汇总图，`m2_analyze.py` / `m2_push_test.py` 路线 C M2 贴合诊断，`test_render.py` / `test_col.py` 是 Blender 渲染/属性探针；关联 `docs/agent/archive/vrc-route-c-plan-20261215.md` 第 1 节与第 9 节。
- `vrc_body_only_strip/make_body_only.py`（原 `_work/_hd2mod_ias/body_only/make_body_only.py`）：Blender 无头过滤 Milltina FBX，仅保留 `Milltina_body` / `Body` / `Milltina_hair_*` 后重导出，供 `hd2mod ias pack source` 生成素体包（路线 D 前置）；关联 `docs/agent/archive/vrc-route-c-plan-20261215.md` 第 9 节。
- `vrc_white_board_liltoon/`（原 `_work/_wb_tex/*.py`）：2026-12-15 调试 White Board lilToon 材质合成与 `.mat`/`.prefab` 解析的一次性探针脚本（`dump_mats.py`、`dump_one.py`、`dump_prefab*.py`、`list_base.py`、`debug_test.py`、`test_comp.py`），主实现与回归已在 `skyrim_to_hd2/vrc_worker.py` 与 `tests/test_liltoon_mat.py`。

中间数据与产物（`Milltina.fbx`、`hd2_bones.json`、`align_sim.npz`、`panels/`、`out/vrc_milltina_cat_walker/_work/vrc_fit_debug.npz` 等）不入库，已于 2026-12-18 清理；按文档步骤重跑脚本前先按步骤重新提取或构建生成对应数据目录。

# `refactor/split-stage-functions` 分支架构拆分与性能优化快照（2026-12-03）

本快照记录 `refactor/split-stage-functions` 分支在继 `pipeline.py`、`materials.py` 与 `hd2_base_mod.py` 初轮拆解后，对其余 9 个核心模块完成的阶段化函数重构、热路径向量化、内存/I/O 优化及离线回归验证结果。全部改动严格保持路线 A（Source VPK → HD2）与路线 B（HD2 Base Mod + Blender Fit + Native/IAS 双轨）的既有二进制协议、函数签名与构建产物完全兼容。

## 1. 模块级改动明细

| 模块 | 结构拆解（阶段化） | 性能与质量改进 |
| --- | --- | --- |
| `body_cull.py` | 抽取 `_triangle_connected_components` 共用 C 级拓扑连通分量计算 | 1) `_boundary_verts` 改用 1D 打包 `int64` 边键 `(lo << 32) \| hi` 替代 2D `np.unique(..., axis=0)`；2) 共面贴花错层保留 `sh_cur.vertices.dtype` 不降精度；3) `deduplicate_coplanar_overlays_and_glass_sheaths` 缓存按候选基底索引键控的联合 `cKDTree`；4) `scipy.sparse.csgraph.connected_components` 与全向量化 LSCM 三元组装配替换 Python 循环 |
| `nif_reader.py` | 717 行 `read_nif` 拆分为 `_NifHeader` / `_ParsedNifBlocks` 与 `_parse_nif_header`、`_read_ni_av_object`、`_parse_bs_lighting_shader_block`、`_parse_bs_effect_shader_block`、`_parse_skin_data_block`、`_parse_skin_partition_block`、`_parse_bs_trishape_block`、`_parse_ni_trishape_data_block`、`_parse_nif_blocks`、`_build_node_hierarchy`、`_resolve_shape_skinning`、`_assemble_nif_shapes` | 1) 向量化 `_strips_to_triangles`（奇偶绕序翻转 + 退化面过滤）；2) `_SKIN_VW_DTYPE` 零循环解码 `NiSkinData` 权重；3) `np.lexsort` + `np.unique` 向量化未填充顶点的 Top-4 权重回退；完整保留 SSE (`stream==100`) 与 LE (`stream==83`) 字节契约 |
| `preview.py` | 保持 `_render_panel` 接口不变，分离大/中/小三角面光栅化路径 | 1) 中等三角面循环外预转 `float32` 顶点坐标并缓存 `rt_in = rep_t[inside]`；2) 大三角面 (`area_bb > 256`) 改用可分离 `float32` 重心坐标 + 2D 切片原地 `np.maximum(sub_pack, keys, out=sub_pack)`，消除 `np.nonzero` 与展平散射 |
| `source_writer.py` | 314 行 `compile_source_model` 拆分为 `_VvdVertexArrays` 与 `_collect_compiled_bodyparts`、`_build_vvd_bytes`、`_build_mdl_bytes`、`_build_vtx_bytes` | `write_vpk` 改为直接流式写出 `header` / `tree` / `payload_chunks`，消除整包 `bytearray` 拼接与翻倍内存拷贝；保留 VVD 48 字节与 VTX CW 绕序不变量 |
| `materials.py` | 续完 `compile_shape_material` 阶段化拆分，新增 `_NormalStage` / `_EmissiveStage` 及 `_build_material_dedup_key`、`_resolve_normal_map`、`_resolve_emissive_stage`、`_build_custom_hd2_shader_spec` | 1) `_dilate_visible_rgb` 改用非回绕切片移位，消除每轮 4× 整帧 `np.roll` 分配并修复贴图左右/上下边缘跨边渗色；2) 复用已解析的 `glow_path_resolved` 避免重复 VFS 查询 |
| `hd2_base_ias_rig.py` | 571 行 `upgrade_merged_units_to_ias_custom_rig` 拆分为 `_UnitStream0Layout` 与 `_parse_unit_stream0_layout`、`_decode_and_warp_unit_lod_slices`、`_rebuild_unit_transform_info`、`_rebuild_unit_bone_info`、`_encode_unit_stream0_and_bounds` | 1) 用有序数组 `np.searchsorted` 替换 `(4 槽 × 调色板)` 嵌套 Python 循环；2) 将 `ias_bone_pos` 提出 Unit 循环外；严格维持 `MeshInfo.CullingBounds` `<7f` 写于 `m_at_v + 8` 且不触碰 `+0x24` `MeshInfo.Flags` |
| `skeleton.py` | 488 行 `build_source_rig_and_retarget` 拆分为 `_select_topological_jiggle_bones`、`_warp_arm_point`、`_build_valve_and_jiggle_bone_specs`、`_build_arm_lut_by_side`、`_retarget_single_shape_to_source` | 1) `import re` 提升至模块顶层；2) `smooth_armpit_weight_cliffs` 改用连续 1D `np.void` 视图做接缝焊接；3) 预计算 256 项臂骨布尔 LUT 替代每 shape 循环内 `np.isin` |
| `hd2_base_mod.py` | 将 `run_hd2_base_mod_pipeline` 进一步完整拆分为 `_RouteBAssetsStage` / `_RouteBBlenderJobStage` / `_RouteBMergedStage` 与 6 个端到端阶段函数（资产加载、Blender 作业准备、子进程调用、Unit 合并后处理、多视角预览渲染、Native/IAS 双轨导出），主编排收敛至 ~75 行 | 1) `_blender_outfit_job_input.npz` 临时交换文件改用无压缩 `np.savez`；2) 统一 16 位十六进制 Unit 键格式；3) 移除死变量 `t_logs` / `final_patch_for_preview` 并以 `with` 上下文管理 `np.load` 句柄 |
| `blender_worker.py` | 592 行 `main()` 拆分为 `_LoadedBaseScene` / `_FittedOutfitOutputs` 与 `_load_base_body_and_donors`、`_probe_helmet_landmarks_and_cache_preview`、`_fit_and_serialize_outfit_groups`、`_pose_feet_and_save_preview` | 1) 新增 C-API `foreach_get` 辅助函数 `_extract_mesh_local_verts` / `_extract_mesh_world_arrays` 替换 5 处 Python 顶点/面列表推导；2) 单次遍历头盔 Unit 同时提取面部地标并缓存预览网格，彻底消除头盔二次 `Load()`；3) 临时预览与身体快照改用无压缩 `np.savez` |

## 2. 离线验证记录

- 全量语法编译：`python3 -m py_compile` 覆盖 `skyrim_to_hd2/*.py` 全部 23 个模块，零报错。
- 自动化单元测试：`tests/test_pipeline_regressions.py` 新增 `TestRefactorAndVectorizationRegressions` 5 项测试（覆盖无回绕 RGB 膨胀、三角带奇偶绕序解码、打包 `int64` 边界点与 `csgraph` 连通分量、大三角面 Z-buffer 深度遮挡、模块化 `build_source_rig_and_retarget` 与臂骨 LUT），全套 **46 项** 离线回归测试全部通过。
- 注：因当前离线环境不含本机 MO2 / Blender 5.3 / Helldivers 2 / IAS DLL 路径，端到端实机路线 A/B 重建与 `hd2mod import inspect` 交付门待回到 Windows 本机环境执行复验。

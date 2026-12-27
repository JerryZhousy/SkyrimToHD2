# 底层契约：顶点格式、材质方案与原生 DXBC 着色器

返回总索引：[constraints-and-protocols.md](../constraints-and-protocols.md)。

适用模块：`native_shader_mat.py`、`materials.py`、`material_presets.py`、`material_advisor.py`、`ias_exporter.py`、`joint_reweight.py`、`hd2_base_ias_rig.py`。

## 1. Unit `Stream#0` 顶点组件格式白名单与权重宽度（2026-12-09）

组件表游标必须按**真实组件字节宽度**推进（`+8 + 20*ci` 读 `kind u32 / format u32 / index u32 / pad u64`）。白名单集中定义于 `ias_exporter`：

| 组件 | 常量 | 允许格式 | 字节宽度 |
| --- | --- | --- | --- |
| Position | `UNIT_POS_FMT_SUPPORTED` | `(2,)` | 12 B (`float3`) |
| Normal | `UNIT_NRM_FMT_SUPPORTED` | `(30,)` | 4 B (八面体) |
| Bone Weight | `UNIT_BW_FMT_SUPPORTED` | `(35, 3)` | `UNIT_BW_BYTES = {35: 8, 3: 16}` (`half4` / `float4`) |
| Bone Index | `UNIT_BI_FMT_SUPPORTED` | `(28, 24)` | 4 B (`u8x4`) / 16 B (`u32x4`) |

- **`fmt 29`（`vec4_1010102`，4 B）必须拒读**：第三方捐赠体（`03-airi-daizaibunny` 3 个 Unit）存在该格式；按 8 B 硬解会把紧随其后的 `BONE_INDEX` 当权重（解出 `-885 / +3274` 含 `NaN`）并静默覆盖骨骼索引，`import patch inspect` 仍会通过。格式不在白名单时一律返回 `None` / `upgradable=False`，原字节不动。
- **回写宽度与解码宽度一致**：由 `_DecodedStream.bw_fmt` / `stream_states["bw_fmt"]` 承载，`UNIT_BW_BYTES[bw_fmt]` 决定切片长度与打包方式，禁止硬编码 `bw_off : bw_off + 8`。
- **`fmt 28` 调色板上限 256 骨**：`BONE_INDEX = fmt 28` 时调色板必须 `<= UNIT_BONE_INDEX_PALETTE_MAX (256)`（实测已有 Mod 达 `248`，追加 `phys_*` 易超限）。`joint_reweight._decode_unit` 超限跳过，`hd2_base_ias_rig` 超限直接 `raise ValueError`，禁止依赖 `uint8` 静默回绕。
- **未知格式必须中止游标推进**：禁止用 `fmt_sizes.get(eff_fmt, 0)` 当 0 字节继续读，否则读到错误偏移。

## 2. 材质方案（`material_profile`）与镂空判定（2026-12-13）

- **镂空/贴花判定按真实透明像素，不单看 `SLSF1_Alpha_Test`**：SSE 服装普遍把该标志留在完全不透明布料上（`Dark Rebel` 17 个 shape 全带标志，但 `Jacket`/`Glove`/`Boot` alpha 全 `255`）。现统一取 `wants_alpha`（`materials.py` 两处 `is_cutout_decal_early` / `is_cutout_decal` 与 `material_presets.evaluate_shape_material_recommendations` 三处一致），`has_alpha_test` 仍用整图 `min_a < 245 且 (low_frac > 0.002 或 mid_frac > 0.01)`。
- **`is_cutout_decal` 显式传入优先**：`evaluate_shape_material_recommendations` 仅在 `rec` 无该键时回退标志位推导；`material_advisor` 会解码贴图后显式传入纹理判定结果。
- **Alpha 通道解码按 dtype 分流**：`TextureDecoder.decode()` 对 `imagecodecs`/`texconv` 返回 `float32`（`0..1`），对未压缩 DDS 快路径返回 `uint8`（`0..255`）。取 alpha 前必须分支判断 `alpha_ch.dtype == np.uint8`，禁止统一写 `np.round(img[:,:,3]*255)`。
- **关键词最长子串匹配易误伤**：匹配串为 `shape_name + material_name + diffuse_path + source_nif`。短词会被 NIF 名误命中（如 `Top_1.nif` 里的项链被 `top` 判成 `satin`），规则应写具体长键（`necklace`/`piercing`/`knife leg`/`chest rig`/`shoes.m`），必要时补 `.m2`/`.mg` 兄弟后缀键。
- **预设生效门控**：`advanced_pbr` 仅在 `not wants_alpha` 时生效；`native_latex` 还要求 `not zero_prereq` 且 `source == "explicit"` 或 `can_native_latex`。写方案后先用 `recommend-materials` 复核 `Output impact` 与 `[prereq]`，构建后回验 `build_report.json` 的 `translucent_prereq_zip_path` 与材质表。
- **原始 `_msn.dds` 禁止直写 `$bumpmap`**（必须转换/重编码为合规法线格式）。

## 3. 原生 DXBC 半透明乳胶与 `render_config` 渲染队列（2026-12-05）

原版 `translucent.material`（`0x84e5de1cc6b74ada`）缺少漫反射贴图槽、`ui_3d`/`thumbnail_ui_3d` pass 且固定走 `hdr_transparent` WBOIT。`skyrim_to_hd2/native_shader_mat.py` 实现净室自研协议：

### 3.1 DXBC 校验和与 WARP 编译验证

- DirectX 容器（`DXBC` + `16B digest` + `version=1` + `size` + `n_chunks`）使用修改版 MD5：对 `data[20:]` 的 `nb` 字节，`dwNumberOfBits = nb * 8`；尾块剩 `rem < 56` 时先把 `dwNumberOfBits`（4B `u32`）放在 `LastBlock[0..3]`，再放 `tail` 与 `0x80`，最后在 `LastBlock[15]`（偏移 60）写 `(dwNumberOfBits >> 2) | 1`。
- 所有 SM5.0 HLSL→DXBC 拼接结果须经 `d3d11.dll` WARP 设备（`D3D_FEATURE_LEVEL_11_0`）调用 `ID3D11Device::CreatePixelShader`（`S_OK == 0`）验证。

### 3.2 母材质载体 `0x26f45179d9fce2b7`（`patch_55`）

- 包含 World LOD（`b=0..3, p=0`）、World Forward PBR（`b=5..24, p=0`）、Thumbnail UI 3D（`b=26..30, p=4`）、Armory UI 3D（`b=31..35, p=4`），共 `39` block groups、`119` passes、`12` 唯一 PS 变体。
- **TOC 贴图 ID 表偏移是 `toc+184`（`136 + 12*4`），严禁从 `toc+232` 写入**：`toc+64` 声明 `12` 个槽、`toc+136` 起 `12` 个 4B `usage_hash`；前 6 槽依次为 `0xe67ac0c7` Albedo、`0xfe1b13e1` RMO、`0x6daf643a` Normal、`0xd9a8ed0b` Emissive、`0x89bbcec2` Cutout、`0x2738ffea` Alpha。修改必须按 `usage_hash` 匹配。
- **标量块重置**：`toc_off = len(toc) - u32(toc+0x78)`，仅对 carrier 528B 块将 `cb8[17].yzw`（`+17*16+4..+16`）由 `[0.5, 0.0, 0.0]` 重置为 `(1.0, 1.0, 1.0)`、设 `cb8[31].x = 1.0` 启用切线法线，并置 `__sheer` 的 `rmo.w = 0`。
- **身份与阶段哈希隔离**：`patch_carrier_toc_and_gpu` 必传 `material_id`，由 `_isolate_carrier_gpu_identity` 将 `mat_id >> 32` 写入 `gpu+4` 与 `gpu[base+4]`（`base = u32(gpu+28)`）；按每材质唯一 32 位哈希重写技术描述符表（`48 + 88*i`）与条件路由表（`[base..prog_off]`，随游标精确步进）；所有修改/拼接过的 PS `st.name`（`hdr+32+st_idx*80+12` 及 `align4(blob)` 后 4B 尾标）更新为 `murmur64a(blob, 0) >> 32 or 1`。严禁保留原厂 `0x26f45179`。
- **`.gpu_resources` 严格对齐**：严禁对 DXBC 做原地不等长切片替换（`4 mod 8` 错位会在 ReShade 横幅前触发 `0xc0000005` 崩）。必须经 `_parse_and_verify_gpu_blocks` 逐段重排（`prog_off = u32(gpu+20)`、`block_table = align8(prog_off+96)`、各 stage 遵循 `blob -> align4 -> u32 st_name -> align8 -> 4段 metadata 各 align8 -> vertex -> 块尾 align8`），更新 `gpu+8 = len(gpu)-8`、`gpu+24 = len(gpu)-prog_off-8`、`toc+16 = len(gpu)`，并经 `verify_gpu_program_layout` 校验。
- **单 RT 状态 ID 契约**：D3D11 `CullMode` 为状态键 **`1`**（`1=NONE, 3=BACK`，键 `10` 是 `DepthEnable` 严禁混淆）。从 WBOIT 转单 RT `s2h_translucent_world` 须关模板测试与多 RT 混合：`1: 1/3`、`10: 1`、`11: 0`（关深度写）、`13: 0, 14: 255, 15: 255, 18: 1`（禁模板）、`24: 1, 29: 0, 30: 1, 31: 0, 32: 0`（纯单 RT0 预乘 `38: 2, 46: 6, 54: 1, 70: 2, 78: 6, 86: 1, 94: 15`）。
- **`UI31..35` 末端拼接**：须直读只读输入 `v2.xyz` 与 `cb1[4].xyz - v1.xyz`（禁用已被覆盖的 `r13.z` / `r32`），保留 `r1.xyzw` / `r0.xyz` 灯光环境叠加 `AlphaFresnel`、不随 `alpha` 衰减的 GGX 清漆高光与 `hole_mask` 零鬼影门控。

### 3.3 共享前提包（`0xee6b1ba7e22d71ed`）

默认 `materials.latex_use_prereq_queues = True`，通过二进制 SJSON 向 `render_config` 插入三个队列：`s2h_translucent_world`（紧接 `hdr_screen_effects`）、`s2h_translucent_ui`（紧接 `ui_3d`）、`s2h_translucent_thumb`（紧接 `thumbnail_ui_3d`），并重写 `m64hi`。

- **克隆与深度目标适配**：`s2h_translucent_world` 须原样克隆 `hdr_screen_effects`（`hdr0_fullres` + `BACK_FRONT` + `max_resolve_count=1`），用 `static_branch` 在 `upscaling_method` 为 `1..4` 且未开 `checkerboarding_enabled` 时改绑原始 `depth_stencil_buffer`，其余回退 `stable_depth_buffer_fullres`。严禁复制 `hdr_transparent` 的 `input_resources`（会触发 `DXGI_ERROR_DEVICE_REMOVED (0x887A0005)`）。
- **补丁头清零**：独立 `ee6b1ba7e22d71ed.patch_0` 的 72 字节头除 `magic=0xF0000011, nt=1, nf=1` 外其余 `[12..72]` 必须全零（严禁传入 `9ba626afa44a3aa3` 的 `hdr_prefix`），条目 `unk3=0, unk4=64`，随包写出 0 字节 `.gpu_resources` 与 `.stream`。
- **游戏构建版本绑定**：前提包整体替换 `render_config`，必须绑定 `appmanifest_553850.acf` 的 `buildid` 指纹（`S2H_TRUST_RENDER_CONFIG_CACHE=1` 可强制信任），写包前必须过 `validate_patched_render_config` 超集校验。2026-12-08 大修后 `render_config` 由 `297,472 B` 涨至 `303,404 B`（+911 处差异，含 `weather_shelter_volume`、`wind_canopy_mask`），旧缓存会让 UI 放大 400%。
- **TODO**：`materials.latex_use_prereq_queues = False`（直连原版队列免前提）已预留分支，待实机核实。

### 3.4 黑色半透乳胶基准样本（`BLACK_TRANSLUCENT_LATEX_SAMPLE`）

- 贴图：`albedo_rgba = (3, 4, 5, 255)`、`rmo_rgba = (26, 0, 255, 0)`、`normal_rgba = (128, 128, 255, 255)`、`emissive_rgba = (0, 0, 0, 255)`；Alpha 按 `clamp(round(samp_p50_a * 1.42), 128, 232)` 烘焙（默认 `217`，`EvilFall` 实得 `217/255 ≈ 85.1%` 不透明度）。
- 着色参数（`LatexShaderParams`）：`base_alpha_scale = 1.0`、`edge_alpha = 0.94`、`fresnel_power = 2.6`、`fresnel_strength = 1.0`、`specular_boost = 0.90`、`specular_preserve = 0.82`、`clearcoat_roughness = 0.10`、`rim_boost = 0.03`、`rim_power = 3.2`、`double_sided = True`。

### 3.5 GPU 实时自发光双载体（`native_cutout_emissive` / `native_anim_emissive`）

- **时间与 UV**：两载体自带 `cb0[43].w`（`global_viewport.time`）与 `UV0`（`0x26f45179` 大部分 World/LOD 读 `v7.xy`，但 `b=1, 3, 9, 14, 19, 24` 读 `v5.xy` 且未声明 `v7`，必须从克隆的 `sample` 指令动态提取 `INPUT` 寄存器，严禁硬编码 `v7`；`0x26f45179` UI `b=31..35` 读 `v3.xy` 且法线输入 `v2` 仅声明 `.xyz`，需用 `0x7` 掩码避免越分量读；`0x8798da02` 读 `v3.xy`）；`thumb` 传 `t = 0.0`。
- **稀疏镂空文字贴花（`native_cutout_emissive`）**：禁止走无裁剪不透明载体 `0x8798da02`，必须继续走 `0x26f45179d9fce2b7`，设 `cutout_alpha_threshold = 0.45` 且强制 **`desired_states[11] = 1`**（开启深度写）。
- **不透明发光载体 `0x8798da02f15ceb89`（`native_anim_emissive`，34 groups / 92 passes）**：
  - `b=25..33 p=0` 拼接点必须匹配 SM5 **`MUL` 操作码 `0x38` + `_sat` 位 `bit13` + 后接 `exp o5` (`0x19`)**，严禁误写 `MAD` `0x32`（会导致提前拼接并被原版 `idata` 覆盖成整面发白/发青）。
  - `b=5..9 p=4`（`ui_3d`）于 `add r0.xyz, r7.xywx` 前只改 `r7.xy`/`r7.w` 避开 `r7.z`。
  - **SM5 立即数编码**：`_imm_tokens` 单分量必须用 `D3D10_SB_OPERAND_1_COMPONENT`（`0x4001` + 1 dword），2–4 分量用 `0x4002` + 4 dwords，禁用 `2 | (num_comp & 3)`。
  - **贴图通道**：slot `0`（`0xe67ac0c7`）opaque 置 `A=255`；slot `1`（`0xfe1b13e1`）为 `[R=Metallic, G=Roughness, B=SpecCavity(255), A=WetTint(0)]`；slot `2`（`0x6daf643a`）为 `[R=Nx, G=Ny, B=Roughness, A=AO(255)]`；slot `3`（`0xd9a8ed0b`）放自发光 RGB。
  - **TOC 变量**：`0xc985395a`（`EmissiveColor`）为 `float3`，只许用 `struct.pack_into("<3f", ...)`（12B，禁 `<4f`）；`0x02f6dc5b`（`EmissiveIntensity`）默认 `0.0`。
  - HLSL 签名须把 `uv_t : TEXCOORD0` 置于 `em_rgb : TEXCOORD1` 前。

### 3.6 原生 `lilTooning` 模式（`opaque_mode` + `toon_*`，2026-12-17）

- 载体 `0x26f45179d9fce2b7` 在 `opaque_mode=True` 时，HLSL 强制 `alpha_eff = 1.0` 与 `hole_mask = 1.0`（支持可选 `cutout_alpha_threshold > 0`），并同步设 **`desired_states[11] = 1`（开深度写）** 与 **`desired_states[30] = 0`（关 BlendEnable）**。
- `LatexShaderParams` 新增 26 项 `toon_*` 参数。VRC 路线默认 `body.vrc_liltoon_shaders=True` 产出前提包；`zero_prereq=True` 时分别安全降级为 `chrome_metal` 或 `satin`。

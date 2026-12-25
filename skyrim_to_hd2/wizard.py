"""Interactive 6-step CLI configuration wizard for SkyrimToHD2."""

from __future__ import annotations

from pathlib import Path

from .bodyslide import discover_all_presets
from .config import ProjectConfig
from .hd2_base_mod import discover_hd2_base_mods, resolve_hd2_base_mod
from .ias_exporter import list_ias_armors
from .mo2 import Mo2Vfs, discover_outfit_mods
from .selector import select_outfit_parts_and_colors


def _ask_bool(prompt: str, default: bool) -> bool:
    hint = "Y/n" if default else "y/N"
    raw = input(f"{prompt} ({hint}): ").strip().lower()
    if not raw:
        return default
    if raw in ("y", "yes", "1", "true", "是"):
        return True
    if raw in ("n", "no", "0", "false", "否"):
        return False
    return default


def _ask_str(prompt: str, default: str = "") -> str:
    suffix = f" [回车保持: {default or '空'}]"
    raw = input(f"{prompt}{suffix}: ").strip()
    if not raw:
        return default
    if raw.lower() in ("none", "clear", "清空") and default:
        return ""
    return raw


def _ask_float(prompt: str, default: float, lo: float | None = None, hi: float | None = None) -> float:
    while True:
        raw = input(f"{prompt} [回车保持: {default}]: ").strip()
        if not raw:
            return default
        try:
            v = float(raw)
        except ValueError:
            print(f"  [!] 请输入有效数字（收到: {raw!r}）。")
            continue
        if lo is not None and v < lo:
            print(f"  [!] 已限制到最小值 {lo}。")
            v = lo
        if hi is not None and v > hi:
            print(f"  [!] 已限制到最大值 {hi}。")
            v = hi
        return v


def _ask_int(prompt: str, default: int, lo: int | None = None, hi: int | None = None) -> int:
    while True:
        raw = input(f"{prompt} [回车保持: {default}]: ").strip()
        if not raw:
            return default
        try:
            v = int(raw)
        except ValueError:
            print(f"  [!] 请输入有效整数（收到: {raw!r}）。")
            continue
        if lo is not None and v < lo:
            print(f"  [!] 已限制到最小值 {lo}。")
            v = lo
        if hi is not None and v > hi:
            print(f"  [!] 已限制到最大值 {hi}。")
            v = hi
        return v


def _pick_from_filtered_list(
    title: str,
    items: list[dict[str, str]],
    current_label: str = "",
    allow_none: bool = False,
    allow_manual_path: bool = False,
    page_limit: int = 25,
) -> str | None:
    """Generic numbered selector supporting keyword filtering and Enter-to-keep-current.
    Returns selected item's `value`, `""` if cleared via none, or `None` if Enter pressed to keep current.
    """
    filt = ""
    while True:
        shown = [
            it for it in items
            if not filt or filt in it["label"].lower() or filt in it.get("meta", "").lower()
        ]
        filt_note = f" | 当前筛选: {filt!r}（输入 '/' 清空）" if filt else ""
        print(f"\n{title}（匹配 {len(shown)}/{len(items)} 项{filt_note}）:")
        if allow_none:
            print("  [ 0] 不使用 / 留空")
        for idx, it in enumerate(shown[:page_limit], 1):
            meta = f"  ({it['meta']})" if it.get("meta") else ""
            print(f"  [{idx:2d}] {it['label']}{meta}")
        if not shown:
            print("  (无匹配项，输入 '/' 清空筛选或换个关键词)")
        if len(shown) > page_limit:
            print(f"  ... 还有 {len(shown) - page_limit} 项，可输入 '/关键词' 缩小范围")

        hint_parts = ["输入编号"]
        hint_parts.append("'/关键词' 筛选")
        if allow_manual_path:
            hint_parts.append("或直接粘贴路径")
        if current_label:
            hint_parts.append(f"回车保持 [{current_label}]")
        else:
            hint_parts.append("回车跳过")
        raw = input(f"请选择 ({'，'.join(hint_parts)}): ").strip()

        if raw == "":
            return None
        if raw.startswith("/"):
            filt = raw[1:].strip().lower()
            continue
        if allow_none and raw == "0":
            return ""
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(shown[:page_limit]):
                return shown[idx - 1]["value"]
            print(f"  [!] 编号超出范围 1..{len(shown[:page_limit])}，请重试。")
            continue
        if allow_manual_path:
            return raw.strip('"')
        # Match substring directly if exactly 1 match or exact name
        exact = [it for it in shown if it["label"].lower() == raw.lower() or it["value"].lower() == raw.lower()]
        if exact:
            return exact[0]["value"]
        sub = [it for it in shown if raw.lower() in it["label"].lower()]
        if len(sub) == 1:
            return sub[0]["value"]
        filt = raw.lower()


def _step_1_route_and_base(cfg: ProjectConfig) -> None:
    print("\n================ [第 1/6 步] 路线选择与基底来源 ================")
    routes = [
        ("hd2_mod", "路线 2：现成 HD2 角色 Mod 基底（hd2_mod，推荐主力路线）"),
        ("vrc_ias_pack", "路线 1A：VRChat 素体打包 + 天际服装拟合（vrc_ias_pack）"),
        ("vrc_fbx", "路线 1B：VRChat FBX 直出（vrc_fbx，支持 VRC 服装与 lilToon）"),
    ]
    cur = cfg.body.preset if cfg.body.preset in {r[0] for r in routes} else "hd2_mod"
    for idx, (code, desc) in enumerate(routes, 1):
        mark = " <- 当前" if code == cur else ""
        print(f"  [{idx}] {code:12s} - {desc}{mark}")
    raw = input(f"选择路线编号 [回车保持: {cur}]: ").strip()
    if raw.isdigit() and 1 <= int(raw) <= len(routes):
        cfg.body.preset = routes[int(raw) - 1][0]
    elif raw in {r[0] for r in routes}:
        cfg.body.preset = raw

    if cfg.body.preset != "hd2_mod":
        cfg.body.base_hd2_mod = ""
        cfg.body.base_hd2_material_mod = ""

    if cfg.body.preset in ("vrc_ias_pack", "vrc_fbx"):
        cfg.body.vrc_fbx = _ask_str("输入 VRChat 角色源路径（.fbx / .zip / .7z / 目录）", cfg.body.vrc_fbx)
        if cfg.body.preset == "vrc_ias_pack":
            cfg.body.vrc_base_only = _ask_bool("仅生成可复用素体基座（跳过服装拟合）？", cfg.body.vrc_base_only)
        if cfg.body.preset == "vrc_fbx":
            cfg.body.vrc_outfit_fbx = _ask_str("可选 VRChat 服装包路径（留空则搭配天际服装）", cfg.body.vrc_outfit_fbx)
            if cfg.body.vrc_outfit_fbx:
                cfg.body.vrc_outfit_color = _ask_str("VRC 服装配色变体", cfg.body.vrc_outfit_color or "White")
            cfg.body.vrc_liltoon_shaders = _ask_bool("启用 lilToon 原生着色器移植？", cfg.body.vrc_liltoon_shaders)
    elif cfg.body.preset == "hd2_mod":
        mods = discover_hd2_base_mods(Path(cfg.paths.hd2_mods_library))
        mod_items = [
            {
                "label": m["name"],
                "value": m["name"],
                "meta": f"{m['kind']}, vis={m['visual_units']}, spare={m['spare_units']}, mat={len(m['material_dirs'])}",
            }
            for m in mods
        ]
        chosen_mod = _pick_from_filtered_list(
            "选择 HD2 基底角色 Mod",
            mod_items,
            current_label=cfg.body.base_hd2_mod,
            allow_manual_path=True,
        )
        if chosen_mod is not None:
            cfg.body.base_hd2_mod = chosen_mod

        # Optional material pack selection when multiple `-材质包` / `-material` exist
        matched_info = next((m for m in mods if m["name"].lower() == cfg.body.base_hd2_mod.lower()), None)
        if matched_info and matched_info["material_dirs"]:
            mat_items = [
                {"label": Path(mp).name, "value": mp, "meta": "材质包"}
                for mp in matched_info["material_dirs"]
            ]
            if len(mat_items) > 1 or cfg.body.base_hd2_material_mod:
                chosen_mat = _pick_from_filtered_list(
                    "检测到多个关联材质包（-材质包 / -material），可指定或回车自动匹配",
                    mat_items,
                    current_label=Path(cfg.body.base_hd2_material_mod).name if cfg.body.base_hd2_material_mod else "自动关联首个",
                    allow_none=True,
                    allow_manual_path=True,
                )
                if chosen_mat is not None:
                    cfg.body.base_hd2_material_mod = chosen_mat
        if _ask_bool("是否调整 Blender 笼式拟合强度与防穿模间隙？", False):
            cfg.body.surface_fit_strength = _ask_float("  笼式拟合强度 (0.0..1.5)", cfg.body.surface_fit_strength, 0.0, 1.5)
            cfg.body.clearance_mm = _ask_float("  皮肤防穿模最小间隙 (mm)", cfg.body.clearance_mm, 0.0, 15.0)


def _step_2_bodyslide(cfg: ProjectConfig) -> None:
    print("\n================ [第 2/6 步] BodySlide 身型预设与体重 ================")
    vfs = Mo2Vfs(cfg)
    presets = sorted(discover_all_presets(vfs).values(), key=lambda p: p.name.lower())
    preset_items = [
        {"label": pr.name, "value": pr.name, "meta": f"big={len(pr.big)}, xml={pr.source_xml.name}"}
        for pr in presets
    ]
    chosen_bs = _pick_from_filtered_list(
        "选择素体 BodySlide 身型预设",
        preset_items,
        current_label=cfg.body.bodyslide_preset or "Default Curvy 3BA",
        allow_none=True,
        allow_manual_path=True,
    )
    if chosen_bs is not None:
        cfg.body.bodyslide_preset = chosen_bs or "none"

    if _ask_bool("是否为服装单独指定不同的 BodySlide 预设？（默认继承素体预设）", bool(cfg.outfit.bodyslide_preset)):
        chosen_obs = _pick_from_filtered_list(
            "选择服装 BodySlide 身型预设",
            preset_items,
            current_label=cfg.outfit.bodyslide_preset or "继承素体预设",
            allow_none=True,
            allow_manual_path=True,
        )
        if chosen_obs is not None:
            cfg.outfit.bodyslide_preset = chosen_obs
    else:
        cfg.outfit.bodyslide_preset = ""

    w_default = cfg.body.weight or "100"
    w_raw = _ask_str("输入角色体重 (100=最大体型, 0=最小体型, 支持 0..100 连续插值)", w_default)
    cfg.body.weight = w_raw
    cfg.outfit.weight = w_raw


def _step_3_outfit(cfg: ProjectConfig) -> None:
    if cfg.body.preset == "vrc_ias_pack" and cfg.body.vrc_base_only:
        print("\n================ [第 3/6 步] 天际服装 Mod（仅素体模式跳过） ================")
        return
    print("\n================ [第 3/6 步] 天际服装 Mod、部件与配色 ================")
    outfit_mods = discover_outfit_mods(cfg)
    om_items = [
        {
            "label": m["name"],
            "value": m["path"],
            "meta": f"{'启用' if m['enabled'] else '未启用'}, {'OSP' if m['has_osp'] else 'NIF'}{'+ESP' if m['has_esp'] else ''}",
        }
        for m in outfit_mods
    ]
    chosen_mod = _pick_from_filtered_list(
        "选择 MO2 天际服装 Mod 目录",
        om_items,
        current_label=Path(cfg.outfit.mod_dir).name if cfg.outfit.mod_dir else "",
        allow_manual_path=True,
    )
    if chosen_mod is not None:
        cfg.outfit.mod_dir = chosen_mod

    if cfg.outfit.mod_dir:
        select_outfit_parts_and_colors(cfg, ask_toggleable=True)
        cfg.outfit.deduplicate_embedded_body = _ask_bool("自动去除服装内嵌重复素体网格？", cfg.outfit.deduplicate_embedded_body)
        if _ask_bool("是否额外排除特定 Shape 子网格名？", bool(cfg.outfit.exclude_shapes)):
            raw_sh = _ask_str("输入要排除的 Shape 名称子串（逗号分隔）", ",".join(cfg.outfit.exclude_shapes))
            cfg.outfit.exclude_shapes = [x.strip() for x in raw_sh.split(",") if x.strip()]
    else:
        print("  [!] 未指定服装 Mod 目录，跳过部件与配色选择。")


def _step_4_and_5_rig_and_materials(cfg: ProjectConfig) -> None:
    print("\n================ [第 4~5/6 步] 骨架体态、物理链与材质处理 ================")
    print(
        f"  当前配置: IAS自定义女骨={cfg.rig.ias_custom_skeleton}, 体态强度={cfg.rig.ias_posture_strength}, "
        f"物理骨={cfg.rig.export_jigglebones} (胸臀={cfg.rig.ias_breast_butt_physics}, 乳摇={cfg.rig.ias_breast_physics}, 碰撞体={cfg.rig.ias_body_colliders}), "
        f"贴图上限={cfg.materials.max_texture_size}, 自发光={cfg.materials.emissive_anim_mode}"
    )
    if not _ask_bool("是否调整骨架、体态、物理或材质高级选项？", False):
        return

    print("\n--- 第 4 步：骨架、体态与物理 ---")
    cfg.rig.ias_custom_skeleton = _ask_bool("启用 IAS 自定义女性比例骨骼？", cfg.rig.ias_custom_skeleton)
    if cfg.rig.ias_custom_skeleton:
        cfg.rig.ias_posture_strength = _ask_float("女性静息体态修正强度 (0.0..1.5)", cfg.rig.ias_posture_strength, 0.0, 1.5)
        cfg.rig.ias_scale = _ask_float("IAS 整体身高缩放倍率", cfg.rig.ias_scale, 0.5, 1.5)
        cfg.rig.ias_preserve_twist_bones = _ask_bool("映射 Twist 骨防止持枪拧腕变形？", cfg.rig.ias_preserve_twist_bones)
    cfg.rig.export_jigglebones = _ask_bool("导出物理弹簧骨（SMP / 胸臀 / 发裙）？", cfg.rig.export_jigglebones)
    if cfg.rig.export_jigglebones:
        cfg.rig.ias_breast_butt_physics = _ask_bool("启用胸臀软体弹簧链？", cfg.rig.ias_breast_butt_physics)
        if cfg.rig.ias_breast_butt_physics:
            cfg.rig.ias_breast_physics = _ask_bool("启用胸部弹簧链（乳摇）？", cfg.rig.ias_breast_physics)
        cfg.rig.ias_body_colliders = _ask_bool("启用头/胸/臀/大腿球形防穿模碰撞体？", cfg.rig.ias_body_colliders)
        cfg.rig.jiggle_stiffness = _ask_float("物理弹簧刚度", cfg.rig.jiggle_stiffness, 1.0, 2000.0)
        cfg.rig.jiggle_damping = _ask_float("物理弹簧阻尼", cfg.rig.jiggle_damping, 0.0, 200.0)

    print("\n--- 第 5 步：材质与贴图 ---")
    cfg.materials.max_texture_size = _ask_int("贴图最大边长上限 (1024/2048/4096)", cfg.materials.max_texture_size, 256, 8192)
    cfg.materials.convert_msn_to_tsn = _ask_bool("写实头模 _msn 转切线空间法线？", cfg.materials.convert_msn_to_tsn)
    cfg.materials.include_normal_maps = _ask_bool("导出服装法线贴图 (_n.dds)？", cfg.materials.include_normal_maps)
    cfg.materials.flip_normal_green = _ask_bool("翻转法线绿通道 Y？", cfg.materials.flip_normal_green)
    cfg.materials.native_translucent_latex = _ask_bool("启用原生 DXBC 半透乳胶着色器？", cfg.materials.native_translucent_latex)
    em_modes = ["none", "pulse", "wave", "pulse_wave", "scanline", "flicker", "rainbow"]
    raw_em = _ask_str(f"自发光 GPU 动画模式 ({'/'.join(em_modes)})", cfg.materials.emissive_anim_mode)
    if raw_em in em_modes:
        cfg.materials.emissive_anim_mode = raw_em
    else:
        print(f"  [!] 未识别的自发光模式 '{raw_em}'（保持 {cfg.materials.emissive_anim_mode}）")
    cfg.materials.semi_transparent_dither = _ask_bool("对半透明衣物启用 alpha_test 抖动透明？", cfg.materials.semi_transparent_dither)
    if cfg.materials.semi_transparent_dither:
        cfg.materials.alpha_test_threshold = _ask_float("Alpha 裁切阈值 (0.05..0.95)", cfg.materials.alpha_test_threshold, 0.05, 0.95)
    from .material_presets import (
        list_material_presets,
        list_outfit_material_profiles,
        parse_material_preset_cli_args,
        resolve_profile_name,
        suggest_outfit_material_profile,
    )

    suggested_prof = suggest_outfit_material_profile(
        config_name=cfg.name,
        outfit_mod_dir=cfg.outfit.mod_dir,
    )
    if suggested_prof is not None and not cfg.materials.material_profile:
        print(f"  [推荐材质方案] 检测到服装匹配内置材质方案: {suggested_prof.name} ({suggested_prof.label_zh})")
    prof_names = ", ".join(p.name for p in list_outfit_material_profiles())
    raw_prof = _ask_str(
        f"  选择整套服装材质升级方案（可选: {prof_names}；输入 none 清空）",
        cfg.materials.material_profile or (suggested_prof.name if suggested_prof is not None else ""),
    )
    if not raw_prof.strip() or raw_prof.strip().lower() in ("none", "off", "clear"):
        cfg.materials.material_profile = ""
    else:
        canon_prof = resolve_profile_name(raw_prof)
        if canon_prof is None:
            print(f"  [!] 未识别的材质方案 '{raw_prof}'（保持原设置）")
        else:
            cfg.materials.material_profile = canon_prof

    cfg.materials.zero_prereq_presets = _ask_bool(
        "强制材质预设保持零前置包（不引入半透明 render_config 前置 ZIP）？",
        cfg.materials.zero_prereq_presets,
    )
    cfg.materials.auto_material_presets = _ask_bool(
        "自动按天际 NIF 着色器与部件名匹配材质多样性预设（黑丝/薄纱/金属/皮革/丝绒等）？",
        cfg.materials.auto_material_presets,
    )
    if _ask_bool("是否为指定部件手动设置材质预设（如 stocking=stocking, jacket=iridescent_pvc）？", bool(cfg.materials.material_presets)):
        print("  可选预设: " + ", ".join(p.name for p in list_material_presets()))
        cur_mp = ", ".join(f"{k}={v}" for k, v in cfg.materials.material_presets.items())
        raw_mp = _ask_str("  输入 部件子串=预设名（逗号分隔，留空清空）", cur_mp)
        if not raw_mp.strip():
            cfg.materials.material_presets = {}
        else:
            try:
                cfg.materials.material_presets = parse_material_preset_cli_args([x.strip() for x in raw_mp.split(",") if x.strip()])
            except ValueError as exc:
                print(f"  [!] 材质预设解析失败（保持原设置）: {exc}")


def _step_6_export(cfg: ProjectConfig) -> None:
    print("\n================ [第 6/6 步] 目标护甲、输出模式与导出设置 ================")
    detected_armor = ""
    if cfg.body.preset == "hd2_mod" and cfg.body.base_hd2_mod:
        try:
            bm = resolve_hd2_base_mod(cfg, cfg.body.base_hd2_mod)
            detected_armor = bm.detected_armor_code or ""
            if detected_armor:
                print(f"  [检测] 基底 HD2 Mod 对应原版护甲代号为: {detected_armor}")
        except Exception:
            pass

    armors = list_ias_armors(cfg)
    armor_items = [
        {"label": a["code"], "value": a["code"], "meta": f"{a['body_label']} | {a['body_units']}u"}
        for a in armors
    ]
    default_armor = detected_armor or cfg.hd2.ias_armor or "DP-8"
    chosen_armor = _pick_from_filtered_list(
        "选择目标替换原版护甲代号",
        armor_items,
        current_label=default_armor,
        allow_manual_path=False,
    )
    cfg.hd2.ias_armor = chosen_armor if chosen_armor is not None else default_armor

    raw_extra = _ask_str("额外并入同一 native.zip 的护甲代号（逗号分隔，留空跳过）", ", ".join(cfg.hd2.extra_native_armors))
    cfg.hd2.extra_native_armors = [x.strip() for x in raw_extra.split(",") if x.strip()]

    modes = [
        ("both", "同时产出 IAS 2.0 单包（*_ias2.zip，未检测到 2.0 则自动回退 1.x 双包）与原生包（*_native.zip）"),
        ("ias", "仅产出 IAS 包（默认 IAS 2.0 单包，支持自定义女性骨骼与物理）"),
        ("native", "仅产出原生骨架替换包（无需 IAS）"),
    ]
    cur_mode = cfg.hd2.output_mode or "both"
    for idx, (mc, md) in enumerate(modes, 1):
        mark = " <- 当前" if mc == cur_mode else ""
        print(f"  [{idx}] {mc:6s} - {md}{mark}")
    raw_m = input(f"选择导出模式编号 [回车保持: {cur_mode}]: ").strip()
    if raw_m.isdigit() and 1 <= int(raw_m) <= len(modes):
        cfg.hd2.output_mode = modes[int(raw_m) - 1][0]
    elif raw_m in {m[0] for m in modes}:
        cfg.hd2.output_mode = raw_m

    if cfg.hd2.output_mode in ("both", "ias"):
        fmts = ["auto", "v2", "v1", "both"]
        raw_fmt = _ask_str(f"IAS 输出格式 ({'/'.join(fmts)})", cfg.hd2.ias_format or "auto")
        if raw_fmt in fmts:
            cfg.hd2.ias_format = raw_fmt
        cfg.hd2.author = _ask_str("作者署名 (写入 IAS 2.0 mod_info.json)", cfg.hd2.author or "SkyrimToHD2")

    # Suggest a sensible default mod name when still generic
    if cfg.name == "skyrim_to_hd2_outfit" and cfg.outfit.mod_dir:
        raw_stem = Path(cfg.outfit.mod_dir).name.lower()
        clean_stem = "".join(c if c.isalnum() else "_" for c in raw_stem).strip("_")
        while "__" in clean_stem:
            clean_stem = clean_stem.replace("__", "_")
        if clean_stem:
            cfg.name = clean_stem[:40]
    cfg.name = _ask_str("输入输出 Mod 名称", cfg.name)
    default_out = str(Path(__file__).resolve().parent.parent / "out" / cfg.name)
    is_generic_out = "skyrim_to_hd2_outfit" in cfg.output_dir
    cfg.output_dir = _ask_str("输入构建输出目录", default_out if is_generic_out else cfg.output_dir)

    cfg.hd2.package_as_zip = _ask_bool("自动打包为可导入的 .zip 归档？", cfg.hd2.package_as_zip)
    comps = ["off", "zip9", "lzma2", "both"]
    raw_cmp = _ask_str(f"构建后压缩方式 ({'/'.join(comps)})", cfg.hd2.package_compression or "off")
    if raw_cmp in comps:
        cfg.hd2.package_compression = raw_cmp
    cfg.hd2.lift_sole_to_ground = _ask_bool("启用高跟/鞋底贴地抬升？", cfg.hd2.lift_sole_to_ground)
    cfg.preview.enabled = _ask_bool("构建后渲染多视角预览图？", cfg.preview.enabled)
    if cfg.preview.enabled and _ask_bool("同时生成诊断图（fit=穿模热力图, normals=翻面检查）？", bool(cfg.preview.diagnostics)):
        cfg.preview.diagnostics = ["fit", "normals"]
    elif cfg.preview.enabled and not cfg.preview.diagnostics:
        cfg.preview.diagnostics = []


def run_interactive_wizard(cfg: ProjectConfig, output_config_path: str | Path = "") -> Path:
    """Walk the user through all 6 conversion steps interactively and save the resulting config JSON."""
    print("\n============================================================")
    print("       SkyrimToHD2 全流程交互向导（每步回车保留默认值）")
    print("  [免责声明] 使用他人 Mod/模型制作与发布前请务必征得原作者同意。")
    print("============================================================")

    _step_1_route_and_base(cfg)
    _step_2_bodyslide(cfg)
    _step_3_outfit(cfg)
    _step_4_and_5_rig_and_materials(cfg)
    _step_6_export(cfg)

    issues = cfg.validate(check_paths=True)
    if issues:
        print("\n[配置检查]")
        for iss in issues:
            tag = "ERROR" if iss.level == "error" else "WARN "
            print(f"  [{tag}] {iss.field}: {iss.message}")

    if not output_config_path:
        default_cfg = Path(__file__).resolve().parent.parent / "configs" / f"{cfg.name}.json"
        output_config_path = _ask_str("\n保存配置文件路径", str(default_cfg))

    saved = cfg.save(output_config_path)
    print(f"\n[OK] 全流程配置已保存至: {saved}")
    print(
        f"     路线={cfg.body.preset} (hd2={cfg.body.base_hd2_mod or '-'}), "
        f"预设={cfg.body.bodyslide_preset}, 体重={cfg.body.weight}, "
        f"服装={Path(cfg.outfit.mod_dir).name if cfg.outfit.mod_dir else '-'}, "
        f"配色={cfg.outfit.color_variant or '默认'}, 护甲={cfg.hd2.ias_armor}, "
        f"模式={cfg.hd2.output_mode}, IAS格式={cfg.hd2.ias_format}"
    )
    return saved

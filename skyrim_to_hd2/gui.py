"""Desktop GUI for SkyrimToHD2 built with standard-library tkinter/ttk.

Provides visual configuration for both active routes (Route 1: VRChat, Route 2: HD2 base mod),
inspect/prereq/build actions, live log output, and a first-run modal disclaimer confirmation
dialog that remembers acceptance locally across runs.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any

from .bodyslide import discover_all_presets
from .config import ProjectConfig, ValidationIssue
from .disclaimer import (
    DISCLAIMER_BODY,
    DISCLAIMER_CHECKBOX_LABEL,
    DISCLAIMER_TITLE,
    is_disclaimer_accepted,
    record_disclaimer_acceptance,
)
from .hd2_base_mod import discover_hd2_base_mods
from .ias_exporter import list_ias_armors
from .material_advisor import format_material_recommendations, inspect_config_materials
from .material_presets import list_outfit_material_profiles
from .mo2 import Mo2Vfs, discover_outfit_mods
from .native_shader_mat import build_translucent_prerequisite_zip, game_build_fingerprint
from .pipeline import BuildReport, inspect_project, run_pipeline
from .selector import apply_part_selection, scan_outfit_catalog


def _format_disclaimer_checkbox_label() -> str:
    return DISCLAIMER_CHECKBOX_LABEL


def discover_config_files(configs_dir: Path | None = None) -> list[Path]:
    """List selectable JSON config files inside `configs/` (real configs first, examples last)."""
    base = configs_dir if configs_dir is not None else (_repo_root() / "configs")
    if not base.is_dir():
        return []
    files = sorted(base.glob("*.json"), key=lambda p: (p.name.endswith(".example.json"), p.name.lower()))
    return [p for p in files if p.is_file()]


def find_preview_images(output_dir: str | Path) -> list[Path]:
    """Find generated preview and diagnostic PNG sheets in an output directory."""
    out = Path(output_dir)
    if not out.is_dir():
        return []
    found: list[Path] = []
    for pattern in ("*_preview_*.png", "*_diag_*.png"):
        found.extend(sorted(out.glob(pattern)))
    seen: set[str] = set()
    unique: list[Path] = []
    for p in found:
        key = str(p.resolve()).lower()
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def _enable_windows_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
    except Exception:
        pass


def update_dotenv_file(env_path: Path, updates: dict[str, str]) -> Path:
    """Safely create or update selected keys in a .env file while preserving other entries."""
    lines: list[str] = []
    if env_path.is_file():
        lines = env_path.read_text(encoding="utf-8").splitlines()
    remaining = dict(updates)
    out_lines: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or "=" not in raw:
            out_lines.append(raw)
            continue
        key = raw.split("=", 1)[0].strip()
        if key in remaining:
            out_lines.append(f"{key}={remaining.pop(key)}")
        else:
            out_lines.append(raw)
    for key, val in remaining.items():
        out_lines.append(f"{key}={val}")
    env_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return env_path


def _split_csv(value: str) -> list[str]:
    return [tok.strip() for tok in value.split(",") if tok.strip()]


def _safe_float(value: str, default: float) -> float:
    try:
        return float(value.strip())
    except (ValueError, AttributeError):
        return default


def _safe_int(value: str, default: int) -> int:
    try:
        return int(value.strip())
    except (ValueError, AttributeError):
        return default


class _QueueStream:
    """Redirect print/stdout writes from worker threads into a thread-safe UI queue."""

    def __init__(self, q: queue.Queue[tuple[str, Any]]) -> None:
        self._q = q

    def write(self, data: str) -> int:
        if data:
            self._q.put(("log", data))
        return len(data)

    def flush(self) -> None:
        pass


class DisclaimerDialog(tk.Toplevel):
    """Modal popup requiring explicit checkbox opt-in before producing mod files."""

    def __init__(self, parent: tk.Misc, action_label: str) -> None:
        super().__init__(parent)
        self.accepted = False
        self.title(DISCLAIMER_TITLE)
        self.transient(parent)
        self.grab_set()
        self.resizable(True, True)
        self.minsize(620, 410)
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)

        frame = ttk.Frame(self, padding=14)
        frame.pack(fill="both", expand=True)

        header = ttk.Label(
            frame,
            text=f"即将执行：{action_label}（必须手动确认后才可继续）",
            font=("", 10, "bold"),
        )
        header.pack(anchor="w", pady=(0, 8))

        text_box = scrolledtext.ScrolledText(frame, wrap="word", height=16, width=78)
        text_box.insert("1.0", DISCLAIMER_BODY)
        text_box.configure(state="disabled")
        text_box.pack(fill="both", expand=True, pady=(0, 10))

        self._agree_var = tk.BooleanVar(value=False)
        chk = ttk.Checkbutton(
            frame,
            text=_format_disclaimer_checkbox_label(),
            variable=self._agree_var,
            command=self._sync_button_state,
        )
        chk.pack(anchor="w", pady=(0, 12))

        btns = ttk.Frame(frame)
        btns.pack(fill="x")
        self._confirm_btn = ttk.Button(
            btns,
            text="确认并继续 / Confirm & Continue",
            state="disabled",
            command=self._on_confirm,
        )
        self._confirm_btn.pack(side="right", padx=(8, 0))
        ttk.Button(btns, text="取消 / Cancel", command=self._on_cancel).pack(side="right")

        self.update_idletasks()
        self._center_on_parent(parent)

    def _center_on_parent(self, parent: tk.Misc) -> None:
        try:
            px = parent.winfo_rootx() + (parent.winfo_width() - self.winfo_width()) // 2
            py = parent.winfo_rooty() + (parent.winfo_height() - self.winfo_height()) // 2
            self.geometry(f"+{max(0, px)}+{max(0, py)}")
        except tk.TclError:
            pass

    def _sync_button_state(self) -> None:
        self._confirm_btn.configure(state="normal" if self._agree_var.get() else "disabled")

    def _on_confirm(self) -> None:
        if not self._agree_var.get():
            return
        self.accepted = True
        self.destroy()

    def _on_cancel(self) -> None:
        self.accepted = False
        self.destroy()


class OutfitPartSelectorDialog(tk.Toplevel):
    """Modal Treeview dialog for toggling outfit parts, inspecting conflicts, and picking color variants."""

    def __init__(
        self,
        parent: tk.Misc,
        cfg: ProjectConfig,
        catalog: dict[str, Any],
    ) -> None:
        super().__init__(parent)
        self.applied = False
        self._cfg = cfg
        self._parts: list[dict[str, Any]] = list(catalog.get("parts") or [])
        self._variants: list[dict[str, Any]] = list(catalog.get("color_variants") or [])
        self._excluded: set[int] = set()

        # Seed current excluded state from existing config filters
        cur_exc = [x.lower() for x in cfg.outfit.exclude_nifs]
        cur_inc = [x.lower() for x in cfg.outfit.include_nifs]
        if cur_exc:
            for p in self._parts:
                if any(ex in p["label"].lower() or ex in p["path"].lower() for ex in cur_exc):
                    self._excluded.add(p["index"])
        elif cur_inc:
            for p in self._parts:
                if not any(inc in p["label"].lower() or inc in p["path"].lower() for inc in cur_inc):
                    self._excluded.add(p["index"])

        mod_name = Path(cfg.outfit.mod_dir).name if cfg.outfit.mod_dir else "Outfit"
        self.title(f"部件与配色选择 - {mod_name}")
        self.transient(parent)
        self.grab_set()
        self.geometry("860x500")
        self.minsize(720, 380)

        frame = ttk.Frame(self, padding=10)
        frame.pack(fill="both", expand=True)

        ttk.Label(
            frame,
            text=f"共 {len(self._parts)} 个部件（双击行或点击按钮切换保留/排除；存在前缀冲突时会自动改用精确 include_nifs）",
        ).pack(anchor="w", pady=(0, 6))

        cols = ("keep", "label", "tris", "slots", "diffuse", "variants", "conflicts")
        self._tree = ttk.Treeview(frame, columns=cols, show="headings", selectmode="extended")
        headings = [
            ("keep", "状态", 60),
            ("label", "部件名", 190),
            ("tris", "面数", 70),
            ("slots", "槽位", 75),
            ("diffuse", "默认贴图", 160),
            ("variants", "变种", 55),
            ("conflicts", "冲突提示", 200),
        ]
        for key, label, width in headings:
            self._tree.heading(key, text=label)
            self._tree.column(key, width=width, anchor="center" if key in ("keep", "tris", "variants") else "w")

        vsb = ttk.Scrollbar(frame, orient="vertical", command=self._tree.yview)
        self._tree.configure(yscrollcommand=vsb.set)
        tree_box = ttk.Frame(frame)
        tree_box.pack(fill="both", expand=True, pady=(0, 8))
        self._tree.pack(in_=tree_box, side="left", fill="both", expand=True)
        vsb.pack(in_=tree_box, side="right", fill="y")
        self._tree.bind("<Double-1>", lambda _e: self._toggle_selected())

        ctrl = ttk.Frame(frame)
        ctrl.pack(fill="x", pady=(0, 8))
        ttk.Button(ctrl, text="切换选中项", command=self._toggle_selected).pack(side="left", padx=(0, 6))
        ttk.Button(ctrl, text="全部保留", command=self._keep_all).pack(side="left", padx=(0, 6))
        ttk.Button(ctrl, text="自动排除重复网格", command=self._auto_exclude_dups).pack(side="left", padx=(0, 16))
        ttk.Label(ctrl, text="全局配色:").pack(side="left", padx=(0, 4))
        var_names = [""] + [v["name"] for v in self._variants]
        self._color_var = tk.StringVar(value=cfg.outfit.color_variant)
        ttk.Combobox(ctrl, textvariable=self._color_var, values=var_names, width=22).pack(side="left")

        btns = ttk.Frame(frame)
        btns.pack(fill="x")
        ttk.Button(btns, text="应用到当前配置", command=self._on_apply).pack(side="right", padx=(8, 0))
        ttk.Button(btns, text="取消", command=self.destroy).pack(side="right")

        self._reload_rows()

    def _reload_rows(self) -> None:
        self._tree.delete(*self._tree.get_children())
        for p in self._parts:
            idx = p["index"]
            keep_lbl = "排除" if idx in self._excluded else "保留"
            slots_txt = ",".join(str(s) for s in p.get("slots") or []) or "-"
            conflicts = ", ".join(p.get("conflicts_with") or [])
            self._tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(
                    keep_lbl,
                    p["label"],
                    f"{p.get('triangles', 0):,}",
                    slots_txt,
                    p.get("default_diffuse") or "-",
                    len(p.get("variants") or {}),
                    conflicts,
                ),
            )

    def _toggle_selected(self) -> None:
        sel = self._tree.selection()
        if not sel:
            return
        for iid in sel:
            idx = int(iid)
            if idx in self._excluded:
                self._excluded.remove(idx)
            else:
                self._excluded.add(idx)
        self._reload_rows()

    def _keep_all(self) -> None:
        self._excluded.clear()
        self._reload_rows()

    def _auto_exclude_dups(self) -> None:
        seen: set[tuple[tuple[str, ...], int]] = set()
        self._excluded.clear()
        for p in self._parts:
            sig = (tuple(p.get("shape_names") or []), int(p.get("triangles") or 0))
            if sig in seen and sig[1] > 0:
                self._excluded.add(p["index"])
            else:
                seen.add(sig)
        self._reload_rows()

    def _on_apply(self) -> None:
        apply_part_selection(self._cfg, self._parts, self._excluded)
        self._cfg.outfit.color_variant = self._color_var.get().strip()
        self.applied = True
        self.destroy()


def ask_disclaimer_confirmation(parent: tk.Misc, action_label: str, *, force: bool = False) -> bool:
    """Show the modal disclaimer dialog on first run (or when `force=True`) and persist acceptance."""
    if not force and is_disclaimer_accepted():
        return True
    dlg = DisclaimerDialog(parent, action_label)
    parent.wait_window(dlg)
    if dlg.accepted:
        record_disclaimer_acceptance("gui")
    return dlg.accepted


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


class SkyrimToHD2App(tk.Tk):
    """Main Tkinter desktop window for SkyrimToHD2."""

    def __init__(self, initial_config: ProjectConfig | None = None, config_path: str = "") -> None:
        super().__init__()
        self.title("SkyrimToHD2")
        self.geometry("980x780")
        self.minsize(820, 660)

        self._config_path = config_path
        self._cfg = initial_config or ProjectConfig()
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._action_buttons: list[ttk.Button] = []
        self._quick_configs: dict[str, Path] = {}
        self._loading = False
        self._dirty = False

        self._init_vars()
        self._build_ui()
        self._refresh_quick_configs()
        self._load_config_into_vars(self._cfg)
        self._update_route_frames()
        self._update_title()
        self.after(100, self._poll_queue)

    def _init_vars(self) -> None:
        self.v_name = tk.StringVar()
        self.v_output_dir = tk.StringVar()
        self.v_preset = tk.StringVar(value="hd2_mod")

        # Route 2 (hd2_mod)
        self.v_base_hd2_mod = tk.StringVar()
        self.v_base_hd2_material_mod = tk.StringVar()
        self.v_surface_fit_strength = tk.StringVar(value="1.0")
        self.v_clearance_mm = tk.StringVar(value="3.2")

        # Route 1 (VRChat)
        self.v_vrc_fbx = tk.StringVar()
        self.v_vrc_archive_password = tk.StringVar()
        self.v_vrc_outfit_fbx = tk.StringVar()
        self.v_vrc_outfit_avatar = tk.StringVar()
        self.v_vrc_outfit_color = tk.StringVar(value="White")
        self.v_vrc_liltoon = tk.BooleanVar(value=True)
        self.v_vrc_base_only = tk.BooleanVar(value=False)
        self.v_vrc_fit_body = tk.BooleanVar(value=True)

        # BodySlide & Outfit
        self.v_bodyslide_preset = tk.StringVar(value="Default Curvy 3BA")
        self.v_weight = tk.StringVar(value="100")
        self.v_outfit_mod_dir = tk.StringVar()
        self.v_outfit_bodyslide = tk.StringVar()
        self.v_color_variant = tk.StringVar()
        self.v_toggleable_parts = tk.StringVar()
        self.v_include_nifs = tk.StringVar()
        self.v_exclude_nifs = tk.StringVar()
        self.v_exclude_shapes = tk.StringVar()
        self.v_quick_cfg = tk.StringVar()

        # Materials
        self.v_material_profile = tk.StringVar()
        self.v_auto_mat_presets = tk.BooleanVar(value=False)
        self.v_zero_prereq = tk.BooleanVar(value=False)
        self.v_native_latex = tk.BooleanVar(value=True)
        self.v_emissive_mode = tk.StringVar(value="pulse_wave")
        self.v_max_tex_size = tk.StringVar(value="2048")

        # Rig & Export
        self.v_output_mode = tk.StringVar(value="both")
        self.v_ias_format = tk.StringVar(value="auto")
        self.v_ias_armor = tk.StringVar(value="DP-8")
        self.v_extra_native_armors = tk.StringVar()
        self.v_author = tk.StringVar(value="SkyrimToHD2")
        self.v_compression = tk.StringVar(value="off")
        self.v_auto_import = tk.BooleanVar(value=False)
        self.v_confirm_import = tk.BooleanVar(value=False)
        self.v_import_target = tk.StringVar(value="auto")
        self.v_import_replace = tk.BooleanVar(value=True)
        self.v_import_restart = tk.BooleanVar(value=True)
        self.v_add_to_profile = tk.StringVar()
        self.v_ias_custom_skel = tk.BooleanVar(value=True)
        self.v_ias_posture = tk.StringVar(value="1.0")
        self.v_ias_breast_phys = tk.BooleanVar(value=True)
        self.v_ias_bb_phys = tk.BooleanVar(value=True)
        self.v_ias_colliders = tk.BooleanVar(value=True)
        self.v_preview_enabled = tk.BooleanVar(value=True)
        self.v_preview_size = tk.StringVar(value="720")
        self.v_diag_fit = tk.BooleanVar(value=False)
        self.v_diag_normals = tk.BooleanVar(value=False)

        # Paths
        self.v_mo2_root = tk.StringVar()
        self.v_hd2_manager_root = tk.StringVar()
        self.v_hd2_mods_library = tk.StringVar()
        self.v_hd2_game_data = tk.StringVar()
        self.v_blender_exe = tk.StringVar()
        self.v_ias_root = tk.StringVar()
        self.v_texconv = tk.StringVar()
        self.v_hd2mod_exe = tk.StringVar()

        self.v_status = tk.StringVar(value="就绪 / Ready")

        # Mark config dirty whenever the user edits any form variable (ignored during programmatic loads)
        for attr, obj in list(vars(self).items()):
            if attr.startswith("v_") and attr not in ("v_status", "v_quick_cfg") and isinstance(obj, tk.Variable):
                obj.trace_add("write", self._mark_dirty)

    def _mark_dirty(self, *_args: Any) -> None:
        if self._loading or self._dirty:
            return
        self._dirty = True
        self._update_title()

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        # Top toolbar
        top = ttk.LabelFrame(root, text="项目与配置 / Project", padding=8)
        top.pack(fill="x", pady=(0, 8))
        top.columnconfigure(1, weight=1)
        top.columnconfigure(3, weight=1)

        ttk.Label(top, text="名称 / Name:").grid(row=0, column=0, sticky="w", padx=(0, 4))
        ttk.Entry(top, textvariable=self.v_name).grid(row=0, column=1, sticky="ew", padx=(0, 10))
        ttk.Label(top, text="输出目录 / Output:").grid(row=0, column=2, sticky="w", padx=(0, 4))
        out_row = ttk.Frame(top)
        out_row.grid(row=0, column=3, sticky="ew")
        out_row.columnconfigure(0, weight=1)
        ttk.Entry(out_row, textvariable=self.v_output_dir).grid(row=0, column=0, sticky="ew")
        ttk.Button(out_row, text="浏览", width=6, command=lambda: self._browse_dir(self.v_output_dir)).grid(row=0, column=1, padx=(4, 0))

        tbtns = ttk.Frame(top)
        tbtns.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        ttk.Button(tbtns, text="打开配置 JSON", command=self._on_open_config).pack(side="left", padx=(0, 6))
        ttk.Button(tbtns, text="保存配置 JSON", command=self._on_save_config).pack(side="left", padx=(0, 12))
        ttk.Label(tbtns, text="快速切换:").pack(side="left", padx=(0, 4))
        self.cb_quick_cfg = ttk.Combobox(tbtns, textvariable=self.v_quick_cfg, state="readonly", width=32)
        self.cb_quick_cfg.pack(side="left", padx=(0, 4))
        self.cb_quick_cfg.bind("<<ComboboxSelected>>", self._on_pick_quick_config)
        ttk.Button(tbtns, text="刷新", width=5, command=self._refresh_quick_configs).pack(side="left", padx=(0, 10))
        ttk.Button(tbtns, text="免责声明", width=8, command=lambda: ask_disclaimer_confirmation(self, "查看免责声明", force=True)).pack(side="right", padx=(6, 0))
        ttk.Label(
            tbtns,
            text="使用他人资产前须征得原作者同意",
        ).pack(side="right")

        # Main tabs
        nb = ttk.Notebook(root)
        nb.pack(fill="x", pady=(0, 8))

        self._build_tab_route(nb)
        self._build_tab_outfit(nb)
        self._build_tab_export(nb)
        self._build_tab_paths(nb)

        # Action bar
        bar = ttk.Frame(root)
        bar.pack(fill="x", pady=(0, 6))

        btn_build = ttk.Button(bar, text="开始构建 (Build Mod)", command=self._on_build)
        btn_validate = ttk.Button(bar, text="校验配置 (Validate)", command=self._on_validate)
        btn_inspect = ttk.Button(bar, text="只读预检 (Inspect)", command=self._on_inspect)
        btn_prereq = ttk.Button(bar, text="刷新半透前提包", command=self._on_refresh_prereq)
        btn_open_preview = ttk.Button(bar, text="打开预览图", command=self._on_open_preview)
        btn_open_out = ttk.Button(bar, text="打开输出目录", command=self._on_open_output)

        btn_build.pack(side="left", padx=(0, 6))
        btn_validate.pack(side="left", padx=(0, 6))
        btn_inspect.pack(side="left", padx=(0, 6))
        btn_prereq.pack(side="left", padx=(0, 6))
        btn_open_out.pack(side="right")
        btn_open_preview.pack(side="right", padx=(0, 6))
        self._action_buttons.extend([btn_build, btn_validate, btn_inspect, btn_prereq])

        # Log console
        log_frame = ttk.LabelFrame(root, text="日志输出 / Output Log", padding=6)
        log_frame.pack(fill="both", expand=True)
        log_bar = ttk.Frame(log_frame)
        log_bar.pack(fill="x", pady=(0, 4))
        ttk.Button(log_bar, text="清空日志", width=8, command=self._clear_log).pack(side="right", padx=(4, 0))
        ttk.Button(log_bar, text="复制日志", width=8, command=self._copy_log).pack(side="right")
        self.log_text = scrolledtext.ScrolledText(log_frame, wrap="word", height=12, state="disabled")
        self.log_text.tag_configure("error", foreground="#b91c1c")
        self.log_text.tag_configure("warn", foreground="#b45309")
        self.log_text.tag_configure("ok", foreground="#15803d")
        self.log_text.tag_configure("section", foreground="#1d4ed8")
        self.log_text.pack(fill="both", expand=True)

        # Status bar
        status_bar = ttk.Label(root, textvariable=self.v_status, relief="sunken", anchor="w", padding=(6, 2))
        status_bar.pack(fill="x", pady=(6, 0))

    def _build_tab_route(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb, padding=10)
        nb.add(tab, text="1. 路线与基底 / Route")

        rframe = ttk.LabelFrame(tab, text="转换路线 / Conversion Route", padding=8)
        rframe.pack(fill="x", pady=(0, 8))
        for val, label in (
            ("hd2_mod", "路线 2（默认推荐）：HD2 Mod 素体 + Skyrim 服装 (hd2_mod)"),
            ("vrc_ias_pack", "路线 1A：VRChat 素体打包 + Skyrim 服装 (vrc_ias_pack)"),
            ("vrc_fbx", "路线 1B：VRChat 身体 + Skyrim/VRC 服装 (vrc_fbx)"),
        ):
            ttk.Radiobutton(
                rframe, text=label, value=val, variable=self.v_preset, command=self._update_route_frames
            ).pack(anchor="w", pady=1)

        # Route 2 frame
        self.fr_hd2 = ttk.LabelFrame(tab, text="路线 2：HD2 基底角色 Mod", padding=8)
        self.fr_hd2.columnconfigure(1, weight=1)
        ttk.Label(self.fr_hd2, text="基底角色 Mod:").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=2)
        self.cb_hd2_mod = ttk.Combobox(self.fr_hd2, textvariable=self.v_base_hd2_mod)
        self.cb_hd2_mod.grid(row=0, column=1, sticky="ew", pady=2)
        ttk.Button(self.fr_hd2, text="扫描", width=6, command=self._refresh_hd2_mods).grid(row=0, column=2, padx=(4, 0))
        ttk.Button(self.fr_hd2, text="浏览", width=6, command=lambda: self._browse_dir(self.v_base_hd2_mod)).grid(row=0, column=3, padx=(4, 0))

        ttk.Label(self.fr_hd2, text="材质包（可选）:").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(self.fr_hd2, textvariable=self.v_base_hd2_material_mod).grid(row=1, column=1, sticky="ew", pady=2)
        ttk.Button(self.fr_hd2, text="浏览", width=6, command=lambda: self._browse_dir(self.v_base_hd2_material_mod)).grid(row=1, column=3, padx=(4, 0))

        fit_row = ttk.Frame(self.fr_hd2)
        fit_row.grid(row=2, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Label(fit_row, text="笼式拟合强度 (0..1.5):").pack(side="left")
        ttk.Entry(fit_row, textvariable=self.v_surface_fit_strength, width=7).pack(side="left", padx=(4, 16))
        ttk.Label(fit_row, text="防穿模间隙 (mm):").pack(side="left")
        ttk.Entry(fit_row, textvariable=self.v_clearance_mm, width=7).pack(side="left", padx=(4, 0))

        # Route 1 frame
        self.fr_vrc = ttk.LabelFrame(tab, text="路线 1：VRChat 源模型 / 服装", padding=8)
        self.fr_vrc.columnconfigure(1, weight=1)
        ttk.Label(self.fr_vrc, text="VRC 角色源 (.fbx/.zip/.7z/目录):").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(self.fr_vrc, textvariable=self.v_vrc_fbx).grid(row=0, column=1, sticky="ew", pady=2)
        ttk.Button(self.fr_vrc, text="文件", width=6, command=lambda: self._browse_file(self.v_vrc_fbx)).grid(row=0, column=2, padx=(4, 0))
        ttk.Button(self.fr_vrc, text="目录", width=6, command=lambda: self._browse_dir(self.v_vrc_fbx)).grid(row=0, column=3, padx=(4, 0))

        ttk.Label(self.fr_vrc, text="归档密码（可选）:").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(self.fr_vrc, textvariable=self.v_vrc_archive_password, show="*").grid(row=1, column=1, sticky="ew", pady=2)

        ttk.Label(self.fr_vrc, text="VRC 服装包 (仅 1B 可选):").grid(row=2, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(self.fr_vrc, textvariable=self.v_vrc_outfit_fbx).grid(row=2, column=1, sticky="ew", pady=2)
        ttk.Button(self.fr_vrc, text="文件", width=6, command=lambda: self._browse_file(self.v_vrc_outfit_fbx)).grid(row=2, column=2, padx=(4, 0))
        ttk.Button(self.fr_vrc, text="目录", width=6, command=lambda: self._browse_dir(self.v_vrc_outfit_fbx)).grid(row=2, column=3, padx=(4, 0))

        vrc_opts = ttk.Frame(self.fr_vrc)
        vrc_opts.grid(row=3, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Label(vrc_opts, text="角色变体:").pack(side="left")
        ttk.Entry(vrc_opts, textvariable=self.v_vrc_outfit_avatar, width=12).pack(side="left", padx=(4, 10))
        ttk.Label(vrc_opts, text="配色:").pack(side="left")
        ttk.Entry(vrc_opts, textvariable=self.v_vrc_outfit_color, width=12).pack(side="left", padx=(4, 10))
        ttk.Checkbutton(vrc_opts, text="lilToon", variable=self.v_vrc_liltoon).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(vrc_opts, text="仅生成素体基座 (1A)", variable=self.v_vrc_base_only).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(vrc_opts, text="3BA 笼体贴合 (1B)", variable=self.v_vrc_fit_body).pack(side="left", padx=(0, 8))
        btn_vrc_scan = ttk.Button(vrc_opts, text="检查 VRC 网格", command=self._on_scan_vrc_meshes)
        btn_vrc_scan.pack(side="left")
        self._action_buttons.append(btn_vrc_scan)

        # BodySlide frame
        bs_fr = ttk.LabelFrame(tab, text="BodySlide 身型与体重（天际服装拟合用）", padding=8)
        bs_fr.pack(fill="x", pady=(8, 0))
        bs_fr.columnconfigure(1, weight=1)
        ttk.Label(bs_fr, text="身型预设:").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.cb_bs = ttk.Combobox(bs_fr, textvariable=self.v_bodyslide_preset)
        self.cb_bs.grid(row=0, column=1, sticky="ew")
        ttk.Button(bs_fr, text="扫描", width=6, command=self._refresh_presets).grid(row=0, column=2, padx=(4, 12))
        ttk.Label(bs_fr, text="体重 (0..100):").grid(row=0, column=3, sticky="w", padx=(0, 4))
        ttk.Entry(bs_fr, textvariable=self.v_weight, width=7).grid(row=0, column=4, sticky="w")

    def _build_tab_outfit(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb, padding=10)
        nb.add(tab, text="2. 服装与材质 / Outfit & Materials")

        of = ttk.LabelFrame(tab, text="天际 SE 服装（MO2 Mod 目录）", padding=8)
        of.pack(fill="x", pady=(0, 8))
        of.columnconfigure(1, weight=1)

        ttk.Label(of, text="服装 Mod 目录:").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=2)
        self.cb_outfit = ttk.Combobox(of, textvariable=self.v_outfit_mod_dir)
        self.cb_outfit.grid(row=0, column=1, sticky="ew", pady=2)
        ttk.Button(of, text="扫描", width=6, command=self._refresh_outfits).grid(row=0, column=2, padx=(4, 0))
        ttk.Button(of, text="浏览", width=6, command=lambda: self._browse_dir(self.v_outfit_mod_dir)).grid(row=0, column=3, padx=(4, 0))

        ttk.Label(of, text="全局配色 (color_variant):").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(of, textvariable=self.v_color_variant).grid(row=1, column=1, sticky="ew", pady=2)
        ttk.Label(of, text="可脱穿部件 (逗号分隔):").grid(row=2, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(of, textvariable=self.v_toggleable_parts).grid(row=2, column=1, sticky="ew", pady=2)
        ttk.Label(of, text="服装单独预设 (留空继承):").grid(row=3, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(of, textvariable=self.v_outfit_bodyslide).grid(row=3, column=1, sticky="ew", pady=2)
        btn_parts = ttk.Button(of, text="部件/配色...", width=10, command=self._on_open_part_selector)
        btn_parts.grid(row=1, column=2, columnspan=2, sticky="ew", padx=(4, 0), pady=2)
        self._action_buttons.append(btn_parts)

        ttk.Label(of, text="精确包含 (include_nifs):").grid(row=4, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(of, textvariable=self.v_include_nifs).grid(row=4, column=1, columnspan=3, sticky="ew", pady=2)
        ttk.Label(of, text="排除部件 (exclude_nifs):").grid(row=5, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(of, textvariable=self.v_exclude_nifs).grid(row=5, column=1, columnspan=3, sticky="ew", pady=2)
        ttk.Label(of, text="排除子网格 (exclude_shapes):").grid(row=6, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(of, textvariable=self.v_exclude_shapes).grid(row=6, column=1, columnspan=3, sticky="ew", pady=2)

        mf = ttk.LabelFrame(tab, text="材质与着色器 / Materials", padding=8)
        mf.pack(fill="x")
        mf.columnconfigure(1, weight=1)

        profiles = [""] + [p.name for p in list_outfit_material_profiles()]
        ttk.Label(mf, text="材质升级方案 (material_profile):").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Combobox(mf, textvariable=self.v_material_profile, values=profiles).grid(row=0, column=1, sticky="ew", pady=2)
        btn_mat_adv = ttk.Button(mf, text="预览材质推荐", width=12, command=self._on_recommend_materials)
        btn_mat_adv.grid(row=0, column=2, padx=(6, 0), pady=2)
        self._action_buttons.append(btn_mat_adv)

        ttk.Label(mf, text="自发光动画模式:").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Combobox(
            mf,
            textvariable=self.v_emissive_mode,
            values=["pulse_wave", "none", "pulse", "wave", "scanline", "flicker", "rainbow"],
            state="readonly",
        ).grid(row=1, column=1, sticky="w", pady=2)

        ttk.Label(mf, text="最大贴图尺寸:").grid(row=2, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Combobox(mf, textvariable=self.v_max_tex_size, values=["1024", "2048", "4096"], width=10).grid(
            row=2, column=1, sticky="w", pady=2
        )

        mchk = ttk.Frame(mf)
        mchk.grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Checkbutton(mchk, text="自动推断材质预设", variable=self.v_auto_mat_presets).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(mchk, text="强制零前置包 (不透明 PBR)", variable=self.v_zero_prereq).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(mchk, text="原生半透乳胶着色器", variable=self.v_native_latex).pack(side="left")

    def _build_tab_export(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb, padding=10)
        nb.add(tab, text="3. 骨架与导出 / Rig & Export")

        ef = ttk.LabelFrame(tab, text="目标护甲与打包 / Packaging", padding=8)
        ef.pack(fill="x", pady=(0, 8))
        ef.columnconfigure(1, weight=1)
        ef.columnconfigure(3, weight=1)

        ttk.Label(ef, text="输出模式:").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Combobox(ef, textvariable=self.v_output_mode, values=["both", "ias", "native"], state="readonly", width=10).grid(
            row=0, column=1, sticky="w", pady=2
        )
        ttk.Label(ef, text="IAS 格式:").grid(row=0, column=2, sticky="w", padx=(10, 6), pady=2)
        ttk.Combobox(ef, textvariable=self.v_ias_format, values=["auto", "v2", "v1", "both"], state="readonly", width=10).grid(
            row=0, column=3, sticky="w", pady=2
        )

        ttk.Label(ef, text="主目标护甲:").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=2)
        arm_row = ttk.Frame(ef)
        arm_row.grid(row=1, column=1, sticky="ew", pady=2)
        arm_row.columnconfigure(0, weight=1)
        self.cb_armor = ttk.Combobox(arm_row, textvariable=self.v_ias_armor)
        self.cb_armor.grid(row=0, column=0, sticky="ew")
        ttk.Button(arm_row, text="扫描", width=6, command=self._refresh_armors).grid(row=0, column=1, padx=(4, 0))

        ttk.Label(ef, text="额外 native 护甲 (逗号分隔):").grid(row=1, column=2, sticky="w", padx=(10, 6), pady=2)
        ttk.Entry(ef, textvariable=self.v_extra_native_armors).grid(row=1, column=3, sticky="ew", pady=2)

        ttk.Label(ef, text="作者署名 (author):").grid(row=2, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(ef, textvariable=self.v_author).grid(row=2, column=1, sticky="ew", pady=2)
        ttk.Label(ef, text="产物重压:").grid(row=2, column=2, sticky="w", padx=(10, 6), pady=2)
        ttk.Combobox(ef, textvariable=self.v_compression, values=["off", "zip9", "lzma2", "both"], state="readonly", width=10).grid(
            row=2, column=3, sticky="w", pady=2
        )

        imp_row = ttk.Frame(ef)
        imp_row.grid(row=3, column=0, columnspan=4, sticky="w", pady=(6, 0))
        ttk.Checkbutton(imp_row, text="自动规划入库", variable=self.v_auto_import).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(imp_row, text="确认写入库", variable=self.v_confirm_import).pack(side="left", padx=(0, 10))
        ttk.Label(imp_row, text="目标:").pack(side="left")
        ttk.Combobox(
            imp_row,
            textvariable=self.v_import_target,
            values=["auto", "ias", "ias2", "ias_patch", "native", "all", "none"],
            state="readonly",
            width=9,
        ).pack(side="left", padx=(4, 10))
        ttk.Label(imp_row, text="加入配置:").pack(side="left")
        ttk.Entry(imp_row, textvariable=self.v_add_to_profile, width=9).pack(side="left", padx=(4, 10))
        ttk.Checkbutton(imp_row, text="同名覆盖", variable=self.v_import_replace).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(imp_row, text="自动重启管理器", variable=self.v_import_restart).pack(side="left")

        rf = ttk.LabelFrame(tab, text="骨架物理与预览 / Rig, Physics & Preview", padding=8)
        rf.pack(fill="x")
        rchk = ttk.Frame(rf)
        rchk.pack(anchor="w")
        ttk.Checkbutton(rchk, text="IAS 自定义女性骨骼", variable=self.v_ias_custom_skel).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(rchk, text="胸臀物理链", variable=self.v_ias_bb_phys).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(rchk, text="启用乳摇", variable=self.v_ias_breast_phys).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(rchk, text="身体碰撞体", variable=self.v_ias_colliders).pack(side="left")

        rnum = ttk.Frame(rf)
        rnum.pack(anchor="w", pady=(6, 0))
        ttk.Label(rnum, text="体态强度 (0..1.5):").pack(side="left")
        ttk.Entry(rnum, textvariable=self.v_ias_posture, width=7).pack(side="left", padx=(4, 14))
        ttk.Checkbutton(rnum, text="生成预览图", variable=self.v_preview_enabled).pack(side="left", padx=(0, 8))
        ttk.Label(rnum, text="分辨率:").pack(side="left")
        ttk.Entry(rnum, textvariable=self.v_preview_size, width=6).pack(side="left", padx=(4, 14))
        ttk.Checkbutton(rnum, text="诊断: 贴合热力图 (fit)", variable=self.v_diag_fit).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(rnum, text="诊断: 法线绕序 (normals)", variable=self.v_diag_normals).pack(side="left")

    def _build_tab_paths(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb, padding=10)
        nb.add(tab, text="4. 路径设置 / Paths (.env)")
        tab.columnconfigure(1, weight=1)

        rows = [
            ("MO2 根目录:", self.v_mo2_root, True),
            ("HD2ModManager 目录:", self.v_hd2_manager_root, True),
            ("HD2 角色模组库:", self.v_hd2_mods_library, True),
            ("Helldivers 2 data:", self.v_hd2_game_data, True),
            ("Blender 可执行文件:", self.v_blender_exe, False),
            ("IAS 目录（可选）:", self.v_ias_root, True),
            ("texconv.exe（可选）:", self.v_texconv, False),
            ("hd2mod.exe（可选）:", self.v_hd2mod_exe, False),
        ]
        for idx, (lbl, var, is_dir) in enumerate(rows):
            ttk.Label(tab, text=lbl).grid(row=idx, column=0, sticky="w", padx=(0, 8), pady=3)
            ttk.Entry(tab, textvariable=var).grid(row=idx, column=1, sticky="ew", pady=3)
            cmd = (lambda v=var: self._browse_dir(v)) if is_dir else (lambda v=var: self._browse_file(v))
            ttk.Button(tab, text="浏览", width=6, command=cmd).grid(row=idx, column=2, padx=(6, 0), pady=3)

        pbtns = ttk.Frame(tab)
        pbtns.grid(row=len(rows), column=0, columnspan=3, sticky="w", pady=(10, 0))
        ttk.Button(pbtns, text="保存到 .env / Save to .env", command=self._on_save_env).pack(side="left", padx=(0, 8))
        btn_doc = ttk.Button(pbtns, text="环境自检 (Doctor)", command=self._on_doctor)
        btn_doc.pack(side="left")
        self._action_buttons.append(btn_doc)

    def _update_route_frames(self) -> None:
        preset = self.v_preset.get()
        self.fr_hd2.pack_forget()
        self.fr_vrc.pack_forget()
        if preset == "hd2_mod":
            self.fr_hd2.pack(fill="x")
        else:
            self.fr_vrc.pack(fill="x")

    def _update_title(self) -> None:
        cfg_label = Path(self._config_path).name if self._config_path else (self.v_name.get().strip() or "未保存配置")
        self.title(f"SkyrimToHD2 - {cfg_label}{' *' if self._dirty else ''}")

    def _refresh_quick_configs(self) -> None:
        files = discover_config_files()
        self._quick_configs = {p.name: p for p in files}
        self.cb_quick_cfg["values"] = list(self._quick_configs.keys())
        if self._config_path and Path(self._config_path).name in self._quick_configs:
            self.v_quick_cfg.set(Path(self._config_path).name)

    def _on_pick_quick_config(self, _event: Any = None) -> None:
        key = self.v_quick_cfg.get()
        p = self._quick_configs.get(key)
        if not p:
            return
        try:
            self._cfg = ProjectConfig.load(p)
            self._config_path = str(p)
            self._load_config_into_vars(self._cfg)
            self._dirty = False
            self._update_title()
            self._append_log(f"[Config] Loaded {p}\n")
        except Exception as exc:
            messagebox.showerror("读取失败", str(exc), parent=self)

    def _load_config_into_vars(self, cfg: ProjectConfig) -> None:
        self._loading = True
        try:
            self.v_name.set(cfg.name)
            self.v_output_dir.set(cfg.output_dir)
            preset = cfg.body.preset if cfg.body.preset in ("hd2_mod", "vrc_ias_pack", "vrc_fbx") else "hd2_mod"
            self.v_preset.set(preset)

            self.v_base_hd2_mod.set(cfg.body.base_hd2_mod)
            self.v_base_hd2_material_mod.set(cfg.body.base_hd2_material_mod)
            self.v_surface_fit_strength.set(str(cfg.body.surface_fit_strength))
            self.v_clearance_mm.set(str(cfg.body.clearance_mm))

            self.v_vrc_fbx.set(cfg.body.vrc_fbx)
            self.v_vrc_archive_password.set(cfg.body.vrc_archive_password)
            self.v_vrc_outfit_fbx.set(cfg.body.vrc_outfit_fbx)
            self.v_vrc_outfit_avatar.set(cfg.body.vrc_outfit_avatar)
            self.v_vrc_outfit_color.set(cfg.body.vrc_outfit_color)
            self.v_vrc_liltoon.set(bool(cfg.body.vrc_liltoon_shaders))
            self.v_vrc_base_only.set(bool(cfg.body.vrc_base_only))
            self.v_vrc_fit_body.set(bool(cfg.body.vrc_fit_body))

            self.v_bodyslide_preset.set(cfg.body.bodyslide_preset)
            self.v_weight.set(cfg.body.weight)
            self.v_outfit_mod_dir.set(cfg.outfit.mod_dir)
            self.v_outfit_bodyslide.set(cfg.outfit.bodyslide_preset)
            self.v_color_variant.set(cfg.outfit.color_variant)
            self.v_toggleable_parts.set(", ".join(cfg.outfit.toggleable_parts))
            self.v_include_nifs.set(", ".join(cfg.outfit.include_nifs))
            self.v_exclude_nifs.set(", ".join(cfg.outfit.exclude_nifs))
            self.v_exclude_shapes.set(", ".join(cfg.outfit.exclude_shapes))

            self.v_material_profile.set(cfg.materials.material_profile)
            self.v_auto_mat_presets.set(bool(cfg.materials.auto_material_presets))
            self.v_zero_prereq.set(bool(cfg.materials.zero_prereq_presets))
            self.v_native_latex.set(bool(cfg.materials.native_translucent_latex))
            self.v_emissive_mode.set(cfg.materials.emissive_anim_mode)
            self.v_max_tex_size.set(str(cfg.materials.max_texture_size))

            self.v_output_mode.set(cfg.hd2.output_mode)
            self.v_ias_format.set(cfg.hd2.ias_format)
            self.v_ias_armor.set(cfg.hd2.ias_armor)
            self.v_extra_native_armors.set(", ".join(cfg.hd2.extra_native_armors))
            self.v_author.set(cfg.hd2.author)
            self.v_compression.set(cfg.hd2.package_compression)
            self.v_auto_import.set(bool(cfg.hd2.auto_import))
            self.v_confirm_import.set(bool(cfg.hd2.confirm_import))
            self.v_import_target.set(cfg.hd2.import_target or "auto")
            self.v_import_replace.set(bool(cfg.hd2.import_replace))
            self.v_import_restart.set(bool(cfg.hd2.import_restart_manager))
            self.v_add_to_profile.set(cfg.hd2.add_to_profile)
            self.v_ias_custom_skel.set(bool(cfg.rig.ias_custom_skeleton))
            self.v_ias_posture.set(str(cfg.rig.ias_posture_strength))
            self.v_ias_breast_phys.set(bool(cfg.rig.ias_breast_physics))
            self.v_ias_bb_phys.set(bool(cfg.rig.ias_breast_butt_physics))
            self.v_ias_colliders.set(bool(cfg.rig.ias_body_colliders))
            self.v_preview_enabled.set(bool(cfg.preview.enabled))
            self.v_preview_size.set(str(cfg.preview.width))
            self.v_diag_fit.set("fit" in (cfg.preview.diagnostics or []))
            self.v_diag_normals.set("normals" in (cfg.preview.diagnostics or []))

            self.v_mo2_root.set(cfg.paths.mo2_root)
            self.v_hd2_manager_root.set(cfg.paths.hd2_manager_root)
            self.v_hd2_mods_library.set(cfg.paths.hd2_mods_library)
            self.v_hd2_game_data.set(cfg.paths.hd2_game_data)
            self.v_blender_exe.set(cfg.paths.blender_exe)
            self.v_ias_root.set(cfg.paths.ias_root)
            self.v_texconv.set(cfg.paths.texconv)
            self.v_hd2mod_exe.set(cfg.paths.hd2mod_exe)
            self._update_route_frames()
        finally:
            self._loading = False
        self._dirty = False
        self._update_title()

    def _collect_config_from_vars(self) -> ProjectConfig:
        # Preserve advanced JSON fields not exposed directly in the GUI
        cfg = ProjectConfig.from_dict(self._cfg.to_dict())
        cfg.name = self.v_name.get().strip() or "skyrim_to_hd2_outfit"
        cfg.output_dir = self.v_output_dir.get().strip() or f"out/{cfg.name}"

        cfg.paths.mo2_root = self.v_mo2_root.get().strip()
        cfg.paths.hd2_manager_root = self.v_hd2_manager_root.get().strip()
        cfg.paths.hd2_mods_library = self.v_hd2_mods_library.get().strip()
        cfg.paths.hd2_game_data = self.v_hd2_game_data.get().strip()
        cfg.paths.blender_exe = self.v_blender_exe.get().strip()
        cfg.paths.ias_root = self.v_ias_root.get().strip()
        cfg.paths.texconv = self.v_texconv.get().strip()
        cfg.paths.hd2mod_exe = self.v_hd2mod_exe.get().strip()

        cfg.body.preset = self.v_preset.get().strip() or "hd2_mod"
        cfg.body.base_hd2_mod = self.v_base_hd2_mod.get().strip()
        cfg.body.base_hd2_material_mod = self.v_base_hd2_material_mod.get().strip()
        cfg.body.surface_fit_strength = _safe_float(self.v_surface_fit_strength.get(), 1.0)
        cfg.body.clearance_mm = _safe_float(self.v_clearance_mm.get(), 3.2)

        cfg.body.vrc_fbx = self.v_vrc_fbx.get().strip()
        cfg.body.vrc_archive_password = self.v_vrc_archive_password.get()
        cfg.body.vrc_outfit_fbx = self.v_vrc_outfit_fbx.get().strip()
        cfg.body.vrc_outfit_avatar = self.v_vrc_outfit_avatar.get().strip()
        cfg.body.vrc_outfit_color = self.v_vrc_outfit_color.get().strip()
        cfg.body.vrc_liltoon_shaders = bool(self.v_vrc_liltoon.get())
        cfg.body.vrc_base_only = bool(self.v_vrc_base_only.get())
        cfg.body.vrc_fit_body = bool(self.v_vrc_fit_body.get())

        cfg.body.bodyslide_preset = self.v_bodyslide_preset.get().strip()
        cfg.body.weight = self.v_weight.get().strip() or "100"
        cfg.outfit.weight = cfg.body.weight
        cfg.outfit.mod_dir = self.v_outfit_mod_dir.get().strip()
        cfg.outfit.bodyslide_preset = self.v_outfit_bodyslide.get().strip()
        cfg.outfit.color_variant = self.v_color_variant.get().strip()
        cfg.outfit.toggleable_parts = _split_csv(self.v_toggleable_parts.get())
        cfg.outfit.include_nifs = _split_csv(self.v_include_nifs.get())
        cfg.outfit.exclude_nifs = _split_csv(self.v_exclude_nifs.get())
        cfg.outfit.exclude_shapes = _split_csv(self.v_exclude_shapes.get())

        cfg.materials.material_profile = self.v_material_profile.get().strip()
        cfg.materials.auto_material_presets = bool(self.v_auto_mat_presets.get())
        cfg.materials.zero_prereq_presets = bool(self.v_zero_prereq.get())
        cfg.materials.native_translucent_latex = bool(self.v_native_latex.get())
        cfg.materials.emissive_anim_mode = self.v_emissive_mode.get().strip() or "pulse_wave"
        cfg.materials.max_texture_size = _safe_int(self.v_max_tex_size.get(), 2048)

        cfg.hd2.output_mode = self.v_output_mode.get().strip() or "both"
        cfg.hd2.ias_format = self.v_ias_format.get().strip() or "auto"
        cfg.hd2.ias_armor = self.v_ias_armor.get().strip() or "DP-8"
        cfg.hd2.extra_native_armors = _split_csv(self.v_extra_native_armors.get())
        cfg.hd2.author = self.v_author.get().strip() or "SkyrimToHD2"
        cfg.hd2.package_compression = self.v_compression.get().strip() or "off"
        cfg.hd2.auto_import = bool(self.v_auto_import.get())
        cfg.hd2.confirm_import = bool(self.v_confirm_import.get())
        cfg.hd2.import_target = self.v_import_target.get().strip() or "auto"
        cfg.hd2.import_replace = bool(self.v_import_replace.get())
        cfg.hd2.import_restart_manager = bool(self.v_import_restart.get())
        cfg.hd2.add_to_profile = self.v_add_to_profile.get().strip()

        cfg.rig.ias_custom_skeleton = bool(self.v_ias_custom_skel.get())
        cfg.rig.ias_posture_strength = _safe_float(self.v_ias_posture.get(), 1.0)
        cfg.rig.ias_breast_physics = bool(self.v_ias_breast_phys.get())
        cfg.rig.ias_breast_butt_physics = bool(self.v_ias_bb_phys.get())
        cfg.rig.ias_body_colliders = bool(self.v_ias_colliders.get())

        cfg.preview.enabled = bool(self.v_preview_enabled.get())
        ps = max(256, _safe_int(self.v_preview_size.get(), 720))
        cfg.preview.width = ps
        cfg.preview.height = ps
        diags: list[str] = []
        if self.v_diag_fit.get():
            diags.append("fit")
        if self.v_diag_normals.get():
            diags.append("normals")
        cfg.preview.diagnostics = diags
        return cfg

    def _browse_dir(self, var: tk.StringVar) -> None:
        chosen = filedialog.askdirectory(initialdir=var.get() or str(_repo_root()))
        if chosen:
            var.set(chosen)

    def _browse_file(self, var: tk.StringVar) -> None:
        chosen = filedialog.askopenfilename(initialdir=str(Path(var.get()).parent) if var.get() else str(_repo_root()))
        if chosen:
            var.set(chosen)

    def _clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _copy_log(self) -> None:
        content = self.log_text.get("1.0", "end").strip()
        if not content:
            return
        self.clipboard_clear()
        self.clipboard_append(content)
        self.v_status.set("已复制日志到剪贴板 / Log copied")

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        for line in text.splitlines(keepends=True):
            low = line.lower()
            tag: str | None = None
            if "[error]" in low or "error:" in low or "[fail]" in low:
                tag = "error"
            elif "[warn]" in low or "warning:" in low:
                tag = "warn"
            elif "[ok]" in low:
                tag = "ok"
            elif line.lstrip().startswith("--- "):
                tag = "section"
            if tag:
                self.log_text.insert("end", line, tag)
            else:
                self.log_text.insert("end", line)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _set_busy(self, busy: bool, status: str) -> None:
        state = "disabled" if busy else "normal"
        for btn in self._action_buttons:
            btn.configure(state=state)
        self.v_status.set(status)

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "log":
                    self._append_log(str(payload))
                elif kind == "combo_values":
                    widget, values, msg = payload
                    widget["values"] = values
                    if msg:
                        self._append_log(msg)
                elif kind == "open_part_dialog":
                    cfg_target, catalog = payload
                    dlg = OutfitPartSelectorDialog(self, cfg_target, catalog)
                    self.wait_window(dlg)
                    if dlg.applied:
                        self._cfg = cfg_target
                        self._load_config_into_vars(cfg_target)
                        self._dirty = True
                        self._update_title()
                        self._append_log(
                            f"[Parts] Updated selection: include={len(cfg_target.outfit.include_nifs)}, "
                            f"exclude={len(cfg_target.outfit.exclude_nifs)}, color={cfg_target.outfit.color_variant or '(默认)'}\n"
                        )
                elif kind == "done":
                    self._set_busy(False, str(payload))
                elif kind == "error":
                    self._set_busy(False, "出错 / Error")
                    self._append_log(f"\n[ERROR] {payload}\n")
                    messagebox.showerror("操作失败 / Error", str(payload), parent=self)
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _run_in_worker(self, status: str, fn: Any) -> None:
        if self._worker is not None and self._worker.is_alive():
            messagebox.showwarning("任务运行中", "当前已有任务在执行，请等待完成。", parent=self)
            return
        self._set_busy(True, status)

        def _target() -> None:
            stream = _QueueStream(self._queue)
            try:
                with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                    msg = fn()
                self._queue.put(("done", msg or "完成 / Done"))
            except Exception as exc:
                self._queue.put(("error", f"{type(exc).__name__}: {exc}"))

        self._worker = threading.Thread(target=_target, daemon=True)
        self._worker.start()

    def _refresh_hd2_mods(self) -> None:
        lib = Path(self.v_hd2_mods_library.get().strip())
        if not lib.is_dir():
            messagebox.showinfo("提示", "请先在「路径设置」填写有效的 HD2 角色模组库目录。", parent=self)
            return

        def _work() -> str:
            mods = discover_hd2_base_mods(lib)
            names = [m["name"] for m in mods]
            self._queue.put(("combo_values", (self.cb_hd2_mod, names, f"[Scan] Found {len(names)} HD2 base character mods.\n")))
            return f"扫描完成: {len(names)} 个 HD2 基底 Mod"

        self._run_in_worker("扫描 HD2 基底 Mod...", _work)

    def _refresh_presets(self) -> None:
        cfg = self._collect_config_from_vars()

        def _work() -> str:
            presets = sorted(discover_all_presets(Mo2Vfs(cfg)).values(), key=lambda p: p.name.lower())
            names = [p.name for p in presets]
            self._queue.put(("combo_values", (self.cb_bs, names, f"[Scan] Found {len(names)} BodySlide presets.\n")))
            return f"扫描完成: {len(names)} 个 BodySlide 预设"

        self._run_in_worker("扫描 BodySlide 预设...", _work)

    def _refresh_outfits(self) -> None:
        cfg = self._collect_config_from_vars()

        def _work() -> str:
            mods = discover_outfit_mods(cfg)
            paths = [m["path"] for m in mods]
            self._queue.put(("combo_values", (self.cb_outfit, paths, f"[Scan] Found {len(paths)} candidate Skyrim outfit mods.\n")))
            return f"扫描完成: {len(paths)} 个服装 Mod"

        self._run_in_worker("扫描服装 Mod...", _work)

    def _refresh_armors(self) -> None:
        cfg = self._collect_config_from_vars()

        def _work() -> str:
            armors = list_ias_armors(cfg)
            codes = [a["code"] for a in armors if a.get("code")]
            self._queue.put(("combo_values", (self.cb_armor, codes, f"[Scan] Found {len(codes)} target IAS armors.\n")))
            return f"扫描完成: {len(codes)} 套目标护甲"

        self._run_in_worker("扫描目标护甲...", _work)

    def _on_open_part_selector(self) -> None:
        cfg = self._collect_config_from_vars()
        if not cfg.outfit.mod_dir or not Path(cfg.outfit.mod_dir).is_dir():
            messagebox.showinfo("提示", "请先选择有效的天际服装 Mod 目录。", parent=self)
            return

        def _work() -> str:
            cat = scan_outfit_catalog(cfg)
            self._queue.put(("open_part_dialog", (cfg, cat)))
            return f"部件扫描完成: {cat.get('part_count', 0)} 个部件"

        self._run_in_worker("扫描服装部件与配色...", _work)

    def _on_recommend_materials(self) -> None:
        cfg = self._collect_config_from_vars()
        self._append_log("\n--- 材质推荐预览 (recommend-materials) ---\n")

        def _work() -> str:
            report = inspect_config_materials(cfg, auto_presets=bool(cfg.materials.auto_material_presets))
            print(format_material_recommendations(report))
            return f"材质推荐完成: 升级 {report.get('upgraded_count', 0)} 项"

        self._run_in_worker("分析材质...", _work)

    def _on_scan_vrc_meshes(self) -> None:
        from .vrc_worker import match_texture_for_material, resolve_vrc_source, run_vrc_import

        cfg = self._collect_config_from_vars()
        if not cfg.body.vrc_fbx or not Path(cfg.body.vrc_fbx).exists():
            messagebox.showinfo("提示", "请先选择有效的 VRChat 角色源路径。", parent=self)
            return
        self._append_log("\n--- 检查 VRC 网格 (list-vrc-meshes) ---\n")

        def _work() -> str:
            work_dir = _repo_root() / "_work" / "vrc_probe"
            res = resolve_vrc_source(cfg.body.vrc_fbx, work_dir=work_dir)
            man = run_vrc_import(res["fbx_path"], work_dir, blender_exe=cfg.paths.blender_exe)
            print(f"VRC source: {res['fbx_path']} (bones={man['bone_count']}, textures={len(res['textures'])})")
            for m in man["meshes"]:
                texs = [match_texture_for_material(mn, res["textures"].values()) for mn in m["materials"] if mn]
                tex_note = ", ".join(Path(t).name for t in texs if t)
                print(f"  - {m['name']}: {m['n_verts']}v/{m['n_tris']}t shape_keys={m['shape_keys']} mats={m['materials']} [{tex_note}]")
            return f"VRC 检查完成: {len(man['meshes'])} 个网格"

        self._run_in_worker("检查 VRC 网格...", _work)

    def _on_doctor(self) -> None:
        from .cli import _collect_doctor_report

        cfg = self._collect_config_from_vars()
        self._append_log("\n--- 环境自检 (doctor) ---\n")

        def _work() -> str:
            rep = _collect_doctor_report(cfg)
            print(f"SkyrimToHD2 v{rep['version']} | Python {rep['python']} ({rep['platform']})")
            print(f"  .env:              {rep['dotenv'] or 'NOT FOUND'}")
            print(f"  tkinter / hd2sdk:  {'OK' if rep['tkinter'] else 'MISSING'} / {'OK' if rep['bundled_hd2sdk_ce'] else 'MISSING'}")
            print("  Core deps:         " + ", ".join(f"{k}={'OK' if v else 'MISSING'}" for k, v in rep["core_deps"].items()))
            print("  Optional deps:     " + ", ".join(f"{k}={'OK' if v else '-'}" for k, v in rep["optional_deps"].items()))
            for k, info in rep["paths"].items():
                print(f"  [{info['status']:7s}] {k:18s} {info['value'] or '-'}")
            return "环境自检完成" if rep["core_ok"] else "环境自检发现缺失依赖"

        self._run_in_worker("执行环境自检...", _work)

    def _on_open_config(self) -> None:
        chosen = filedialog.askopenfilename(
            initialdir=str(_repo_root() / "configs"),
            filetypes=[("JSON Config", "*.json"), ("YAML Config", "*.yaml *.yml"), ("All Files", "*.*")],
        )
        if not chosen:
            return
        try:
            self._cfg = ProjectConfig.load(chosen)
            self._config_path = chosen
            self._load_config_into_vars(self._cfg)
            self._append_log(f"[Config] Loaded {chosen}\n")
        except Exception as exc:
            messagebox.showerror("读取失败", str(exc), parent=self)

    def _on_save_config(self) -> None:
        initial = self._config_path or str(_repo_root() / "configs" / f"{self.v_name.get().strip() or 'my_outfit'}.json")
        chosen = filedialog.asksaveasfilename(
            initialdir=str(Path(initial).parent),
            initialfile=Path(initial).name,
            defaultextension=".json",
            filetypes=[("JSON Config", "*.json")],
        )
        if not chosen:
            return
        try:
            cfg = self._collect_config_from_vars()
            saved = cfg.save(chosen)
            self._cfg = cfg
            self._config_path = str(saved)
            self._dirty = False
            self._refresh_quick_configs()
            self._update_title()
            self._append_log(f"[Config] Saved {saved}\n")
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc), parent=self)

    def _on_save_env(self) -> None:
        env_path = _repo_root() / ".env"
        updates = {
            "SKYRIM_TO_HD2_MO2_ROOT": self.v_mo2_root.get().strip(),
            "SKYRIM_TO_HD2_HD2_MANAGER_ROOT": self.v_hd2_manager_root.get().strip(),
            "SKYRIM_TO_HD2_HD2_MODS_LIBRARY": self.v_hd2_mods_library.get().strip(),
            "SKYRIM_TO_HD2_HD2_GAME_DATA": self.v_hd2_game_data.get().strip(),
            "SKYRIM_TO_HD2_BLENDER_EXE": self.v_blender_exe.get().strip(),
            "SKYRIM_TO_HD2_IAS_ROOT": self.v_ias_root.get().strip(),
            "SKYRIM_TO_HD2_TEXCONV": self.v_texconv.get().strip(),
            "SKYRIM_TO_HD2_HD2MOD_EXE": self.v_hd2mod_exe.get().strip(),
        }
        try:
            saved = update_dotenv_file(env_path, updates)
            self._append_log(f"[.env] Updated {saved}\n")
            messagebox.showinfo("已保存", f"路径已写入 {saved}", parent=self)
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc), parent=self)

    def _on_open_output(self) -> None:
        out_dir = Path(self.v_output_dir.get().strip() or "out").resolve()
        if not out_dir.is_dir():
            messagebox.showinfo("提示", f"输出目录尚不存在：\n{out_dir}", parent=self)
            return
        if sys.platform == "win32":
            os.startfile(str(out_dir))  # type: ignore[attr-defined]
        else:
            messagebox.showinfo("输出目录", str(out_dir), parent=self)

    def _on_open_preview(self) -> None:
        out_dir = Path(self.v_output_dir.get().strip() or "out").resolve()
        imgs = find_preview_images(out_dir)
        if not imgs:
            messagebox.showinfo("提示", f"未在输出目录找到预览图或诊断图：\n{out_dir}", parent=self)
            return
        if sys.platform == "win32":
            for img in imgs[:4]:
                os.startfile(str(img))  # type: ignore[attr-defined]
            if len(imgs) > 4:
                self._append_log(f"[Preview] 已打开前 4 张预览图（共 {len(imgs)} 张，其余见输出目录）。\n")
        else:
            messagebox.showinfo("预览图", "\n".join(str(p) for p in imgs), parent=self)

    def _log_validation_issues(self, issues: list[ValidationIssue]) -> bool:
        has_err = False
        for iss in issues:
            tag = "[ERROR]" if iss.level == "error" else "[WARN]"
            self._append_log(f"{tag} {iss.field}: {iss.message}\n")
            if iss.level == "error":
                has_err = True
        return has_err

    def _on_validate(self) -> None:
        cfg = self._collect_config_from_vars()
        self._cfg = cfg
        self._append_log("\n--- 配置校验 (validate) ---\n")
        issues = cfg.validate(check_paths=True)
        if not issues:
            self._append_log("[OK] 配置校验通过，未发现错误或警告。\n")
            self.v_status.set("校验通过 / Validation OK")
            return
        has_err = self._log_validation_issues(issues)
        n_err = sum(1 for i in issues if i.level == "error")
        n_warn = sum(1 for i in issues if i.level == "warning")
        self.v_status.set(f"校验{'未通过' if has_err else '通过（含警告）'}: {n_err} error / {n_warn} warn")

    def _on_inspect(self) -> None:
        cfg = self._collect_config_from_vars()
        self._cfg = cfg
        self._append_log("\n--- 只读预检 (inspect) ---\n")

        def _work() -> str:
            info = inspect_project(cfg)
            info["validation"] = [i.to_dict() for i in cfg.validate(check_paths=True)]
            print(json.dumps(info, ensure_ascii=False, indent=2))
            return "预检完成 / Inspect complete"

        self._run_in_worker("预检中 / Inspecting...", _work)

    def _on_refresh_prereq(self) -> None:
        cfg = self._collect_config_from_vars()
        self._cfg = cfg
        if not cfg.paths.hd2_game_data:
            messagebox.showerror("缺少路径", "请先在「路径设置」填写 Helldivers 2 data 目录。", parent=self)
            return
        if not ask_disclaimer_confirmation(self, "刷新半透明前提包 (Refresh Prereq)"):
            self._append_log("[Cancelled] 未确认免责声明，已取消刷新前提包。\n")
            return
        self._append_log("\n--- 刷新半透明前提包 (refresh-prereq) ---\n")

        def _work() -> str:
            game_data = Path(cfg.paths.hd2_game_data)
            out_dir = Path(cfg.output_dir)
            fp = game_build_fingerprint(game_data)
            built = build_translucent_prerequisite_zip(
                output_zip=out_dir / f"{cfg.name}_prereq_ee6b1ba7e22d71ed.zip",
                game_data_dir=game_data,
                hd2mod_exe=Path(cfg.paths.hd2mod_exe) if cfg.paths.hd2mod_exe else None,
                cache_dir=out_dir / "_work" / "_tex_cache" / "_carrier_cache",
                force_refresh_render_config=True,
            )
            print(f"[OK] Rebuilt prerequisite ZIP: {built} ({built.stat().st_size:,} bytes)")
            print(f"     Game build: {fp.get('build_id') or 'unknown'}")
            return f"前提包已刷新: {built.name}"

        self._run_in_worker("刷新前提包中 / Refreshing prereq...", _work)

    def _on_build(self) -> None:
        cfg = self._collect_config_from_vars()
        self._cfg = cfg
        issues = cfg.validate(check_paths=True)
        if issues:
            self._append_log("\n--- 构建前校验 ---\n")
            if self._log_validation_issues(issues):
                messagebox.showerror("配置校验未通过", "请先根据日志中的 [ERROR] 修正配置或路径后再开始构建。", parent=self)
                return
        if not ask_disclaimer_confirmation(self, f"构建 Mod ({cfg.name})"):
            self._append_log("[Cancelled] 未确认免责声明，已取消构建。\n")
            return
        self._append_log(f"\n--- 开始构建 / Build: {cfg.name} (route={cfg.body.preset}) ---\n")

        def _work() -> str:
            report: BuildReport = run_pipeline(cfg)
            print(f"[OK] Output dir: {report.output_dir}")
            print(f"     Verts/Tris: {report.total_vertices:,} / {report.total_triangles:,} | Bones: {report.bone_count}")
            if report.ias2_zip_path:
                print(f"     IAS 2.0 ZIP: {report.ias2_zip_path}")
            if report.native_zip_path:
                print(f"     Native ZIP:  {report.native_zip_path}")
            if report.translucent_prereq_zip_path:
                print(f"     Prereq ZIP:  {report.translucent_prereq_zip_path}")
            for w in report.warnings:
                print(f"[WARN] {w}")
            return f"构建完成: {report.name} (warnings={len(report.warnings)})"

        self._run_in_worker("构建中 / Building...", _work)


def launch_gui(config_path: str | Path | None = None) -> int:
    """Launch the SkyrimToHD2 Tkinter desktop application."""
    _enable_windows_dpi_awareness()
    cfg = ProjectConfig.load(config_path) if config_path else ProjectConfig()
    app = SkyrimToHD2App(initial_config=cfg, config_path=str(config_path) if config_path else "")
    app.mainloop()
    return 0

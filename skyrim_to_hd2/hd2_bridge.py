"""Integration bridge to HD2ModManager (`hd2mod.exe`).

Handles:
- Running `hd2mod vpk2patch <vpk> --output <dir> --json`
- Running `hd2mod physbone embed-mod <dir>` when jigglebones are present
- Extracting post-vpk2patch HD2 Unit meshes via `hd2mod patch entries list/export` + `hd2unit.py`
  for visual verification of the actual HD2 retargeted output!
- Safe plan-gated `hd2mod import inspect/plan/validate/apply`
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import struct
import subprocess
import zipfile
from typing import Any
import numpy as np

from .config import ProjectConfig


@dataclass
class Hd2RunResult:
    ok: bool
    vpk2patch_dir: Path | None = None
    patch_file: Path | None = None
    vpk2patch_json: dict[str, Any] | None = None
    physbone_embedded: bool = False
    import_result: dict[str, Any] | None = None
    logs: list[str] = field(default_factory=list)


def _run_hd2mod(
    hd2mod_exe: Path,
    args: list[str],
    cwd: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [str(hd2mod_exe)] + args
    env = None
    if extra_env:
        env = dict(os.environ)
        env.update(extra_env)
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")


def _try_parse_json(text: str) -> dict[str, Any] | None:
    s = text.strip()
    if not s:
        return None
    # Sometimes progress lines precede JSON; find first '{'
    idx = s.find("{")
    if idx < 0:
        return None
    try:
        return json.loads(s[idx:])
    except json.JSONDecodeError:
        return None


def _is_manager_or_game_running() -> list[str]:
    try:
        proc = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            errors="replace",
        )
        running = []
        low = proc.stdout.lower()
        for name in ("hd2modmanager.exe", "helldivers2.exe"):
            if name in low:
                running.append(name)
        return running
    except Exception:
        return []


def run_vpk2patch(cfg: ProjectConfig, vpk_path: Path, out_dir: Path, *, skip_import: bool = False) -> Hd2RunResult:
    """Convert generated .vpk into HD2 patch_0 + custom-model.json + sections.json via hd2mod.exe."""
    hd2mod_exe = Path(cfg.paths.hd2mod_exe)
    manager_root = Path(cfg.paths.hd2_manager_root)
    res = Hd2RunResult(ok=False)

    if not hd2mod_exe.is_file():
        res.logs.append(f"hd2mod.exe not found at {hd2mod_exe}")
        return res

    vpk2patch_out = out_dir / "vpk2patch_out"
    vpk2patch_out.mkdir(parents=True, exist_ok=True)
    res.vpk2patch_dir = vpk2patch_out

    extra_args = list(cfg.hd2.vpk2patch_extra_args)
    if not any(a == "--head-scale" or a.startswith("--head-scale=") for a in extra_args):
        # Prevent vpk2patch's default 8/7 (1.1429) discontinuous head step-scale from
        # bloating Skyrim heads and tearing neck triangles weighted across Spine2/Head1.
        extra_args = ["--head-scale", "1.0"] + extra_args
    if cfg.rig.leg_refit and not any(a == "--leg-refit" or a.startswith("--leg-refit=") for a in extra_args):
        extra_args.extend(["--leg-refit", "on"])
    if (not cfg.rig.shoulder_weight_fix) and not any(a == "--shoulder-fix" or a.startswith("--shoulder-fix=") for a in extra_args):
        extra_args.extend(["--shoulder-fix", "off"])
    if (not cfg.rig.knee_joint_refit) and not any(a == "--knee-blend" or a.startswith("--knee-blend=") for a in extra_args):
        extra_args.extend(["--knee-blend", "off"])
    if cfg.rig.shoulder_twist_reweight and not any(a == "--shoulder-twist" or a.startswith("--shoulder-twist=") for a in extra_args):
        extra_args.extend(["--shoulder-twist", "on"])

    args = [
        "vpk2patch",
        str(vpk_path),
        "--output",
        str(vpk2patch_out),
        "--manager-root",
        str(manager_root),
        "--json",
    ] + extra_args

    res.logs.append(f"Running: hd2mod.exe {' '.join(args)}")
    # Ensure $selfillum writes full 0..255 alpha dynamic range into HD2 advanced AlbedoEmissive.a
    proc = _run_hd2mod(hd2mod_exe, args, cwd=manager_root, extra_env={"HD2_SELFILLUM_GAIN": "1.0"})
    parsed = _try_parse_json(proc.stdout)
    res.vpk2patch_json = parsed
    if proc.returncode != 0:
        res.logs.append(f"vpk2patch exit={proc.returncode}")
        if proc.stdout.strip():
            res.logs.append("STDOUT: " + proc.stdout.strip()[:2000])
        if proc.stderr.strip():
            res.logs.append("STDERR: " + proc.stderr.strip()[:2000])
        return res

    # Locate generated .patch_0
    patches = sorted(vpk2patch_out.rglob("*.patch_0"))
    if patches:
        res.patch_file = patches[0]
        res.logs.append(f"Generated HD2 patch: {res.patch_file}")
    else:
        res.logs.append("vpk2patch succeeded but no *.patch_0 file was found in output directory.")
        return res

    # Optional: embed physbone spring rig if physbone-rig.bin was produced
    rig_bins = list(vpk2patch_out.rglob("physbone-rig.bin"))
    if cfg.hd2.embed_physbones and rig_bins:
        mod_folder = rig_bins[0].parent
        p2 = _run_hd2mod(
            hd2mod_exe,
            ["physbone", "embed-mod", str(mod_folder), "--manager-root", str(manager_root), "--json"],
            cwd=manager_root,
        )
        if p2.returncode == 0:
            res.physbone_embedded = True
            res.logs.append(f"Embedded HD2 physbone spring rig in {mod_folder}")
        else:
            res.logs.append(f"physbone embed-mod returned {p2.returncode}: {(p2.stderr or p2.stdout).strip()[:400]}")

    res.ok = True

    # Optional: import into HD2ModManager library (plan-gated!)
    if cfg.hd2.auto_import and not skip_import:
        running = _is_manager_or_game_running()
        if running:
            res.logs.append(f"Skipping auto-import because running processes detected: {', '.join(running)}")
            return res
        source_to_import = str(vpk_path)
        p_insp = _run_hd2mod(hd2mod_exe, ["import", "inspect", source_to_import, "--manager-root", str(manager_root), "--json"], cwd=manager_root)
        insp_json = _try_parse_json(p_insp.stdout)
        plan_path = out_dir / "hd2_import_plan.json"
        plan_args = ["import", "plan", source_to_import, "--output", str(plan_path), "--manager-root", str(manager_root), "--json"]
        if cfg.hd2.add_to_profile:
            plan_args += ["--add-to-profile", cfg.hd2.add_to_profile]
        p_plan = _run_hd2mod(hd2mod_exe, plan_args, cwd=manager_root)
        p_val = _run_hd2mod(hd2mod_exe, ["import", "validate", "--plan", str(plan_path), "--manager-root", str(manager_root), "--json"], cwd=manager_root)
        val_json = _try_parse_json(p_val.stdout)
        imp_summary: dict[str, Any] = {
            "inspect_rc": p_insp.returncode,
            "plan_rc": p_plan.returncode,
            "validate_rc": p_val.returncode,
            "inspect": insp_json,
            "validate": val_json,
            "applied": False,
        }
        if cfg.hd2.confirm_import and p_val.returncode == 0 and (val_json or {}).get("ok", False):
            p_app = _run_hd2mod(
                hd2mod_exe,
                ["import", "apply", "--plan", str(plan_path), "--confirm", "--manager-root", str(manager_root), "--json"],
                cwd=manager_root,
            )
            imp_summary["apply_rc"] = p_app.returncode
            imp_summary["apply"] = _try_parse_json(p_app.stdout)
            imp_summary["applied"] = p_app.returncode == 0
            res.logs.append(f"hd2mod import apply rc={p_app.returncode}")
        else:
            res.logs.append(f"Import plan created & validated at {plan_path} (set hd2.confirm_import=true to apply).")
        res.import_result = imp_summary

    return res


def _manager_process_ids() -> list[int]:
    """PIDs of every running `HD2ModManager.exe` (the CLI refuses writes while any is alive)."""
    import csv
    import io

    try:
        proc = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq HD2ModManager.exe", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, errors="replace",
        )
    except Exception:
        return []
    ids: list[int] = []
    for row in csv.reader(io.StringIO(proc.stdout)):
        if len(row) >= 2 and row[0].strip().lower() == "hd2modmanager.exe":
            try:
                ids.append(int(row[1]))
            except ValueError:
                continue
    return ids


def close_manager_for_import(cfg: ProjectConfig) -> dict[str, Any]:
    """Close every HD2ModManager instance so `import apply` / `mod delete` may write the library.

    Tries a graceful window close first (so the manager can flush its own state) and only then a
    forced terminate. Returns the state needed to put the manager back afterwards.
    """
    import time

    exe = Path(cfg.paths.hd2_manager_root) / "HD2ModManager.exe"
    ids = _manager_process_ids()
    info: dict[str, Any] = {"was_running": ids, "closed": not ids, "exe": str(exe), "forced": False}
    if not ids:
        return info
    for pid in ids:
        subprocess.run(["taskkill", "/PID", str(pid)], capture_output=True, text=True, errors="replace")
    # A WPF shutdown can take several seconds; poll before escalating to a forced terminate.
    deadline = time.time() + 6.0
    while time.time() < deadline:
        if not _manager_process_ids():
            info["closed"] = True
            return info
        time.sleep(0.3)
    for pid in _manager_process_ids():
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, text=True, errors="replace")
        info["forced"] = True
    deadline = time.time() + 3.0
    while time.time() < deadline:
        if not _manager_process_ids():
            info["closed"] = True
            return info
        time.sleep(0.3)
    info["closed"] = False
    return info


def relaunch_manager(cfg: ProjectConfig, attempts: int = 3) -> dict[str, Any]:
    """Start HD2ModManager again after an import, detached from this build process.

    The manager is a single-instance app: relaunching right after a graceful close can hand it a
    mutex that has not been released yet, in which case the new process exits within a second
    without ever writing a log. So every attempt is polled and retried instead of trusting the
    spawn to have worked.
    """
    import time

    exe = Path(cfg.paths.hd2_manager_root) / "HD2ModManager.exe"
    if not exe.is_file():
        return {"launched": False, "reason": f"missing {exe}"}
    flags = 0
    if os.name == "nt":
        flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    info: dict[str, Any] = {"launched": False, "exe": str(exe), "attempts": []}
    for i in range(max(1, attempts)):
        # Give the previous instance a moment to release its single-instance mutex.
        time.sleep(1.5 if i else 0.8)
        try:
            proc = subprocess.Popen([str(exe)], cwd=str(exe.parent), creationflags=flags, close_fds=True)
        except Exception as exc:
            info["attempts"].append({"error": str(exc)})
            continue
        alive = True
        for _ in range(16):  # ~4 s
            time.sleep(0.25)
            if proc.poll() is not None:
                alive = False
                break
        info["attempts"].append({"pid": proc.pid, "alive": alive, "exit": proc.returncode})
        if alive:
            info["launched"] = True
            info["pid"] = proc.pid
            return info
    info["reason"] = "process exited right after start (single-instance mutex?)"
    return info


def _manifest_display_name(zip_path: Path) -> str | None:
    """Read `Name` from a built package's `manifest.json` (the identity the manager shows)."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                if name.endswith("manifest.json"):
                    data = json.loads(zf.read(name).decode("utf-8-sig"))
                    nm = data.get("Name")
                    return str(nm) if nm else None
    except Exception:
        return None
    return None


def _library_mods_named(cfg: ProjectConfig, display_name: str) -> list[str]:
    """Return library node ids whose display name equals `display_name` (read-only)."""
    hd2mod_exe = Path(cfg.paths.hd2mod_exe)
    manager_root = Path(cfg.paths.hd2_manager_root)
    proc = _run_hd2mod(hd2mod_exe, ["mod", "list", "--manager-root", str(manager_root), "--json"], cwd=manager_root)
    data = _try_parse_json(proc.stdout) or {}
    return [
        str(m["id"]) for m in (data.get("mods") or [])
        if str(m.get("name", "")) == display_name and m.get("id")
    ]


def delete_library_mods(cfg: ProjectConfig, mod_ids: list[str], out_dir: Path, tag: str) -> dict[str, Any]:
    """Plan-gated `hd2mod mod delete plan/validate/apply` for explicit library node ids."""
    hd2mod_exe = Path(cfg.paths.hd2mod_exe)
    manager_root = Path(cfg.paths.hd2_manager_root)
    summary: dict[str, Any] = {"mod_ids": mod_ids, "deleted": False}
    if not mod_ids:
        summary["deleted"] = True
        return summary
    plan_path = out_dir / f"hd2_delete_plan_{tag}.json"
    p_plan = _run_hd2mod(
        hd2mod_exe,
        ["mod", "delete", "plan", *mod_ids, "--manager-root", str(manager_root), "--output", str(plan_path),
         "--overwrite", "--json"],
        cwd=manager_root,
    )
    summary["plan_rc"] = p_plan.returncode
    summary["plan"] = _try_parse_json(p_plan.stdout)
    p_val = _run_hd2mod(
        hd2mod_exe,
        ["mod", "delete", "validate", "--plan", str(plan_path), "--manager-root", str(manager_root), "--json"],
        cwd=manager_root,
    )
    val = _try_parse_json(p_val.stdout)
    summary["validate_rc"] = p_val.returncode
    summary["validate"] = val
    if p_val.returncode != 0 or not (val or {}).get("ok", False):
        return summary
    p_app = _run_hd2mod(
        hd2mod_exe,
        ["mod", "delete", "apply", "--plan", str(plan_path), "--confirm", "--manager-root", str(manager_root), "--json"],
        cwd=manager_root,
    )
    summary["apply_rc"] = p_app.returncode
    summary["apply"] = _try_parse_json(p_app.stdout)
    summary["deleted"] = p_app.returncode == 0
    return summary


def resolve_import_sources(
    cfg: ProjectConfig,
    *,
    mode: str,
    ias2_zip: Path | str | None = None,
    ias_patch_zip: Path | str | None = None,
    native_zip: Path | str | None = None,
    prereq_zip: Path | str | None = None,
) -> list[Path]:
    """Select which built ZIP archives should be imported into HD2ModManager."""
    target = (cfg.hd2.import_target or "auto").strip().lower()
    if target == "none":
        return []
    ias_pick = ias2_zip or ias_patch_zip
    sources: list[Path] = []
    if target == "all":
        sources = [Path(p) for p in (native_zip, ias_pick) if p]
    elif target == "native":
        sources = [Path(native_zip)] if native_zip else []
    elif target in ("ias", "ias2", "ias_patch"):
        pick = ias_patch_zip if (target == "ias_patch" and not ias2_zip) else ias_pick
        sources = [Path(pick)] if pick else []
    else:  # auto
        pick = ias_pick if (ias_pick and mode in ("both", "ias")) else native_zip
        sources = [Path(pick)] if pick else []
    if prereq_zip:
        sources.append(Path(prereq_zip))
    return sources


def import_sources_to_library(
    cfg: ProjectConfig,
    sources: list[Path],
    out_dir: Path,
    add_to_profile: str = "",
) -> dict[str, Any]:
    """Plan-gated `hd2mod import inspect/plan/validate/apply` for one or more built packages.

    Used by route B (the route-A block above is left untouched because it cannot be rebuilt in
    every environment). Every package keeps its own plan file so a failed one never blocks the
    rest. `import apply` only ever ADDS a node, so `hd2.import_replace` deletes the previous
    build's node first; `hd2.import_restart_manager` closes the manager, imports, then reopens it.
    """
    summary: dict[str, Any] = {"sources": [], "applied": False, "skipped": None}

    # The game must never be touched; the manager is closed, used, and put back.
    game_running = [n for n in _is_manager_or_game_running() if n != "hd2modmanager.exe"]
    if game_running:
        summary["skipped"] = f"running processes: {', '.join(game_running)}"
        return summary
    manager_state: dict[str, Any] | None = None
    if cfg.hd2.import_restart_manager:
        manager_state = close_manager_for_import(cfg)
        summary["manager"] = manager_state
        if manager_state["was_running"] and not manager_state["closed"]:
            # It may still have been shutting down when we last polled; one final look.
            if _manager_process_ids():
                summary["skipped"] = "HD2ModManager could not be closed"
                return summary
            manager_state["closed"] = True
    elif _manager_process_ids():
        summary["skipped"] = "running processes: hd2modmanager.exe"
        return summary

    try:
        _import_into_library(cfg, sources, out_dir, add_to_profile, summary)
    finally:
        # Put the manager back whenever it was open before and is gone now (even on a skip),
        # so an aborted import never leaves the user without their manager window.
        if manager_state and manager_state["was_running"] and not _manager_process_ids():
            summary["relaunch"] = relaunch_manager(cfg)
    return summary


def _import_into_library(
    cfg: ProjectConfig,
    sources: list[Path],
    out_dir: Path,
    add_to_profile: str,
    summary: dict[str, Any],
) -> None:
    """Inner loop of `import_sources_to_library`; mutates `summary` in place."""
    hd2mod_exe = Path(cfg.paths.hd2mod_exe)
    manager_root = Path(cfg.paths.hd2_manager_root)

    for src in sources:
        src_p = Path(src)
        if not src_p.is_file():
            summary["sources"].append({"source": str(src_p), "applied": False, "error": "missing file"})
            continue
        entry: dict[str, Any] = {"source": str(src_p), "applied": False}

        # `hd2mod import apply` always ADDS a library node (fresh node id, folder suffixed `_2`
        # on a name clash) — it never replaces by manifest Guid. True in-place update therefore
        # means: delete the previous build's node first, then import the new package.
        if cfg.hd2.import_replace:
            display = _manifest_display_name(src_p)
            if display:
                stale_ids = _library_mods_named(cfg, display)
                if stale_ids:
                    removed = delete_library_mods(cfg, stale_ids, out_dir, src_p.stem)
                    if not removed.get("deleted"):
                        # `mod list` can lag one generation behind the last apply, in which case
                        # the ids are already gone. Re-query once and retry before giving up.
                        fresh_ids = _library_mods_named(cfg, display)
                        if fresh_ids and fresh_ids != stale_ids:
                            removed = delete_library_mods(cfg, fresh_ids, out_dir, src_p.stem + "_retry")
                            stale_ids = fresh_ids
                    entry["replaced_ids"] = stale_ids
                    entry["replace"] = removed
                    summary.setdefault("replaced", []).append(
                        {"source": str(src_p), "display_name": display, "removed": stale_ids,
                         "deleted": removed.get("deleted", False)}
                    )

        p_insp = _run_hd2mod(
            hd2mod_exe, ["import", "inspect", str(src_p), "--manager-root", str(manager_root), "--json"],
            cwd=manager_root,
        )
        entry["inspect_rc"] = p_insp.returncode
        entry["inspect"] = _try_parse_json(p_insp.stdout)

        plan_path = out_dir / f"hd2_import_plan_{src_p.stem}.json"
        plan_args = [
            "import", "plan", str(src_p), "--output", str(plan_path), "--overwrite",
            "--manager-root", str(manager_root), "--json",
        ]
        if add_to_profile:
            plan_args += ["--add-to-profile", add_to_profile]
        p_plan = _run_hd2mod(hd2mod_exe, plan_args, cwd=manager_root)
        entry["plan_rc"] = p_plan.returncode
        entry["plan_path"] = str(plan_path)
        entry["plan"] = _try_parse_json(p_plan.stdout)

        p_val = _run_hd2mod(
            hd2mod_exe, ["import", "validate", "--plan", str(plan_path), "--manager-root", str(manager_root), "--json"],
            cwd=manager_root,
        )
        val_json = _try_parse_json(p_val.stdout)
        entry["validate_rc"] = p_val.returncode
        entry["validate"] = val_json

        if cfg.hd2.confirm_import and p_val.returncode == 0 and (val_json or {}).get("ok", False):
            p_app = _run_hd2mod(
                hd2mod_exe,
                ["import", "apply", "--plan", str(plan_path), "--confirm", "--manager-root", str(manager_root), "--json"],
                cwd=manager_root,
            )
            entry["apply_rc"] = p_app.returncode
            entry["apply"] = _try_parse_json(p_app.stdout)
            entry["applied"] = p_app.returncode == 0
            summary["applied"] = summary["applied"] or entry["applied"]
        summary["sources"].append(entry)


def extract_hd2_patch_unit_meshes(
    cfg: ProjectConfig,
    patch_file: Path,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Read back the actual post-vpk2patch HD2 Unit meshes directly from `patch_file` for visual verification."""
    from .ias_exporter import TYPE_UNIT, parse_patch_toc

    if not patch_file.is_file():
        return []
    _, _, entries = parse_patch_toc(patch_file)
    fmt_sizes = {0: 4, 1: 8, 2: 12, 3: 16, 4: 4, 24: 16, 28: 4, 29: 4, 30: 4, 33: 4, 35: 8}
    meshes: list[tuple[str, np.ndarray, np.ndarray]] = []
    for e in entries:
        if e.type_id != TYPE_UNIT or len(e.gpu_data) <= 1000:
            continue
        toc = e.toc_data
        if len(toc) < 0x60:
            continue
        ver = struct.unpack_from("<I", toc, 0x2C)[0]
        st_info_off = struct.unpack_from("<I", toc, 0x5C)[0]
        if st_info_off == 0 or st_info_off + 4 > len(toc):
            continue
        n_streams = struct.unpack_from("<I", toc, st_info_off)[0]
        if n_streams == 0:
            continue
        s_rel = struct.unpack_from("<I", toc, st_info_off + 4)[0]
        sat = st_info_off + s_rel
        n_comp = struct.unpack_from("<Q", toc, sat + 328)[0]
        n_verts, stride = struct.unpack_from("<II", toc, sat + 352)
        n_idx, idx_type = struct.unpack_from("<II", toc, sat + 392)
        v_off_b, _v_sz, i_off_b, _i_sz = struct.unpack_from("<IIII", toc, sat + 416)
        pos_off = -1
        cur_b = 0
        fmt_ok = True
        for ci in range(n_comp):
            kind, fmt, cidx, _ = struct.unpack_from("<IIIQ", toc, sat + 8 + 20 * ci)
            eff_fmt = (fmt + 4) if (ver in (1, 10800436, 10800437) and fmt > 16) else fmt
            size = fmt_sizes.get(eff_fmt)
            if size is None:
                # Unknown component width: the cursor cannot be advanced safely, and a silent
                # zero advance would read the positions out of the wrong bytes.
                fmt_ok = False
                break
            if kind == 0 and cidx == 0:
                pos_off = cur_b
            cur_b += size
        if (not fmt_ok) or pos_off < 0 or n_verts == 0 or n_idx == 0:
            continue
        raw = np.frombuffer(e.gpu_data, dtype=np.uint8, count=n_verts * stride, offset=v_off_b).reshape(n_verts, stride)
        pos = raw[:, pos_off : pos_off + 12].copy().view(np.float32).reshape(n_verts, 3)
        idx_dtype = np.uint32 if idx_type == 1 else np.uint16
        idx_arr = np.frombuffer(e.gpu_data, dtype=idx_dtype, count=n_idx, offset=i_off_b).astype(np.int32)
        nt = len(idx_arr) // 3
        if nt == 0:
            continue
        tris = idx_arr[: nt * 3].reshape(nt, 3)
        meshes.append((f"0x{e.file_id:016x}", pos, tris))
    return meshes


def lift_patch_sole_to_ground(
    cfg: ProjectConfig,
    patch_file: Path,
    target_min_z: float = 0.004,
    feather_top_z: float = 0.88,
) -> float:
    """Smoothly lift leg/boot vertices below `feather_top_z` (hips) in-place inside `patch_file`
    so the lowest sole/high-heel tip stands cleanly on the floor (`target_min_z` ~= +4 mm)
    instead of sinking -9 cm underground from vpk2patch's fixed MeshShift.Z, while keeping
    torso, arms, hands, and head 100% locked on HD2's weapon/grip bones!

    Returns the applied vertical lift in meters (0.0 if already >= target_min_z).
    """
    if not patch_file.is_file():
        return 0.0
    from . import hd2unit
    from .ias_exporter import TYPE_UNIT, parse_patch_toc, write_patch_triad

    hdr_prefix, _toff, entries = parse_patch_toc(patch_file)
    # Pass 1: measure global minimum Z across all unit streams
    global_min_z = float("inf")
    for e in entries:
        if e.type_id != TYPE_UNIT or len(e.gpu_data) < 1000:
            continue
        try:
            u = hd2unit.Unit(e.toc_data, bytearray(e.gpu_data))
        except Exception:
            continue
        for stream in u.streams:
            pos_c = stream.comp("position")
            if pos_c is None or stream.num_vertices == 0:
                continue
            poff = pos_c["byte_offset"]
            vbuf = np.frombuffer(
                e.gpu_data, dtype=np.uint8,
                count=stream.num_vertices * stream.vertex_stride,
                offset=stream.vertex_buffer_offset,
            ).reshape(stream.num_vertices, stream.vertex_stride)
            pos = vbuf[:, poff : poff + 12].copy().view(np.float32).reshape(stream.num_vertices, 3)
            zmin = float(pos[:, 2].min())
            if zmin < global_min_z:
                global_min_z = zmin

    if not np.isfinite(global_min_z) or global_min_z >= target_min_z - 0.005:
        return 0.0

    lift = float(target_min_z - global_min_z)
    if lift > 0.25:
        lift = 0.25  # safety clamp

    # Pass 2: apply smooth lower-body Z lift (100% at sole -> 0% at feather_top_z hips) to every unit stream
    changed = False
    for e in entries:
        if e.type_id != TYPE_UNIT or len(e.gpu_data) < 1000:
            continue
        try:
            u = hd2unit.Unit(e.toc_data, bytearray(e.gpu_data))
        except Exception:
            continue
        gpu_mut = bytearray(e.gpu_data)
        unit_changed = False
        for stream in u.streams:
            pos_c = stream.comp("position")
            if pos_c is None or stream.num_vertices == 0:
                continue
            poff = pos_c["byte_offset"]
            start = stream.vertex_buffer_offset
            end = start + stream.num_vertices * stream.vertex_stride
            vbuf = np.frombuffer(gpu_mut[start:end], dtype=np.uint8).reshape(stream.num_vertices, stream.vertex_stride).copy()
            pos = vbuf[:, poff : poff + 12].copy().view(np.float32).reshape(stream.num_vertices, 3)
            z = pos[:, 2].astype(np.float64)
            if float(z.min()) >= feather_top_z:
                continue
            t = np.clip((z - global_min_z) / max(feather_top_z - global_min_z, 0.1), 0.0, 1.0)
            # Smoothstep falloff: 1.0 at sole/heels, 0.0 at hips & above (arms/hands/head untouched!)
            w = 1.0 - (t * t * (3.0 - 2.0 * t))
            pos[:, 2] = (z + lift * w).astype(np.float32)
            vbuf[:, poff : poff + 12] = pos.view(np.uint8).reshape(stream.num_vertices, 12)
            gpu_mut[start:end] = vbuf.tobytes()
            unit_changed = True
        if unit_changed:
            e.gpu_data = bytes(gpu_mut)
            changed = True

    if changed:
        # Preserve any trailing HD2PBX01 container appended past TOC gpu offsets!
        gpu_path = Path(str(patch_file) + ".gpu_resources")
        orig_gpu = gpu_path.read_bytes() if gpu_path.is_file() else b""
        pbx_idx = orig_gpu.find(b"HD2PBX01")
        pbx_tail = orig_gpu[pbx_idx:] if pbx_idx >= 0 else b""
        write_patch_triad(patch_file, hdr_prefix, entries)
        if pbx_tail:
            with gpu_path.open("ab") as fp:
                fp.write(pbx_tail)
        return lift
    return 0.0


def relax_patch_shoulder_hump(
    cfg: ProjectConfig,
    patch_file: Path,
    drop_m: float = 0.040,
) -> float:
    """Counteract HD2 male ArmRefit's upward deltoid shift so female shoulders slope naturally
    downward from the collarbone instead of hunching above the shoulder line.

    Applies a smooth bell-shaped vertical relaxation peaking at |x| ~= 0.22 m (shoulder cap)
    for vertices in the shoulder/upper-arm height band (z in 1.24..1.58 m), fading smoothly to:
    - 0.0 at |x| <= 0.09 m (neck/chest centerline untouched)
    - 0.0 at |x| >= 0.52 m (forearms, wrists, and hands stay 100% locked on weapon bones)
    - 0.0 at z <= 1.24 m (bust/ribcage/waist untouched) and z >= 1.60 m (head/hair untouched)
    """
    if drop_m <= 1e-4 or not patch_file.is_file():
        return 0.0
    from . import hd2unit
    from .ias_exporter import TYPE_UNIT, parse_patch_toc, write_patch_triad

    hdr_prefix, _toff, entries = parse_patch_toc(patch_file)
    changed = False

    def _smoothstep(t: np.ndarray) -> np.ndarray:
        tc = np.clip(t, 0.0, 1.0)
        return tc * tc * (3.0 - 2.0 * tc)

    for e in entries:
        if e.type_id != TYPE_UNIT or len(e.gpu_data) < 1000:
            continue
        try:
            u = hd2unit.Unit(e.toc_data, bytearray(e.gpu_data))
        except Exception:
            continue
        gpu_mut = bytearray(e.gpu_data)
        unit_changed = False
        for stream in u.streams:
            pos_c = stream.comp("position")
            if pos_c is None or stream.num_vertices == 0:
                continue
            poff = pos_c["byte_offset"]
            start = stream.vertex_buffer_offset
            end = start + stream.num_vertices * stream.vertex_stride
            vbuf = np.frombuffer(gpu_mut[start:end], dtype=np.uint8).reshape(stream.num_vertices, stream.vertex_stride).copy()
            pos = vbuf[:, poff : poff + 12].copy().view(np.float32).reshape(stream.num_vertices, 3)

            ax = np.abs(pos[:, 0].astype(np.float64))
            z = pos[:, 2].astype(np.float64)

            # Lateral bell: rises from 0 at |x|=0.09 -> 1 at |x|=0.21, falls from 1 at |x|=0.28 -> 0 at |x|=0.52
            wx_in = _smoothstep((ax - 0.09) / 0.12)
            wx_out = 1.0 - _smoothstep((ax - 0.28) / 0.24)
            wx = wx_in * wx_out

            # Vertical gate: rises from 0 at z=1.24 -> 1 at z=1.36, falls from 1 at z=1.52 -> 0 at z=1.60 (protects head/hair!)
            wz_lo = _smoothstep((z - 1.24) / 0.12)
            wz_hi = 1.0 - _smoothstep((z - 1.52) / 0.08)
            wz = wz_lo * wz_hi

            w = wx * wz
            if float(w.max()) < 1e-4:
                continue
            pos[:, 2] = (z - drop_m * w).astype(np.float32)
            vbuf[:, poff : poff + 12] = pos.view(np.uint8).reshape(stream.num_vertices, 12)
            gpu_mut[start:end] = vbuf.tobytes()
            unit_changed = True

        if unit_changed:
            e.gpu_data = bytes(gpu_mut)
            changed = True

    if changed:
        gpu_path = Path(str(patch_file) + ".gpu_resources")
        orig_gpu = gpu_path.read_bytes() if gpu_path.is_file() else b""
        pbx_idx = orig_gpu.find(b"HD2PBX01")
        pbx_tail = orig_gpu[pbx_idx:] if pbx_idx >= 0 else b""
        write_patch_triad(patch_file, hdr_prefix, entries)
        if pbx_tail:
            with gpu_path.open("ab") as fp:
                fp.write(pbx_tail)
        return drop_m
    return 0.0

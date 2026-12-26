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
    s = (text or "").strip()
    if not s:
        return None
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(s):
        if ch != "{":
            continue
        try:
            data, _ = decoder.raw_decode(s, idx)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(data, dict):
            return data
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


IAS_ROLE_NOTES_PREFIX = "[IAS 2.0 角色 "


def _manifest_identity(zip_path: Path) -> tuple[str | None, str | None]:
    """Read `(Name, Guid)` from a built package's `manifest.json` (lower-cased Guid)."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                if name.endswith("manifest.json"):
                    data = json.loads(zf.read(name).decode("utf-8-sig"))
                    nm = data.get("Name")
                    gd = data.get("Guid")
                    return (str(nm) if nm else None, str(gd).lower() if gd else None)
    except Exception:
        return None, None
    return None, None


def _is_ias2_ready_zip(zip_path: Path) -> bool:
    """True when `zip_path` is a ready IAS 2.0 package (`hd2mod ias convert2` output).

    The project names these `*_ias2.zip`; their manifest carries an `Addon` option wrapping the
    patch payload. Native / prereq packages have neither an `Options` block nor an `Addon/` dir.
    """
    if zip_path.name.lower().endswith("_ias2.zip"):
        return True
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            if not any(n.startswith("Addon/") and ".patch_" in n for n in names):
                return False
            for name in names:
                if name.endswith("manifest.json"):
                    data = json.loads(zf.read(name).decode("utf-8-sig"))
                    return any(
                        isinstance(opt, dict) and "Addon" in (opt.get("Include") or [])
                        for opt in (data.get("Options") or [])
                    )
    except Exception:
        return False
    return False


def _ias_role_notes(notes: str | None, node_id: str) -> str:
    """Prefix notes with `[IAS 2.0 角色 <32hex>]` exactly like `IasModTransaction.EnsureLabel`."""
    base = notes or ""
    tag = f"{IAS_ROLE_NOTES_PREFIX}{node_id.replace('-', '').lower()}]"
    if base.startswith(IAS_ROLE_NOTES_PREFIX):
        return base
    return f"{tag} {base}".rstrip()


def _write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def tag_ias2_role_nodes(
    cfg: ProjectConfig,
    zip_path: Path,
    apply_json: dict[str, Any] | None,
) -> dict[str, Any]:
    """Mark a just-imported ready IAS 2.0 package as an IAS role node in the mod library.

    HD2ModManager's IAS page (`IasDeploymentService.ReadOfficialRoles`) only lists nodes whose
    notes start with `[IAS 2.0 角色 <node-id:N>]` (what its drag-drop path
    `ImportOfficialReadyBatchAsync` writes) or that have a companion registered in
    `library/roles.json`. `hd2mod import apply` is the plain-mod path and writes neither, so a
    build imported through it lands in the normal mod list only. After a successful apply of a
    ready `*_ias2.zip` we prefix the imported root node's notes in `library.json` and in the
    node's `.hd2modmanager-mod.json` sidecar so the IAS page recognises it.

    Must run while the manager is closed (the import flow already guarantees that).
    """
    info: dict[str, Any] = {"tagged": [], "skipped": None, "error": None}
    zip_p = Path(zip_path)
    if not _is_ias2_ready_zip(zip_p):
        info["skipped"] = "not an IAS 2.0 ready package"
        return info
    applied = (apply_json or {}).get("applied") or {}
    library_raw = str(applied.get("libraryRoot") or cfg.paths.hd2_mods_library or "").strip()
    if not library_raw:
        info["error"] = "library root not configured"
        return info
    library_root = Path(library_raw)
    library_json = library_root / "library.json"
    if not library_json.is_file():
        info["error"] = f"library.json not found at {library_json}"
        return info

    display_name, manifest_guid = _manifest_identity(zip_p)
    candidate_ids = {
        str(i).lower()
        for key in ("importedNodeIds", "addedNodeIds")
        for i in (applied.get(key) or [])
    }
    try:
        data = json.loads(library_json.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        info["error"] = f"cannot read {library_json}: {exc}"
        return info
    nodes: dict[str, Any] = data.get("nodes") or {}

    tagged_sources: dict[str, str] = {}
    candidates: list[str] = []
    for nid, node in nodes.items():
        meta = node.get("metadata") or {}
        if meta.get("kind") != "standard" or meta.get("sourcePackagePath"):
            continue
        notes = meta.get("notes") or ""
        if notes.startswith(IAS_ROLE_NOTES_PREFIX):
            src = (meta.get("sourcePackageGuid") or "").lower()
            if src:
                tagged_sources.setdefault(src, nid)
            continue
        if candidate_ids and nid.lower() not in candidate_ids:
            continue
        if manifest_guid and (meta.get("sourcePackageGuid") or "").lower() not in ("", manifest_guid):
            continue
        if display_name and meta.get("name") and meta.get("name") != display_name:
            continue
        candidates.append(nid)
    if not candidates:
        info["skipped"] = "no matching library node"
        return info
    # A fresh plain import always gets a random node id, so there is one candidate per package.
    # If several match (no apply projection to narrow them), take the newest.
    candidates.sort(key=lambda n: str((nodes[n].get("metadata") or {}).get("createdUtc") or ""), reverse=True)
    node_id = candidates[0]
    if manifest_guid and manifest_guid in tagged_sources and tagged_sources[manifest_guid].lower() != node_id.lower():
        info["skipped"] = (
            f"another IAS role node ({tagged_sources[manifest_guid]}) already owns manifest {manifest_guid}"
        )
        return info

    entry, err = _write_role_tag(library_json, library_root, data, node_id)
    if err:
        info["error"] = err
    if entry:
        info["tagged"].append(entry)
    return info


def _write_role_tag(
    library_json: Path,
    library_root: Path,
    data: dict[str, Any],
    node_id: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Write the role tag into `library.json` + the node's sidecar; returns `(entry, error)`."""
    nodes: dict[str, Any] = data.get("nodes") or {}
    node = nodes.get(node_id)
    if node is None:
        return None, f"node {node_id} missing from {library_json}"
    meta = node.setdefault("metadata", {})
    meta["notes"] = _ias_role_notes(meta.get("notes"), node_id)
    _write_json_atomic(library_json, data)
    error: str | None = None
    rel = node.get("relativePath")
    if rel:
        sidecar = library_root / str(rel) / ".hd2modmanager-mod.json"
        if sidecar.is_file():
            try:
                side = json.loads(sidecar.read_text(encoding="utf-8-sig"))
                side["notes"] = meta["notes"]
                _write_json_atomic(sidecar, side)
            except Exception as exc:
                error = f"tagged library.json but sidecar update failed: {exc}"
    return {"id": node_id, "name": meta.get("name"), "notes": meta["notes"]}, error


# `hd2mod ias convert2` stamps every ready package with this description; the plain import path
# keeps it as the node's notes, which is how pre-fix builds can be recognised for backfill.
IAS2_READY_NOTES_PREFIX = "配合 IAS Patch 前置与物理解算"


def backfill_ias2_role_tags(cfg: ProjectConfig) -> dict[str, Any]:
    """Tag ready IAS 2.0 packages that were already imported as plain mods before the import
    flow wrote the `[IAS 2.0 角色 <id>]` prefix.

    Touches only untagged `standard` nodes whose notes start with convert2's description, and
    skips any package whose `sourcePackageGuid` already has a tagged role node (otherwise the IAS
    page would show two roles owning one armor). Run with HD2ModManager closed.
    """
    info: dict[str, Any] = {"tagged": [], "skipped": [], "error": None}
    library_raw = str(cfg.paths.hd2_mods_library or "").strip()
    library_root = Path(library_raw) if library_raw else None
    library_json = library_root / "library.json" if library_root is not None else None
    if library_json is None or not library_json.is_file():
        info["error"] = f"library.json not found at {library_json}"
        return info
    try:
        data = json.loads(library_json.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        info["error"] = f"cannot read {library_json}: {exc}"
        return info
    nodes: dict[str, Any] = data.get("nodes") or {}
    tagged_sources: dict[str, str] = {}
    pending: list[str] = []
    for nid, node in nodes.items():
        meta = node.get("metadata") or {}
        if meta.get("kind") != "standard" or meta.get("sourcePackagePath"):
            continue
        notes = meta.get("notes") or ""
        src = (meta.get("sourcePackageGuid") or "").lower()
        if notes.startswith(IAS_ROLE_NOTES_PREFIX):
            if src:
                tagged_sources.setdefault(src, nid)
        elif notes.startswith(IAS2_READY_NOTES_PREFIX):
            pending.append(nid)
    for nid in pending:
        meta = nodes[nid].get("metadata") or {}
        src = (meta.get("sourcePackageGuid") or "").lower()
        if src and src in tagged_sources and tagged_sources[src].lower() != nid.lower():
            info["skipped"].append({
                "id": nid,
                "name": meta.get("name"),
                "reason": f"tagged role node {tagged_sources[src]} already owns manifest {src}",
            })
            continue
        entry, err = _write_role_tag(library_json, library_root, data, nid)
        if err:
            info["error"] = err
        if entry:
            info["tagged"].append(entry)
            if src:
                tagged_sources[src] = nid
    return info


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
        pick = ias_patch_zip if (target == "ias_patch" and ias_patch_zip) else ias_pick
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
            if entry["applied"]:
                # `import apply` is the plain-mod path: a ready `*_ias2.zip` imported this way gets
                # no `[IAS 2.0 角色 <id>]` tag, so HD2ModManager's IAS page never lists it. Tag the
                # fresh node now while the manager is still closed (see tag_ias2_role_nodes).
                entry["ias_role"] = tag_ias2_role_nodes(cfg, src_p, entry["apply"])
                if entry["ias_role"].get("tagged"):
                    summary.setdefault("ias_roles", []).extend(entry["ias_role"]["tagged"])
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
        emitted = False
        mesh_at = struct.unpack_from("<I", toc, 0x64)[0] if len(toc) >= 0x68 else 0
        if mesh_at and mesh_at + 4 <= len(toc):
            m_cnt = struct.unpack_from("<I", toc, mesh_at)[0]
            if 1 <= m_cnt <= 4096 and mesh_at + 4 + 4 * m_cnt <= len(toc):
                for mi in range(m_cnt):
                    m_rel = struct.unpack_from("<I", toc, mesh_at + 4 + mi * 4)[0]
                    m_at = mesh_at + m_rel
                    if m_at + 128 > len(toc):
                        continue
                    lod_i = struct.unpack_from("<i", toc, m_at + 56)[0]
                    st_i = struct.unpack_from("<I", toc, m_at + 60)[0]
                    if lod_i != 0 or st_i != 0:
                        continue
                    nsec, sec_o = struct.unpack_from("<II", toc, m_at + 120)
                    if nsec == 0 or nsec > 4096 or m_at + sec_o + 24 * nsec > len(toc):
                        continue
                    secs = [
                        struct.unpack_from("<6I", toc, m_at + sec_o + 24 * si)
                        for si in range(nsec)
                    ]
                    v_start = min(s[1] for s in secs)
                    v_end = max(s[1] + s[2] for s in secs)
                    if v_end <= v_start or v_end > n_verts:
                        continue
                    tri_chunks: list[np.ndarray] = []
                    for _mat_slot, sv_off, _sv_cnt, si_off, si_cnt, _grp in secs:
                        if si_cnt < 3 or si_off + si_cnt > len(idx_arr):
                            continue
                        t = idx_arr[si_off : si_off + (si_cnt // 3) * 3].reshape(-1, 3)
                        offset = int(sv_off - v_start)
                        if offset:
                            t = t + offset
                        ok = (t >= 0).all(axis=1) & (t < (v_end - v_start)).all(axis=1)
                        if np.any(ok):
                            tri_chunks.append(t[ok])
                    if tri_chunks:
                        meshes.append((
                            f"0x{e.file_id:016x}",
                            pos[v_start:v_end],
                            np.vstack(tri_chunks).astype(np.int32),
                        ))
                        emitted = True
                        break
        if emitted:
            continue
        nt = len(idx_arr) // 3
        if nt == 0:
            continue
        tris = idx_arr[: nt * 3].reshape(nt, 3)
        meshes.append((f"0x{e.file_id:016x}", pos, tris))
    return meshes


def extract_hd2_patch_unit_sections(
    cfg: ProjectConfig,
    patch_file: Path,
) -> list[dict[str, Any]]:
    """Decode post-vpk2patch HD2 Unit LOD0 sections with positions, UVs and material IDs.

    Returns a list of ``{"unit", "mat_slot", "mat_id", "verts", "tris", "uvs"}`` dicts used by
    the colored (textured) HD2 preview renderer. ``uvs`` is ``None`` when the Unit stream has
    no UV component. ``mat_id`` is looked up in the Unit TOC material binding table (``0x70``).
    """
    from . import hd2unit
    from .ias_exporter import TYPE_UNIT, parse_patch_toc
    from .vrc_ias_pack import unit_material_table

    if not patch_file.is_file():
        return []
    _, _, entries = parse_patch_toc(patch_file)
    out: list[dict[str, Any]] = []
    for e in entries:
        if e.type_id != TYPE_UNIT or len(e.gpu_data) <= 1000:
            continue
        toc = e.toc_data
        if len(toc) < 0x70:
            continue
        try:
            unit = hd2unit.Unit(toc, bytearray(e.gpu_data))
        except Exception:
            continue
        if not unit.streams:
            continue
        stream = unit.streams[0]
        pos_c = stream.comp("position")
        if pos_c is None or stream.num_vertices == 0 or stream.num_indices < 3:
            continue
        stride = stream.vertex_stride
        v_base = stream.vertex_buffer_offset
        if v_base + stream.num_vertices * stride > len(unit.gpu):
            continue
        raw = np.frombuffer(unit.gpu, dtype=np.uint8, count=stream.num_vertices * stride, offset=v_base).reshape(
            stream.num_vertices, stride
        )
        pos = raw[:, pos_c["byte_offset"] : pos_c["byte_offset"] + 12].copy().view(np.float32).reshape(-1, 3)
        uv = None
        uv_c = stream.comp("uv", 0)
        if uv_c is not None and uv_c["byte_offset"] + 8 <= stride:
            uv_off = uv_c["byte_offset"]
            if uv_c["format_name"] == "vec2_float":
                uv = raw[:, uv_off : uv_off + 8].copy().view(np.float32).reshape(-1, 2)
            elif uv_c["format_name"] == "vec2_half":
                uv = raw[:, uv_off : uv_off + 4].copy().view(np.float16).astype(np.float32).reshape(-1, 2)
        step = 4 if stream.index_buffer_type == 1 else 2
        idx_dtype = np.uint32 if step == 4 else np.uint16
        if stream.index_buffer_offset + stream.num_indices * step > len(unit.gpu):
            continue
        idx = np.frombuffer(
            unit.gpu, dtype=idx_dtype, count=stream.num_indices, offset=stream.index_buffer_offset
        ).astype(np.int64)

        mesh_at = struct.unpack_from("<I", toc, 0x64)[0]
        if mesh_at + 4 > len(toc):
            continue
        m_cnt = struct.unpack_from("<I", toc, mesh_at)[0]
        if m_cnt > 4096 or mesh_at + 4 + 4 * m_cnt > len(toc):
            continue
        mat_table = unit_material_table(toc)
        for mi in range(m_cnt):
            m_rel = struct.unpack_from("<I", toc, mesh_at + 4 + mi * 4)[0]
            m_at = mesh_at + m_rel
            if m_at + 128 > len(toc):
                continue
            lod_i = struct.unpack_from("<i", toc, m_at + 56)[0]
            st_i = struct.unpack_from("<I", toc, m_at + 60)[0]
            if lod_i != 0 or st_i != 0:
                continue
            nsec, sec_o = struct.unpack_from("<II", toc, m_at + 120)
            if nsec == 0 or nsec > 4096 or m_at + sec_o + 24 * nsec > len(toc):
                continue
            for si in range(nsec):
                m_slot, sv_off, _sv_cnt, si_off, si_cnt, _grp = struct.unpack_from(
                    "<6I", toc, m_at + sec_o + 24 * si
                )
                if si_cnt < 3 or si_off + si_cnt > len(idx):
                    continue
                tris = idx[si_off : si_off + si_cnt].reshape(-1, 3)
                if sv_off:
                    tris = tris + int(sv_off)
                tris = tris[(tris >= 0).all(axis=1) & (tris < stream.num_vertices).all(axis=1)]
                if len(tris) == 0:
                    continue
                v_idx = np.unique(tris)
                remap = -np.ones(stream.num_vertices, dtype=np.int64)
                remap[v_idx] = np.arange(len(v_idx), dtype=np.int64)
                tris_c = remap[tris].astype(np.int32)
                mat_id = int(mat_table[m_slot]) if m_slot < len(mat_table) else 0
                out.append({
                    "unit": f"0x{e.file_id:016x}",
                    "mat_slot": int(m_slot),
                    "mat_id": mat_id,
                    "verts": pos[v_idx].astype(np.float64),
                    "tris": tris_c,
                    "uvs": uv[v_idx].astype(np.float64) if uv is not None else None,
                })
    return out


def patch_section_material_names(patch_file: Path) -> dict[int, str]:
    """Map material IDs (int) -> source material names from the sibling ``sections.json``."""
    sec_path = Path(patch_file).parent / "sections.json"
    if not sec_path.is_file():
        return {}
    try:
        data = json.loads(sec_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict[int, str] = {}
    for u in data.get("units", []):
        for s in u.get("sections", []):
            mid = s.get("materialId")
            src = s.get("sourceMaterial")
            if not mid or not src:
                continue
            try:
                out[int(str(mid), 16)] = str(src)
            except Exception:
                continue
    return out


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

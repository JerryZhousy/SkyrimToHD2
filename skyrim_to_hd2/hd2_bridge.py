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
import subprocess
import sys
import tempfile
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


def run_vpk2patch(cfg: ProjectConfig, vpk_path: Path, out_dir: Path) -> Hd2RunResult:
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
    if cfg.hd2.auto_import:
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


def extract_hd2_patch_unit_meshes(
    cfg: ProjectConfig,
    patch_file: Path,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Use hd2mod.exe + HD2ModManager `tools/hd2unit.py` to read back the actual
    post-vpk2patch HD2 Unit meshes for visual verification!
    """
    hd2mod_exe = Path(cfg.paths.hd2mod_exe)
    manager_root = Path(cfg.paths.hd2_manager_root)
    tools_dir = manager_root / "tools"
    if not hd2mod_exe.is_file() or not (tools_dir / "hd2unit.py").is_file():
        return []

    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import hd2unit  # type: ignore

    p_list = _run_hd2mod(
        hd2mod_exe,
        ["patch", "entries", "list", str(patch_file), "--manager-root", str(manager_root), "--json"],
        cwd=manager_root,
    )
    info = _try_parse_json(p_list.stdout)
    if not info:
        return []

    entries = (info.get("patch") or {}).get("entries") or info.get("entries") or []
    unit_entries: list[tuple[str, str]] = []
    for e in entries:
        kind = str(e.get("kind") or e.get("typeName") or "").lower()
        tid = str(e.get("typeId") or "")
        fid = str(e.get("fileId") or "")
        gpu_sz = int(e.get("gpuResourceSize") or 0)
        if kind == "unit" and tid and fid and gpu_sz > 1000:
            unit_entries.append((tid, fid))

    if not unit_entries:
        return []

    meshes: list[tuple[str, np.ndarray, np.ndarray]] = []
    with tempfile.TemporaryDirectory(prefix="hd2_unit_preview_") as tmp:
        tmp_dir = Path(tmp)
        for tid, uid in unit_entries:
            u_out = tmp_dir / uid
            u_out.mkdir(parents=True, exist_ok=True)
            p_exp = _run_hd2mod(
                hd2mod_exe,
                [
                    "patch", "entry", "export", str(patch_file), tid, uid,
                    "--output", str(u_out), "--overwrite",
                    "--manager-root", str(manager_root), "--json",
                ],
                cwd=manager_root,
            )
            exp_json = _try_parse_json(p_exp.stdout)
            if p_exp.returncode != 0 or not exp_json:
                continue
            keydir = Path((exp_json.get("export") or {}).get("keyDirectory") or u_out)
            toc_path = keydir / "toc.bin"
            gpu_path = keydir / "gpu_resources.bin"
            if not toc_path.is_file() or not gpu_path.is_file():
                continue
            try:
                gpu_bytes = gpu_path.read_bytes()
                unit = hd2unit.Unit(toc_path.read_bytes(), bytearray(gpu_bytes))
                verts_chunks = []
                tris_chunks = []
                voff = 0
                for stream in unit.streams[:1]:
                    pos_c = stream.comp("position")
                    if pos_c is None or stream.num_vertices == 0 or stream.num_indices == 0:
                        continue
                    vbuf = np.frombuffer(
                        gpu_bytes,
                        dtype=np.uint8,
                        count=stream.num_vertices * stream.vertex_stride,
                        offset=stream.vertex_buffer_offset,
                    ).reshape(stream.num_vertices, stream.vertex_stride)
                    poff = pos_c["byte_offset"]
                    pos = vbuf[:, poff : poff + 12].copy().view(np.float32).reshape(stream.num_vertices, 3)
                    idx_dtype = np.uint32 if stream.index_buffer_type == 1 else np.uint16
                    idx_arr = np.frombuffer(
                        gpu_bytes,
                        dtype=idx_dtype,
                        count=stream.num_indices,
                        offset=stream.index_buffer_offset,
                    ).astype(np.int32)
                    nt = len(idx_arr) // 3
                    if nt == 0:
                        continue
                    tris = idx_arr[: nt * 3].reshape(nt, 3)
                    verts_chunks.append(pos)
                    tris_chunks.append(tris + voff)
                    voff += len(pos)
                if verts_chunks:
                    meshes.append((uid, np.vstack(verts_chunks), np.vstack(tris_chunks)))
            except Exception:
                continue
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
    tools_dir = Path(cfg.paths.hd2_manager_root) / "tools"
    if not (tools_dir / "hd2unit.py").is_file() or not patch_file.is_file():
        return 0.0
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import hd2unit  # type: ignore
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
    tools_dir = Path(cfg.paths.hd2_manager_root) / "tools"
    if not (tools_dir / "hd2unit.py").is_file():
        return 0.0
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import hd2unit  # type: ignore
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

"""Build clean platform-specific release archives for SkyrimToHD2.

Usage:
    python tools/build_release.py --platform windows
    python tools/build_release.py --platform linux
    python tools/build_release.py --platform all --out-dir out/release
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import time
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent

README_EN = """# SkyrimToHD2

Automated pipeline to convert **VRChat avatars/outfits** (Route 1) or **Skyrim SE (Mod Organizer 2) outfits onto existing HD2 character mod bodies** (Route 2) into **Helldivers 2** ready-to-import packages.
By default (`--mode both`), a single build outputs both:
- **IAS 2.0 single package (`*_ias2.zip`)**: custom female-proportioned skeleton (`.rigbin`) with breast/butt/hair/skirt physics (`.hd2phys`) and F4 appearance panel integration via HD2ModManager. (1.x dual-package format also supported with `--ias-format v1` or `both`.)
- **Native swap package (`*_native.zip`)**: standalone vanilla-skeleton replacement that does **not** require IAS.

> **Platform packages**: The **Windows** archive is distributed on Nexus Mods / AyakaMods and GitHub Releases. **Linux** users should download `SkyrimToHD2-v*-linux.tar.gz` from [GitHub Releases](https://github.com/JerryZhousy/SkyrimToHD2/releases).

## Routes

| Route (`body.preset`) | Status | Requirements | Summary |
| --- | --- | --- | --- |
| **Route 1A: `vrc_ias_pack`** | **Formalized** | Headless Blender + `hd2mod ias pack` + bundled `third_party/hd2sdk_ce` | Packs a VRChat FBX avatar into a reusable HD2 base character mod (supports `vrc_base_only` staging and shape-key baking), then fits Skyrim outfits via the Route 2 backend. |
| **Route 1B: `vrc_fbx`** | Experimental | Headless Blender + bundled `third_party/hd2sdk_ce` | Standalone VRChat FBX export with optional VRChat outfit archives (`vrc_outfit_fbx`) and Unity **lilToon** shader porting. |
| **Route 2: `hd2_mod`** (default) | **Recommended / Stable** | Headless Blender + bundled `third_party/hd2sdk_ce` | Extracts LOD0 body/head/hair/materials from an existing HD2 character mod and fits Skyrim outfits with DQS, RBF pose alignment, smooth cage fitting, and BVHTree anti-clipping pushout. Supports high-heel foot refitting and multi-armor native patches (`--extra-native-armors`). |

## Important Notices & Disclaimer

> **Why confirmation is required before building**: SkyrimToHD2 ships no models or textures of its own and relies heavily on other creators' mods and assets. To respect original authors and prevent copyright or permission disputes, both the CLI and GUI require you to manually confirm this disclaimer before producing any mod files.

1. **Obtain Original Authors' Permission First**: This tool only provides local format conversion and rigging/material utilities and **grants no rights to convert or redistribute third-party assets**. Before using another creator's Skyrim SE outfit mod, HD2 character mod, VRChat avatar/outfit, textures, or presets to make a mod — especially before sharing or publishing it — you **must** check the original license/terms and **obtain explicit permission from the original author(s)** and credit them properly.
2. **No Liability for Unauthorized Use**: Do **not** use this tool to convert or redistribute paid, private, or port-prohibited assets without permission. Any copyright disputes, takedowns, account penalties, or legal liabilities resulting from unauthorized conversions or uploads are **solely the responsibility of the user**, not the authors or contributors of `SkyrimToHD2`.
3. **Attribution Required for Published Mods**: Any mod package generated with `SkyrimToHD2` (`*_ias2.zip`, `*_patch.zip`, `*.hd2irpack.zip`, `*_native.zip`, or derivatives) published on Nexus Mods, AyakaMods, Discord, or elsewhere **must** credit `SkyrimToHD2` and link to `https://github.com/JerryZhousy/SkyrimToHD2`.
4. **No Game or Mod Assets Included**: This tool ships no Skyrim, VRChat, Helldivers 2, or third-party mod copyrighted assets. You must supply your own local installations and legally obtained files.
5. **Anti-Cheat / Modding Disclaimer**: Helldivers 2 is a multiplayer game with anti-cheat measures. Although client-side cosmetic mods are widely used, modding is done entirely at your own risk.

## AI-Generated Content Disclosure

The majority of this tool's source code, scripts, technical documentation, and automated tests were generated with the assistance of generative AI coding agents (LLMs), directed, reviewed, and tested in-game by the author. This release contains no AI-generated meshes, textures, voices, or copyrighted game assets. On platforms with AI disclosure policies (such as Nexus Mods and AyakaMods), this project is labeled as `AI-Generated Content`.

## Tip: Hand Off to a Local AI Agent (End-to-End Workflow)

If you use a local AI coding agent with terminal and vision capabilities (such as Claude Code, Codex, or Antigravity), you can hand this folder directly (this release package already bundles `AGENTS.md` and the active `docs/agent/` workflow docs) along with your authorized local mod/asset paths to the AI and let it run the full workflow — including **visual clipping/normal checks** — and deliver the final previews and mod package.

Example prompt you can copy and paste:

```text
Use SkyrimToHD2 in this folder to convert my local assets into a Helldivers 2 mod:
- Route: <hd2_mod (Route 2) or vrc_ias_pack / vrc_fbx (Route 1)>
- Base character / avatar: <local HD2 base mod name or VRC FBX/archive path>
- Outfit mod path: <local Skyrim MO2 outfit mod or VRC outfit path>
- Target armor: <e.g. UF-16 / DP-8 / O-3>

I confirm I have permission from the original authors and accept the tool disclaimer (--accept-disclaimer).
Please:
1. Inspect .env, outfit parts, color variants, and conflicts first, and briefly confirm the plan with me.
2. Build with previews and diagnostics enabled (--preview-diagnostics fit normals).
3. Visually inspect *_preview_*.png, *_diag_fit.png (red = clipping), and *_diag_normals.png (magenta = inverted normals); iterate parameters (clearance_mm, surface_fit_strength, exclude_nifs, material_presets, etc.) and rebuild until clean with no unexpected warnings in build_report.json.
4. Deliver the final preview images, mod ZIP path(s), strict import inspect status, and a concise summary of adjustments.
```

## Quick Start

### Prerequisites
- **Python 3.10+** (3.12+ recommended; `pip` available on PATH)
- **Blender** (for `hd2_mod` and VRC routes; tested with Blender 5.x; 4.x–5.2+ supported via patched `third_party/hd2sdk_ce`)
- **HD2ModManager** (`bin/hd2mod.exe` and `texconv.exe`)
- **Mod Organizer 2 (MO2)** with Skyrim SE outfits (for Skyrim outfit conversion)
- **Helldivers 2** game `data` folder
- *(Optional)* **IAS (Integrated Armor System)** installation for custom female skeleton packages

### Installation & Launch
- **Windows**: Double-click `setup.bat` (creates `.env` from `.env.example` and runs `pip install -e .`), edit `.env`, then double-click `run_gui.bat` (desktop GUI with mandatory disclaimer popup) or `run_wizard.bat` (6-step CLI wizard).
- **Linux**: Run `./setup.sh`, edit `.env`, then run `./run_gui.sh` or `python3 -m skyrim_to_hd2 --help`. (Note: native Linux without Wine requires replacing `third_party/hd2sdk_ce/deps/texconv` with the Linux build noted in `third_party/hd2sdk_ce/README.md`.)
- Optional speedup dependencies: `pip install -e ".[fast]"` (adds `imagecodecs`, `bethkit`, `moderngl`, `meshopt`, `libigl`).

```bash
# Inspect local mods, presets, and target armors
python -m skyrim_to_hd2 list-hd2-mods
python -m skyrim_to_hd2 list-outfits
python -m skyrim_to_hd2 list-ias-armors --filter UF-16
python -m skyrim_to_hd2 list-material-presets

# Launch desktop GUI
python -m skyrim_to_hd2 gui

# Build from a config file (prints disclaimer and requires typing YES; pass --accept-disclaimer for scripts)
python -m skyrim_to_hd2 build -c configs/my_outfit.json
```

For full configuration reference and Chinese documentation, see [README.md](README.md).

## License & Third-Party Credits

- Licensed under **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)** — see `LICENSE`.
- See `THIRD_PARTY_NOTICES.md` for full third-party notices and acknowledgments, including:
  - **HD2SDK-CommunityEdition** (`Boxofbiscuits97`, `kboykboy2`, Toasted modding team) — vendored with headless/Blender 5.2+/fast-mesh patches
  - **hd2-material-workshop** (`MCBlackWhite` et al., `AGPL-3.0-only`) — lilToon shader porting patterns
  - **lilToon** (`lilxyzw`, MIT) — shader math reference
  - **Python `lz4`** binaries (bundled via HD2SDK-CE; Windows `.pyd` in Windows package, Linux `.so` in Linux package)
"""

SETUP_BAT = """@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
cd /d "%~dp0"

echo [SkyrimToHD2] Checking Python...
where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found on PATH. Please install Python 3.10+ and check "Add python.exe to PATH".
    pause
    exit /b 1
)

python --version
echo.
echo [SkyrimToHD2] Installing Python package in editable mode...
python -m pip install --upgrade pip setuptools
python -m pip install -e .
if errorlevel 1 (
    echo [ERROR] pip install failed.
    pause
    exit /b 1
)

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo.
    echo [SkyrimToHD2] Created .env from .env.example.
    echo Please edit .env with your local MO2, Blender, HD2ModManager, and Helldivers 2 paths.
) else (
    echo.
    echo [SkyrimToHD2] Existing .env found; left unchanged.
)

echo.
echo [SkyrimToHD2] Checking environment...
python -m skyrim_to_hd2 doctor
echo.
echo [SkyrimToHD2] Optional speedup packages:
echo     python -m pip install -e ".[fast]"
echo.
echo [SkyrimToHD2] Setup complete! Edit .env, then run run_gui.bat or run_wizard.bat.
pause
"""

RUN_GUI_BAT = """@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
cd /d "%~dp0"

echo [SkyrimToHD2] Launching desktop GUI...
python -m skyrim_to_hd2 gui
if errorlevel 1 pause
"""

RUN_WIZARD_BAT = """@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
cd /d "%~dp0"

if not exist "configs" mkdir "configs"
echo [SkyrimToHD2] Launching interactive 6-step configuration wizard...
python -m skyrim_to_hd2 wizard -o "configs\\my_outfit.json"
echo.
pause
"""

CLI_CMD = """@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
cd /d "%~dp0"
python -m skyrim_to_hd2 %*
exit /b %ERRORLEVEL%
"""

SETUP_SH = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
    echo "[ERROR] python3 not found on PATH. Please install Python 3.10+." >&2
    exit 1
fi

"$PY" --version
"$PY" -m pip install --upgrade pip setuptools
"$PY" -m pip install -e .

if [ ! -f ".env" ]; then
    cp ".env.example" ".env"
    echo "[SkyrimToHD2] Created .env from .env.example. Edit it with your local paths."
else
    echo "[SkyrimToHD2] Existing .env found; left unchanged."
fi

echo "[SkyrimToHD2] Optional speedup packages: $PY -m pip install -e \".[fast]\""
echo "[SkyrimToHD2] Setup complete! Run ./run_gui.sh or $PY -m skyrim_to_hd2 --help"
"""

RUN_GUI_SH = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec "${PYTHON:-python3}" -m skyrim_to_hd2 gui "$@"
"""

FORBIDDEN_TOKENS = (
    "__pycache__",
    "hd2sdk_ce.ini",
    "console/",
    ".bridge/",
    "docs/agent/archive/",
    "docs/agent/bridge/",
    "ai-studio-bridge",
    "bridge-api",
    "cloud-agent-rules",
    "agent_report",
    "bridge_verify",
    "cat_walker_milltina_o3_uf16.json",
    "evilfall_re",
    "nightveil_trancer",
    "erin_self_use.jslot",
    "Milltina Lune Eclipse",
    "example_erin",
    "example_vrc_base_milltina",
    "example_vrc_fbx_airi",
    "example_vrc_iaspack_milltina",
    "example_vrc_milltina",
    "jslot_head.py",
)


def read_pyproject_version(pyproject: Path) -> str:
    txt = pyproject.read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', txt, re.MULTILINE)
    if not m:
        raise ValueError(f"Could not find version in {pyproject}")
    return m.group(1)


def read_init_version(init_py: Path) -> str:
    txt = init_py.read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', txt, re.MULTILINE)
    if not m:
        raise ValueError(f"Could not find __version__ in {init_py}")
    return m.group(1)


def verify_version_consistency(explicit_version: str = "") -> str:
    py_ver = read_pyproject_version(REPO_ROOT / "pyproject.toml")
    init_ver = read_init_version(REPO_ROOT / "skyrim_to_hd2" / "__init__.py")
    if py_ver != init_ver:
        raise RuntimeError(
            f"Version mismatch: pyproject.toml says {py_ver!r} but skyrim_to_hd2/__init__.py says {init_ver!r}."
        )
    if explicit_version:
        norm = normalize_version(explicit_version)
        if norm != py_ver:
            raise RuntimeError(
                f"Requested release version {norm!r} does not match pyproject.toml / __init__.py ({py_ver!r})."
            )
        return norm
    return py_ver


def read_git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def normalize_version(raw: str) -> str:
    ver = raw.strip().lstrip("vV")
    if not ver:
        raise ValueError("Version string must not be empty.")
    return ver


def should_skip_hd2sdk(rel: Path, platform: str) -> bool:
    parts = set(rel.parts)
    if "__pycache__" in parts or ".github" in parts:
        return True
    if rel.suffix in {".pyc", ".pyo"}:
        return True
    if rel.name == "hd2sdk_ce.ini":
        return True
    if platform == "windows" and rel.suffix == ".so":
        return True
    if platform == "linux" and rel.suffix == ".pyd":
        return True
    return False


def should_skip_pkg(rel: Path) -> bool:
    return "__pycache__" in set(rel.parts) or rel.suffix in {".pyc", ".pyo"}


def collect_entries(platform: str, version: str) -> list[tuple[str, bytes, int]]:
    """Return list of `(archive_rel_path, content_bytes, unix_mode)` for a target platform."""
    entries: list[tuple[str, bytes, int]] = []

    for name in ("pyproject.toml", ".env.example", "LICENSE", "THIRD_PARTY_NOTICES.md", "README.md", "AGENTS.md", "SKILL.md"):
        entries.append((name, (REPO_ROOT / name).read_bytes(), 0o644))

    release_info = {
        "name": "SkyrimToHD2",
        "version": version,
        "platform": platform,
        "git_sha": read_git_sha(),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    entries.append(("release-info.json", (json.dumps(release_info, indent=2) + "\n").encode("utf-8"), 0o644))

    # Active AI agent workflow docs (exclude historical docs/agent/archive/)
    agent_docs = [
        "docs/AGENTS.md",
        "docs/agent/README.md",
        "docs/agent/interactive-outfit-workflow.md",
        "docs/agent/status-and-handover.md",
        "docs/agent/constraints-and-protocols.md",
    ]
    for rel_doc in agent_docs:
        p = REPO_ROOT / rel_doc
        if p.is_file():
            entries.append((rel_doc, p.read_bytes(), 0o644))
    constraints_dir = REPO_ROOT / "docs" / "agent" / "constraints"
    if constraints_dir.is_dir():
        for p in sorted(constraints_dir.glob("*.md")):
            entries.append((f"docs/agent/constraints/{p.name}", p.read_bytes(), 0o644))

    if platform == "windows":
        entries.append(("README_EN.md", README_EN.replace("\n", "\r\n").encode("utf-8"), 0o644))
        entries.append(("skyrim-to-hd2.cmd", CLI_CMD.replace("\n", "\r\n").encode("ascii"), 0o644))
        entries.append(("setup.bat", SETUP_BAT.replace("\n", "\r\n").encode("ascii"), 0o644))
        entries.append(("run_gui.bat", RUN_GUI_BAT.replace("\n", "\r\n").encode("ascii"), 0o644))
        entries.append(("run_wizard.bat", RUN_WIZARD_BAT.replace("\n", "\r\n").encode("ascii"), 0o644))
    else:
        entries.append(("README_EN.md", README_EN.encode("utf-8"), 0o644))
        entries.append(("setup.sh", SETUP_SH.encode("utf-8"), 0o755))
        entries.append(("run_gui.sh", RUN_GUI_SH.encode("utf-8"), 0o755))

    pkg_root = REPO_ROOT / "skyrim_to_hd2"
    for p in sorted(pkg_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(pkg_root)
        if should_skip_pkg(rel):
            continue
        entries.append((f"skyrim_to_hd2/{rel.as_posix()}", p.read_bytes(), 0o644))

    sdk_root = REPO_ROOT / "third_party" / "hd2sdk_ce"
    for p in sorted(sdk_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(sdk_root)
        if should_skip_hd2sdk(rel, platform):
            continue
        mode = 0o755 if p.suffix in {".so", ".exe"} else 0o644
        entries.append((f"third_party/hd2sdk_ce/{rel.as_posix()}", p.read_bytes(), mode))

    cfg_root = REPO_ROOT / "configs"
    for p in sorted(cfg_root.iterdir()):
        if not p.is_file():
            continue
        if p.name.endswith(".example.json") or p.name == "Default Curvy 3BA.xml":
            entries.append((f"configs/{p.name}", p.read_bytes(), 0o644))

    # Safety assertions
    rel_paths = [rel for rel, _, _ in entries]
    forbidden = [
        r for r in rel_paths
        if any(tok in r for tok in FORBIDDEN_TOKENS) or r == ".env" or r.endswith("/.env")
    ]
    if forbidden:
        raise RuntimeError(f"Forbidden files leaked into {platform} package: {forbidden}")
    if platform == "windows":
        if any(r.endswith(".so") for r in rel_paths):
            raise RuntimeError("Linux .so files must not be included in the Windows package.")
        pyds = [r for r in rel_paths if r.endswith(".pyd")]
        if len(pyds) != 9:
            raise RuntimeError(f"Expected 9 Windows .pyd binaries, found {len(pyds)}: {pyds}")
    else:
        if any(r.endswith(".pyd") for r in rel_paths):
            raise RuntimeError("Windows .pyd files must not be included in the Linux package.")
        sos = [r for r in rel_paths if r.endswith(".so")]
        if len(sos) != 9:
            raise RuntimeError(f"Expected 9 Linux .so binaries, found {len(sos)}: {sos}")

    return entries


def build_windows_zip(version: str, out_dir: Path) -> Path:
    pkg_dir = f"SkyrimToHD2-v{version}-windows"
    out_zip = out_dir / f"{pkg_dir}.zip"
    entries = collect_entries("windows", version)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel, data, _mode in entries:
            zf.writestr(f"{pkg_dir}/{rel}", data)
    with zipfile.ZipFile(out_zip) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt ZIP member: {bad}")
    return out_zip


def build_linux_targz(version: str, out_dir: Path) -> Path:
    pkg_dir = f"SkyrimToHD2-v{version}-linux"
    out_tgz = out_dir / f"{pkg_dir}.tar.gz"
    entries = collect_entries("linux", version)
    now = int(time.time())
    with tarfile.open(out_tgz, "w:gz", compresslevel=6) as tf:
        for rel, data, mode in entries:
            info = tarfile.TarInfo(name=f"{pkg_dir}/{rel}")
            info.size = len(data)
            info.mode = mode
            info.mtime = now
            tf.addfile(info, io.BytesIO(data))
    with tarfile.open(out_tgz, "r:gz") as tf:
        _ = tf.getnames()
    return out_tgz


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build clean Windows/Linux release archives for SkyrimToHD2.")
    parser.add_argument("--platform", choices=["windows", "linux", "all"], default="all")
    parser.add_argument("--version", default="", help="Override release version (defaults to pyproject.toml)")
    parser.add_argument("--out-dir", default="out/release", help="Output directory for release artifacts")
    args = parser.parse_args(argv)

    version = verify_version_consistency(args.version)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    built: list[Path] = []
    if args.platform in ("windows", "all"):
        zp = build_windows_zip(version, out_dir)
        built.append(zp)
    if args.platform in ("linux", "all"):
        tgz = build_linux_targz(version, out_dir)
        built.append(tgz)

    sums_lines: list[str] = []
    for path in built:
        digest = sha256_file(path)
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"[OK] {path} ({size_mb:.2f} MB)  SHA256: {digest}")
        sums_lines.append(f"{digest}  {path.name}")

    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    print(f"[OK] {sums_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

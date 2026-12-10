"""Tests for post-build package recompression (skyrim_to_hd2/pack.py)."""

from __future__ import annotations

import os
import tempfile
import unittest
import zipfile
from pathlib import Path

from skyrim_to_hd2.pack import (
    collect_zip_targets,
    compress_packages,
    recompress_zip_inplace,
    repack_zip_to_7z,
    resolve_7z_exe,
)


def _make_package(path: Path) -> dict[str, bytes]:
    """A tiny stand-in for an HD2 package: manifest + one highly compressible blob."""
    members = {
        "manifest.json": b'{"Version": 2, "Guid": "x", "Name": "Test", "Description": "d"}\n',
        "Addon/9ba626afa44a3aa3.patch_0.gpu_resources": (b"HD2GPU" * 40000),
        "Addon/9ba626afa44a3aa3.patch_0": b"\x00" * 512,
        "Addon/empty.stream": b"",
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return members


class PackCompressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_recompress_zip_inplace_preserves_members_and_shrinks(self) -> None:
        zpath = self.root / "pkg.zip"
        members = _make_package(zpath)
        before = zpath.stat().st_size

        entry = recompress_zip_inplace(zpath, level=9)

        self.assertEqual(entry["before"], before)
        self.assertLessEqual(entry["after"], before)
        self.assertFalse(zpath.with_name(zpath.name + ".recompressing").exists())
        with zipfile.ZipFile(zpath) as zf:
            self.assertEqual(sorted(zf.namelist()), sorted(members))
            for name, data in members.items():
                self.assertEqual(zf.read(name), data)
            # Empty member stays STORED so the archive keeps its original shape.
            stored = [i for i in zf.infolist() if i.filename.endswith("empty.stream")]
            self.assertEqual(stored[0].compress_type, zipfile.ZIP_STORED)

    def test_zip9_round_trip_is_byte_identical_for_content(self) -> None:
        zpath = self.root / "pkg2.zip"
        members = _make_package(zpath)
        recompress_zip_inplace(zpath, level=9)
        recompress_zip_inplace(zpath, level=9)
        with zipfile.ZipFile(zpath) as zf:
            for name, data in members.items():
                self.assertEqual(zf.read(name), data)

    def test_collect_zip_targets_dedupes_and_expands_dirs(self) -> None:
        sub = self.root / "nested"
        sub.mkdir()
        a = self.root / "a.zip"
        b = sub / "b.zip"
        _make_package(a)
        _make_package(b)
        (self.root / "notes.txt").write_text("x", encoding="utf-8")

        found = collect_zip_targets([self.root, a])
        self.assertEqual({p.name for p in found}, {"a.zip", "b.zip"})

    @unittest.skipIf(resolve_7z_exe() is None, "7z.exe not available")
    def test_repack_to_7z_keeps_root_layout_and_source_zip(self) -> None:
        zpath = self.root / "pkg3.zip"
        members = _make_package(zpath)
        zip_size = zpath.stat().st_size

        entry = repack_zip_to_7z(zpath)

        out = Path(entry["path"])
        self.assertTrue(out.is_file())
        self.assertTrue(out.name.endswith(".7z"))
        self.assertTrue(zpath.is_file(), "the source .zip must survive a .7z repack")
        self.assertEqual(entry["before"], zip_size)
        self.assertLess(entry["after"], entry["before"])
        # No leftover extraction workspace.
        self.assertFalse(zpath.with_name(zpath.name + ".7zsrc").exists())

        seven = resolve_7z_exe()
        import subprocess

        listed = subprocess.run(
            [str(seven), "l", "-ba", "-slt", str(out)], capture_output=True, text=True, check=True
        ).stdout
        names = {line.split("=", 1)[1].strip() for line in listed.splitlines() if line.startswith("Path = ")}
        for name in members:
            self.assertIn(name.replace("/", os.sep) if os.sep != "/" else name, names)

    @unittest.skipIf(resolve_7z_exe() is None, "7z.exe not available")
    def test_compress_packages_both_methods(self) -> None:
        zpath = self.root / "pkg4.zip"
        _make_package(zpath)
        results = compress_packages([zpath], method="both", level=9, min_size_bytes=0)
        methods = sorted(r["method"] for r in results)
        self.assertEqual(len(results), 2)
        self.assertTrue(any(m.startswith("zip-deflate") for m in methods))
        self.assertTrue(any(m.startswith("lzma2") for m in methods))
        self.assertIn("lzma2-mx5-d8m", methods, "default LZMA2 preset should be mx=5 + 8 MB dict")

    @unittest.skipIf(resolve_7z_exe() is None, "7z.exe not available")
    def test_small_packages_skip_the_7z_sibling(self) -> None:
        zpath = self.root / "tiny.zip"
        _make_package(zpath)
        results = compress_packages([zpath], method="lzma2", level=9, min_size_bytes=8 * 1024 * 1024)
        self.assertEqual(results, [])
        self.assertFalse(zpath.with_suffix(".7z").exists())


if __name__ == "__main__":
    unittest.main()

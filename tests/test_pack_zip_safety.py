"""Offline tests for zip-slip hardening in skyrim_to_hd2.pack._extract_zip."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from skyrim_to_hd2.pack import _extract_zip


def _write_zip(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)


@pytest.mark.parametrize(
    "member",
    [
        "../evil.txt",
        "/abs.txt",
        "C:/evil.txt",
        "a/../../evil.txt",
        "..\\evil.txt",
        "C:\\evil.txt",
    ],
)
def test_rejects_path_traversal_members(tmp_path: Path, member: str) -> None:
    zpath = tmp_path / "evil.zip"
    _write_zip(zpath, {member: b"pwned"})
    dest = tmp_path / "dest"

    with pytest.raises(ValueError) as excinfo:
        _extract_zip(zpath, dest)

    # On Windows zipfile normalizes '\\' to '/'; on POSIX it preserves '\\' verbatim.
    msg = str(excinfo.value)
    assert member.replace("\\", "/") in msg or repr(member) in msg or member in msg
    assert not (tmp_path / "evil.txt").exists()
    assert not (dest / "evil.txt").exists()
    if dest.exists():
        assert not list(dest.rglob("*.txt"))


def test_rejects_mixed_archive_without_writing_any_member(tmp_path: Path) -> None:
    zpath = tmp_path / "mixed.zip"
    _write_zip(zpath, {"safe.txt": b"ok", "a/../../evil.txt": b"pwned"})
    dest = tmp_path / "dest"

    with pytest.raises(ValueError):
        _extract_zip(zpath, dest)

    assert not (tmp_path / "evil.txt").exists()
    assert not (dest / "safe.txt").exists()


def test_normal_nested_zip_extracts(tmp_path: Path) -> None:
    zpath = tmp_path / "normal.zip"
    members = {
        "manifest.json": b'{"Version": 2}\n',
        "nested/": b"",
        "nested/deep/": b"",
        "nested/deep/file.txt": b"hello nested",
        "nested/deep/blob.bin": bytes(range(256)),
        "unicode/目录/文件.txt": "内容".encode("utf-8"),
    }
    _write_zip(zpath, members)
    dest = tmp_path / "dest"

    _extract_zip(zpath, dest)

    assert (dest / "manifest.json").read_bytes() == members["manifest.json"]
    assert (dest / "nested" / "deep").is_dir()
    assert (dest / "nested" / "deep" / "file.txt").read_bytes() == b"hello nested"
    assert (dest / "nested" / "deep" / "blob.bin").read_bytes() == bytes(range(256))
    assert (dest / "unicode" / "目录" / "文件.txt").read_bytes() == "内容".encode("utf-8")

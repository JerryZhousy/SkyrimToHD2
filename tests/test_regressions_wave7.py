"""Wave-7 offline regression tests for pure-Python core defects."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from skyrim_to_hd2 import pack


@pytest.mark.parametrize(
    "member",
    [
        "a/../b.txt",
        ".. /evil.txt",
        ".../evil.txt",
    ],
)
def test_wave7_safe_zip_target_rejects_dotdot_segments_even_when_contained(
    tmp_path: Path, member: str
) -> None:
    dest = tmp_path / "dest"
    dest.mkdir()
    with pytest.raises(ValueError, match="contains '\\.\\.'"):
        pack._safe_zip_target(dest.resolve(), member)


def test_wave7_extract_zip_rejects_dotdot_member_without_writing(tmp_path: Path) -> None:
    zpath = tmp_path / "evil.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("safe.txt", b"ok")
        zf.writestr("a/../b.txt", b"pwned")
    dest = tmp_path / "dest"

    with pytest.raises(ValueError):
        pack._extract_zip(zpath, dest)

    assert not (dest / "safe.txt").exists()
    assert not (dest / "b.txt").exists()
    assert not (dest / "a" / "b.txt").exists()

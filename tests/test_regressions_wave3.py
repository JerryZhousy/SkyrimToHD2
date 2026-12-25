"""Wave-3 offline regression tests for pure-Python core defects."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skyrim_to_hd2 import mo2
from skyrim_to_hd2.config import ProjectConfig
from skyrim_to_hd2.material_advisor import apply_material_recommendations_to_config
from skyrim_to_hd2.material_presets import (
    SLSF2_SOFT_LIGHTING,
    evaluate_shape_material_recommendations,
    infer_material_preset,
)


def _isolated_config() -> ProjectConfig:
    cfg = ProjectConfig()
    cfg.paths.mo2_root = ""
    cfg.paths.erin_mod = ""
    cfg.paths.body_3ba_mod = ""
    cfg.paths.xpmsse_mod = ""
    cfg.paths.skyrim_data = ""
    cfg.outfit.mod_dir = ""
    cfg.head.chargen_nif = ""
    return cfg


def test_evaluate_preserves_zero_glossiness_and_specular_strength() -> None:
    record = {
        "shape_name": "Part_C",
        "flags2": SLSF2_SOFT_LIGHTING,
        "glossiness": 0.0,
        "specular_strength": 0.0,
    }
    direct = infer_material_preset(
        shape_name="Part_C",
        flags2=SLSF2_SOFT_LIGHTING,
        glossiness=0.0,
        specular_strength=0.0,
    )
    assert direct is not None
    assert direct.name == "velvet"

    report = evaluate_shape_material_recommendations([record], auto_presets=True)
    row = report["shapes"][0]
    assert row["recommended_preset"] == "velvet"
    assert row["source"] == "auto"


@pytest.mark.parametrize("write_mode", ["profile", "presets"])
def test_apply_material_recommendations_clears_stale_zero_prereq_flag(
    tmp_path: Path, write_mode: str
) -> None:
    cfg_p = tmp_path / "local_mod.json"
    cfg_p.write_text(
        json.dumps(
            {
                "name": "my_evilfall",
                "materials": {"zero_prereq_presets": True},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    report = evaluate_shape_material_recommendations(
        [{"shape_name": "EFR_Jacket.j", "source_nif": "EvilFall Re Jacket B_1.nif"}],
        profile_name="evilfall_re_cyber",
    )
    assert report["profile"] == "evilfall_re_cyber"
    assert report["zero_prereq"] is False

    apply_material_recommendations_to_config(cfg_p, report, write_mode=write_mode)
    loaded = ProjectConfig.load(cfg_p)
    if write_mode == "profile":
        assert loaded.materials.material_profile == "evilfall_re_cyber"
    else:
        assert loaded.materials.material_presets["EFR_Jacket.j"] == "latex"
    assert loaded.materials.zero_prereq_presets is False


def test_empty_mo2_root_does_not_scan_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ow_textures = tmp_path / "overwrite" / "textures"
    ow_textures.mkdir(parents=True)
    (ow_textures / "leak.dds").write_bytes(b"DDS ")

    cwd_mod = tmp_path / "mods" / "CwdOutfit"
    (cwd_mod / "meshes").mkdir(parents=True)
    (cwd_mod / "meshes" / "leak.nif").write_bytes(b"n")
    osp_dir = cwd_mod / "CalienteTools" / "BodySlide" / "SliderSets"
    osp_dir.mkdir(parents=True)
    (osp_dir / "cwd.osp").write_text("<SliderSets/>", encoding="utf-8")

    preset_dir = tmp_path / "overwrite" / "SKSE" / "Plugins" / "CharGen" / "Presets"
    preset_dir.mkdir(parents=True)
    (preset_dir / "cwd_leak.jslot").write_text("{}", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    cfg = _isolated_config()

    vfs = mo2.Mo2Vfs(cfg)
    assert vfs.search_roots == []
    assert vfs.resolve(r"textures\leak.dds") is None
    assert mo2.discover_outfit_mods(cfg) == []
    jslots = mo2.discover_jslot_presets(cfg)
    assert all(j["filename"] != "cwd_leak.jslot" for j in jslots)


def test_dds_basename_cache_keeps_eye_priority_results_separate(tmp_path: Path) -> None:
    mod_outfit = tmp_path / "mods" / "OutfitMod"
    mod_eye = tmp_path / "mods" / "EyesFix"
    (mod_outfit / "textures" / "shared").mkdir(parents=True)
    (mod_eye / "textures" / "eyes").mkdir(parents=True)
    outfit_tex = mod_outfit / "textures" / "shared" / "foo.dds"
    eye_tex = mod_eye / "textures" / "eyes" / "foo.dds"
    outfit_tex.write_bytes(b"OUTFIT")
    eye_tex.write_bytes(b"EYES")

    cfg = _isolated_config()
    cfg.paths.mo2_root = str(tmp_path)
    cfg.outfit.mod_dir = str(mod_outfit)
    profile = tmp_path / "profiles" / "Default"
    profile.mkdir(parents=True)
    (profile / "modlist.txt").write_text("+EyesFix\n+OutfitMod\n", encoding="utf-8")

    vfs = mo2.Mo2Vfs(cfg)
    first = vfs.resolve(r"textures\moved\foo.dds")
    assert first is not None
    assert first.read_bytes() == b"OUTFIT"

    second = vfs.resolve(r"textures\moved\eyes\foo.dds")
    assert second is not None
    assert second.read_bytes() == b"EYES"


def test_explicit_include_nifs_still_honors_exclude_nifs(tmp_path: Path) -> None:
    mod = tmp_path / "Outfit"
    (mod / "meshes").mkdir(parents=True)
    keep = mod / "meshes" / "Keep_1.nif"
    drop = mod / "meshes" / "Drop_1.nif"
    keep.write_bytes(b"n")
    drop.write_bytes(b"n")

    cfg = _isolated_config()
    cfg.outfit.mod_dir = str(mod)
    cfg.outfit.include_nifs = [str(keep), str(drop)]
    cfg.outfit.exclude_nifs = ["Drop"]

    parts = mo2.Mo2Vfs(cfg).discover_outfit_nifs()
    assert [p.path.name for p in parts] == ["Keep_1.nif"]

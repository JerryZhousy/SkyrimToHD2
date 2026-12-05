"""`hd2free_*.difference.ini` free-part toggle manifests (IAS `declared_assembly.py` FREE mode).

IAS exposes in-game detach/toggle switches for independent-rig packages through a *difference
manifest*. The format is validated by IAS's own `declared_assembly.compile()` (shipped inside
`ExternalRuntime/Generator.zip`), which enforces three invariants we must satisfy:

1. every `free_route` row is `part,option,source,base,target` (exactly five fields);
2. `base` must be the *published* Unit currently mapped to `source` in the sibling
   `owned_*.isolation.ini` (`routes.get(base) != source` -> "Free option source differs from isolation");
3. `target` must either be a rig profile declared by a `free_rig_profile` row, or a deterministic
   SDK point identity (`blake2b("HD2ArmorPoint1\\0<project>\\0<archive>\\0<dec source>")`, 8 bytes,
   little-endian) that carries no rig - which is exactly how a part is made invisible.

We therefore emit the *point* flavour: the "on" option routes a Unit to its own published rig
(no-op), the "off" option routes the same Unit to its SDK point id, so the engine cannot bind a
rig and skips rendering it. No extra `.rigbin` profile is required.

Reference samples (read-only ground truth) live in
`HD2ArmorSystem/HD2IntegratedArmorSystem/Runtime/<id>/armor/rig/hd2free_*.difference.ini` and in
`HD2ModManager/mods/milltina kaihua替换tg-8 物理加差分/*.hd2irpack.zip`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib

from .ias_exporter import _ias_sdk_point_unit_id

FREE_MANIFEST_VERSION = 6
FREE_DIFFERENCE_LOGIC = "free_parts"

# Slot names IAS accepts inside `free_part` rows (subset of the equipment slot vocabulary).
VALID_FREE_SLOTS = {
    "Head",
    "Torso",
    "Torso_Armor",
    "Hips",
    "LeftArm",
    "RightArm",
    "LeftLeg",
    "RightLeg",
}

_ON_INDEX = 0
_OFF_INDEX = 1


@dataclass
class FreePartRoute:
    """One published Unit taking part in a toggle (source = vanilla Unit, base = published Unit)."""

    source_hex: str
    base_hex: str


@dataclass
class FreePart:
    """A single in-game toggle covering one or more published Units of the same slot."""

    part_id: str
    display_name: str
    slot: str
    on_option_id: str
    off_option_id: str
    routes: list[FreePartRoute] = field(default_factory=list)


def _free_token_id(prefix: str, *parts: str) -> str:
    """Deterministic 6-byte (12 hex) token, matching the `fp_`/`fo_` shape used by IAS manifests."""
    seed = "\0".join((prefix,) + tuple(parts))
    return f"{prefix}_{hashlib.blake2s(seed.encode('utf-8'), digest_size=6).hexdigest()}"


def free_manifest_id(project_id: str, archive_hex: str, domain: str) -> str:
    """Deterministic `hd2free_<16hex>` manifest id (stable across rebuilds of the same build)."""
    seed = f"hd2free|{project_id}|{archive_hex.lower()}|{domain}"
    return f"hd2free_{hashlib.blake2s(seed.encode('utf-8'), digest_size=8).hexdigest()}"


def plan_free_parts(
    toggleable_tokens: list[str],
    published_units: dict[str, tuple[str, str]],
    labels_by_source: dict[str, str] | None = None,
) -> list[FreePart]:
    """Group published Units into toggles by matching `outfit.toggleable_parts` tokens.

    `published_units` maps vanilla source Unit hex -> `(published hex, slot)`. A Unit joins a
    toggle when its role label (route B outfit part role) or its slot name (route A) contains the
    token.

    IAS keys `free_part` rows by slot and requires every option to restate every route with a
    *distinct* target, so a slot can carry exactly one switch with two states. Tokens that land on
    the same slot are therefore merged into a single switch (their Units toggle together); tokens
    on different slots stay independent.
    """
    tokens = [t.strip().lower() for t in toggleable_tokens if t and t.strip()]
    if not tokens:
        return []

    labels = {k.lower(): (v or "") for k, v in (labels_by_source or {}).items()}
    by_slot: dict[str, dict[str, str]] = {}
    slot_tokens: dict[str, list[str]] = {}

    for src_hex, (pub_hex, slot) in sorted(published_units.items()):
        clean_slot = slot if slot in VALID_FREE_SLOTS else "Torso"
        haystack = f"{labels.get(src_hex.lower(), '')} {slot}".lower()
        for token in tokens:
            if token in haystack:
                by_slot.setdefault(clean_slot, {})[src_hex.lower()] = pub_hex.lower()
                names = slot_tokens.setdefault(clean_slot, [])
                if token not in names:
                    names.append(token)
                break

    parts: list[FreePart] = []
    for slot, route_map in sorted(by_slot.items()):
        names = slot_tokens.get(slot) or [slot.lower()]
        display = "+".join(names)
        routes = [
            FreePartRoute(source_hex=src, base_hex=pub)
            for src, pub in sorted(route_map.items())
        ]
        parts.append(
            FreePart(
                part_id=_free_token_id("fp", display, slot),
                display_name=display,
                slot=slot,
                on_option_id=_free_token_id("fo", display, slot, "on"),
                off_option_id=_free_token_id("fo", display, slot, "off"),
                routes=routes,
            )
        )
    return parts


def build_difference_manifest(
    project_id: str,
    archive_hex: str,
    equip_hex: str,
    domain: str,
    parts: list[FreePart],
) -> str | None:
    """Render the `hd2free_*.difference.ini` body, or None when there is nothing to toggle."""
    if not parts:
        return None

    archive_hex = archive_hex.lower()
    equip_hex = equip_hex.lower()
    manifest_id = free_manifest_id(project_id, archive_hex, domain)

    lines = [
        f"manifest_version={FREE_MANIFEST_VERSION}",
        f"manifest_id={manifest_id}",
        f"difference_logic={FREE_DIFFERENCE_LOGIC}",
        f"domain={domain}",
        f"archive=0x{archive_hex.upper()}",
        f"equipment=0x{equip_hex.upper()}",
        "",
    ]

    for part in parts:
        lines.append(f"free_part={part.part_id},{part.slot},{part.on_option_id}")
        lines.append(f"free_part_display_name={part.part_id},{part.display_name}")

        # Option 0 ("on"): route every Unit to its own published rig -> no visual change.
        lines.append(f"free_option={part.part_id},{part.on_option_id},{_ON_INDEX}")
        lines.append(f"free_option_display_name={part.part_id},{part.on_option_id},开启")
        for route in part.routes:
            base = route.base_hex.upper()
            lines.append(
                f"free_route={part.part_id},{part.on_option_id},"
                f"0x{route.source_hex.upper()},0x{base},0x{base}"
            )

        # Option 1 ("off"): route every Unit to its rig-less SDK point id -> the Unit disappears.
        lines.append(f"free_option={part.part_id},{part.off_option_id},{_OFF_INDEX}")
        lines.append(f"free_option_display_name={part.part_id},{part.off_option_id},关闭")
        for route in part.routes:
            point_hex = f"{_ias_sdk_point_unit_id(project_id, archive_hex, route.source_hex):016x}"
            lines.append(
                f"free_route={part.part_id},{part.off_option_id},"
                f"0x{route.source_hex.upper()},0x{route.base_hex.upper()},0x{point_hex.upper()}"
            )
        lines.append("")

    return "\n".join(lines)


def difference_manifest_path(manifest_id: str) -> str:
    """IRPack-relative path of the difference manifest."""
    return f"HD2IndependentRig/{manifest_id}.difference.ini"

"""Hidden body triangle culling & neck-seam alignment utilities."""

from __future__ import annotations

import copy
import math
from typing import Callable

import numpy as np
from scipy.spatial import cKDTree

from .nif_reader import NifShape

try:
    import igl as _igl  # type: ignore
except ImportError:
    _igl = None


# BSDismember slot 33 = SBP_33_HANDS (same slot the outfit's own gloves occupy).
SBP_HANDS = 33


def is_hand_skin_shape(shape: NifShape) -> bool:
    """Identify a bare hand skin mesh embedded in an outfit NIF.

    Glove NIFs routinely ship the character's own hands (`FemaleHands_1.dds`, skin shader,
    `SBP_33_HANDS`) because Skyrim needs them to fill the finger openings at runtime. Both the
    native route (Skyrim `femalehands.nif`) and the `hd2_mod` route (the extracted HD2 character
    body) already supply hands, so exporting the outfit copy lays a second, differently shaped
    hand on top of the first — inside a translucent latex glove it reads as two hands fighting
    for the same fingers. Must be classified as embedded body skin, not cloth.

    Only a *skin* shader counts: gloves themselves also sit on slot 33 but use
    `BSLightingShaderProperty` type 1 (envmap) / 2 (glow), so they stay untouched.
    """
    if shape.shader.shader_type != 5:
        return False
    low_tex = shape.shader.diffuse_path.lower()
    low_name = shape.name.strip().lower()
    if "femalehands" in low_tex:
        return True
    if SBP_HANDS in shape.body_partitions:
        return True
    return low_name in ("hand", "hands") or low_name.startswith(("hand.", "hands."))


def is_body_skin_shape(shape: NifShape) -> bool:
    """Heuristically identify embedded 3BA/CBBE/Erin skin body shapes inside an outfit NIF."""
    low_name = shape.name.lower()
    low_tex = shape.shader.diffuse_path.lower()
    if any(k in low_name for k in ("vagina", "anus", "clit", "pussy")):
        return True
    if is_hand_skin_shape(shape):
        return True
    if shape.shader.shader_type == 5 and (
        "femalebody" in low_tex or "3ba" in low_name or "cbbe" in low_name or "softbody" in low_name or "erin" in low_name
    ):
        return True
    return False


def is_smp_mover_shape(shape: NifShape) -> bool:
    """Identify HDT-SMP collision proxies (`.mover` shapes).

    Skyrim SMP outfits ship a duplicate of every physics-driven accessory (`*_rt`/`*_tp` chains,
    `*BreastToy*`, plugs, straps) as a `<name>.mover` shape bound to plugin-only custom bones.
    HDT-SMP hides them at runtime and only uses them as collision bodies, so they must never be
    exported: their bone palette is unresolvable for the HD2 rig, which re-poses them rigidly onto
    `chest`/`hips` and leaves a second, wrongly angled copy z-fighting inside the real mesh.
    """
    return shape.name.strip().lower().endswith(".mover")


def is_eye_overlay_or_helper_head_shape(shape: NifShape) -> bool:
    """Identify transparent cornea/wet eye-env shells, runtime-hidden Erin emotion icons/overlays,
    or duplicate KS Hairdos highlight layers that cause white/black opaque artifacts in Helldivers 2.
    """
    low_name = shape.name.lower()
    low_tex = shape.shader.diffuse_path.lower()
    # Cornea / wet eye reflection shells & Erin hidden emotion icons / cel-outline nose helper
    if any(
        k in low_name
        for k in (
            "cornea",
            "wet",
            "eyeenv",
            "eyeshine",
            "eyelash_shadow",
            "tear",
            "lacrimal",
            "emoeye",
            "erinicon",
            "elinicon",
            "animenose",
            "virtualbody",
            "virtualhead",
            "virtualground",
        )
    ):
        return True
    if any(k in low_tex for k in ("eyeenvmask", "cubemap", "\\icon\\", "/icon/", "animenose\\nose_d", "animenose/nose_d")):
        return True
    # KS Hairdos duplicate _HL / _FHL / _HL1 additive highlight layer
    if low_name.endswith("_hl") or low_name.endswith("_fhl") or "_hl" in low_name or "_fhl" in low_name:
        return True
    return False


def align_head_to_body_neck(
    head_shapes: list[NifShape],
    body_shapes: list[NifShape],
) -> np.ndarray:
    """Align & smoothly weld the head's 360-degree sloped bottom neck boundary ring onto the body's
    top neck ring, and blend vertex normals across the seam to eliminate visible gaps and neck creases.
    """
    if not head_shapes or not body_shapes:
        return np.zeros(3, dtype=np.float64)

    face_shapes = [
        s for s in head_shapes
        if (s.shader.shader_type in (4, 5) or "head" in s.name.lower())
        and "hair" not in s.name.lower()
        and "brow" not in s.name.lower()
        and "eye" not in s.name.lower()
        and len(s.vertices) > 500
    ]
    if not face_shapes:
        return np.zeros(3, dtype=np.float64)
    face_s = max(face_shapes, key=lambda s: len(s.vertices))
    face_v = face_s.vertices

    main_body_shapes = [s for s in body_shapes if len(s.vertices) > 500]
    if not main_body_shapes:
        return np.zeros(3, dtype=np.float64)
    body_s = max(main_body_shapes, key=lambda s: float(s.vertices[:, 2].max()))
    body_v = body_s.vertices

    def _boundary_verts(shape: NifShape) -> np.ndarray:
        t = shape.triangles
        if len(t) == 0:
            return np.zeros(len(shape.vertices), dtype=bool)
        edges = np.vstack([
            np.sort(t[:, [0, 1]], axis=1),
            np.sort(t[:, [1, 2]], axis=1),
            np.sort(t[:, [2, 0]], axis=1),
        ])
        uniq, counts = np.unique(edges, axis=0, return_counts=True)
        b_edges = uniq[counts == 1]
        mask = np.zeros(len(shape.vertices), dtype=bool)
        if len(b_edges) > 0:
            mask[b_edges[:, 0]] = True
            mask[b_edges[:, 1]] = True
        return mask

    # Skyrim neck seam loops slope ~4.5 units from front throat (z ~ 109.9) up to back nape (z ~ 114.8).
    # Mouth/eye open boundaries start above z ~ 116.8, and arm wrist boundaries are below z ~ 85.
    head_zmin = float(face_v[:, 2].min())
    body_zmax = float(body_v[:, 2].max())
    b_bnd = _boundary_verts(body_s) & (body_v[:, 2] >= body_zmax - 4.8) & (np.abs(body_v[:, 0]) < 6.5)
    h_bnd = _boundary_verts(face_s) & (face_v[:, 2] <= head_zmin + 5.2) & (np.abs(face_v[:, 0]) < 6.5)
    if int(b_bnd.sum()) < 8 or int(h_bnd.sum()) < 8:
        return np.zeros(3, dtype=np.float64)

    b_idx = np.flatnonzero(b_bnd)
    h_idx = np.flatnonzero(h_bnd)
    b_ring_pos = body_v[b_idx]
    h_ring_pos = face_v[h_idx]

    # 1. Coarse translation alignment only if the 3D seam rings are genuinely offset as a whole
    b_tree_init = cKDTree(b_ring_pos)
    init_dists, init_nn = b_tree_init.query(h_ring_pos, k=1)
    applied_delta = np.zeros(3, dtype=np.float64)
    mean_offset = (b_ring_pos[init_nn] - h_ring_pos).mean(axis=0)
    mean_offset[0] = 0.0
    offset_norm = float(np.linalg.norm(mean_offset))
    if 0.60 <= offset_norm <= 4.5 and float(np.median(init_dists)) > 0.60:
        for s in head_shapes:
            s.vertices = s.vertices + mean_offset[None, :]
        applied_delta = mean_offset
        face_v = face_s.vertices
        head_zmin = float(face_v[:, 2].min())
        h_ring_pos = face_v[h_idx]

    b_ring_nrm = body_s.normals[b_idx]
    b_tree = cKDTree(b_ring_pos)
    dists, nn = b_tree.query(h_ring_pos, k=1)
    if float(np.median(dists)) > 2.5:
        return applied_delta

    h_ring_delta = b_ring_pos[nn] - h_ring_pos  # exact snap displacement at seam edge

    # 2. Smoothly propagate seam displacement up the lower neck (within 3.2 units of the sloped seam!)
    blend_dist = 3.2
    h_tree = cKDTree(h_ring_pos)
    neck_cand = np.flatnonzero((face_v[:, 2] <= head_zmin + 7.5) & (np.abs(face_v[:, 0]) < 6.8))
    if len(neck_cand) > 0:
        k_nb = min(4, len(h_ring_pos))
        d_k, i_k = h_tree.query(face_v[neck_cand], k=k_nb)
        if k_nb == 1:
            d_k = d_k[:, None]
            i_k = i_k[:, None]
        d_min = d_k[:, 0]
        in_band = d_min <= blend_dist
        if np.any(in_band):
            sub_v = neck_cand[in_band]
            sub_dk = d_k[in_band]
            sub_ik = i_k[in_band]
            w_idw = 1.0 / np.maximum(sub_dk, 1e-4) ** 2
            w_idw /= w_idw.sum(axis=1, keepdims=True)
            interp_delta = np.einsum("nk,nkd->nd", w_idw, h_ring_delta[sub_ik])
            t_d = np.clip((sub_dk[:, 0] - 0.10) / max(blend_dist - 0.10, 0.5), 0.0, 1.0)
            falloff = 1.0 - (t_d * t_d * (3.0 - 2.0 * t_d))
            face_s.vertices[sub_v] = face_v[sub_v] + interp_delta * falloff[:, None]

    # Exact snap on the boundary ring itself + average vertex normals across the seam to remove crease!
    face_s.vertices[h_idx] = b_ring_pos[nn]
    avg_n = face_s.normals[h_idx] + b_ring_nrm[nn]
    avg_len = np.linalg.norm(avg_n, axis=1, keepdims=True)
    avg_n = np.where(avg_len > 1e-6, avg_n / np.maximum(avg_len, 1e-6), b_ring_nrm[nn])
    face_s.normals[h_idx] = avg_n
    body_s.normals[b_idx[nn]] = avg_n

    return applied_delta


def cull_hidden_body_triangles(
    body_shape: NifShape,
    outfit_shapes: list[NifShape],
    margin: float = 0.15,
) -> tuple[NifShape, int]:
    """Conservatively remove body skin triangles tightly covered underneath 100% opaque clothing.
    Never uses cutout (alpha_test) or sheer (alpha_blend) garments as occluders.
    """
    cloth_pts_list = []
    cloth_norms_list = []
    cloth_v_list = []
    cloth_f_list = []
    cloth_tri_n_list = []
    v_off = 0
    for s in outfit_shapes:
        if is_body_skin_shape(s):
            continue
        # NEVER cull skin underneath lace/cutout/sheer/fingerless garments!
        if s.shader.has_alpha_blend or s.shader.has_alpha_test:
            continue
        if len(s.triangles) == 0:
            continue
        v = s.vertices
        t = s.triangles
        tri_c = (v[t[:, 0]] + v[t[:, 1]] + v[t[:, 2]]) / 3.0
        tri_n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        nl = np.linalg.norm(tri_n, axis=1, keepdims=True)
        tri_n = np.where(nl > 1e-9, tri_n / np.maximum(nl, 1e-9), 0.0)
        cloth_v_list.append(v)
        cloth_f_list.append(t.astype(np.int64) + v_off)
        cloth_tri_n_list.append(tri_n)
        v_off += len(v)
        cloth_pts_list.append(tri_c)
        cloth_norms_list.append(tri_n)
        cloth_pts_list.append(v)
        cloth_norms_list.append(s.normals)

    if not cloth_pts_list or len(body_shape.triangles) == 0:
        return body_shape, 0

    bv = body_shape.vertices
    bt = body_shape.triangles
    covered = np.zeros(len(bv), dtype=bool)
    z_max = float(bv[:, 2].max())
    not_neck = bv[:, 2] < (z_max - 3.5)

    if _igl is not None and cloth_v_list:
        cloth_v = np.ascontiguousarray(np.vstack(cloth_v_list), dtype=np.float64)
        cloth_f = np.ascontiguousarray(np.vstack(cloth_f_list), dtype=np.int64)
        cloth_tri_n = np.vstack(cloth_tri_n_list)
        sqr_d, hit_f, hit_c = _igl.point_mesh_squared_distance(
            np.ascontiguousarray(bv, dtype=np.float64),
            cloth_v,
            cloth_f,
        )
        valid = (sqr_d <= (0.75 * 0.75)) & (hit_f >= 0) & (hit_f < len(cloth_tri_n)) & not_neck
        if np.any(valid):
            vi = np.flatnonzero(valid)
            vec = hit_c[vi] - bv[vi]
            bn = body_shape.normals[vi]
            cn = cloth_tri_n[hit_f[vi]]
            outward = np.sum(vec * bn, axis=1)
            same_side = np.sum(bn * cn, axis=1)
            covered[vi] = (outward > -margin) & (same_side > 0.35)
    else:
        cloth_pts = np.vstack(cloth_pts_list)
        cloth_norms = np.vstack(cloth_norms_list)
        tree = cKDTree(cloth_pts)

        dists, idxs = tree.query(bv, k=1, distance_upper_bound=0.75)
        valid = np.isfinite(dists) & (idxs < len(cloth_pts)) & not_neck
        if np.any(valid):
            vi = np.flatnonzero(valid)
            ci = idxs[vi]
            vec = cloth_pts[ci] - bv[vi]
            bn = body_shape.normals[vi]
            cn = cloth_norms[ci]
            outward = np.sum(vec * bn, axis=1)
            same_side = np.sum(bn * cn, axis=1)
            covered[vi] = (outward > -margin) & (same_side > 0.35)

    tri_covered = covered[bt[:, 0]] & covered[bt[:, 1]] & covered[bt[:, 2]]
    removed = int(tri_covered.sum())
    if removed == 0:
        return body_shape, 0

    kept_tris = bt[~tri_covered]
    body_shape.triangles = kept_tris
    return body_shape, removed


def deduplicate_coplanar_overlays_and_glass_sheaths(
    shapes: list[NifShape],
) -> tuple[list[NifShape], list[str]]:
    """Remove coplanar multi-pass Skyrim glow/alpha overlay shells (preventing severe Z-fighting
    flicker in HD2) and concentric semi-transparent glass sheaths tightly wrapping opaque emissive
    tubes (which HD2 `alphaclip` would turn solid opaque and obscure the glowing inner core).

    Before discarding a coplanar glow/decal overlay, its texture & emissive parameters are merged
    into the underlying base shape's `shader.emissive_overlays` so emissive accents and decals are
    baked cleanly into the base HD2 `advanced` material without duplicate geometry.
    """
    if len(shapes) <= 1:
        return shapes, []

    logs: list[str] = []

    def _is_uniform_emissive_core(s: NifShape) -> bool:
        sh = s.shader
        return (
            not sh.has_alpha_blend
            and not sh.has_alpha_test
            and sh.emissive_mult > 0.25
            and max(sh.emissive_color) > 0.15
            and not sh.glow_or_sk_path
        )

    def _tier(s: NifShape) -> int:
        sh = s.shader
        if not sh.has_alpha_blend and not sh.has_alpha_test and sh.shader_type != 2:
            return 0  # Opaque base (e.g. .m, .l)
        if sh.shader_type != 2 and (sh.has_alpha_blend or sh.has_alpha_test):
            return 1  # Translucent / alpha-tested base (e.g. .t, .j)
        return 2  # Glow / additive overlay pass (shader_type == 2, e.g. .mg, .lg, .tg, .g)

    def _uv_wrap_dist(uv_a: np.ndarray, uv_b: np.ndarray) -> np.ndarray:
        d = np.abs(np.mod(uv_a, 1.0) - np.mod(uv_b, 1.0))
        d = np.minimum(d, 1.0 - d)
        return np.linalg.norm(d, axis=-1)

    def _attach_overlay(base: NifShape, ov: NifShape) -> None:
        if _is_uniform_emissive_core(base):
            # Base shape already glows uniformly across 100% of its surface; don't let noise/gradient
            # overlay passes break its uniform neon glow!
            return
        bsh = base.shader
        osh = ov.shader
        is_glow_pass = osh.shader_type == 2 or (osh.emissive_mult > 0.25 and max(osh.emissive_color) > 0.15)
        is_decal_pass = osh.has_alpha_test and (osh.diffuse_path.lower() != bsh.diffuse_path.lower())
        if not (is_glow_pass or is_decal_pass):
            return
        if not osh.diffuse_path and not osh.glow_or_sk_path:
            return
        # Deduplicate identical overlay textures already attached
        rec = {
            "name": ov.name,
            "diffuse_path": osh.diffuse_path,
            "glow_path": osh.glow_or_sk_path,
            "emissive_color": tuple(float(c) for c in osh.emissive_color),
            "emissive_mult": float(osh.emissive_mult),
            "is_glow_pass": bool(is_glow_pass),
            "has_alpha_test": bool(osh.has_alpha_test),
        }
        sig = (rec["diffuse_path"].lower(), rec["glow_path"].lower())
        if not any((x["diffuse_path"].lower(), x["glow_path"].lower()) == sig for x in bsh.emissive_overlays):
            bsh.emissive_overlays.append(rec)

    # ── Step A: Coplanar duplicate overlay deduplication & emissive/decal merge ──
    # Process lower tiers (opaque/base) first so overlays always resolve against their real base!
    indexed = list(enumerate(shapes))
    indexed.sort(key=lambda item: (_tier(item[1]), item[0]))

    kept_idx_set: set[int] = set()
    kept_order: list[int] = []
    base_trees: dict[int, cKDTree] = {}
    dropped_coplanar: dict[int, str] = {}
    decal_layer_by_base: dict[int, int] = {}

    for orig_i, sh_cur in indexed:
        cur_t = _tier(sh_cur)
        sh = sh_cur.shader
        is_candidate_overlay = (sh.has_alpha_blend or sh.has_alpha_test) and len(sh_cur.vertices) > 0
        if not is_candidate_overlay:
            kept_idx_set.add(orig_i)
            kept_order.append(orig_i)
            continue

        matched_bases: list[NifShape] = []
        is_coplanar_dup = False
        v_cur = sh_cur.vertices
        n_v = len(v_cur)
        n_f = len(sh_cur.triangles)

        # Fast exact-count coplanar check against kept shapes of <= tier
        keep_cutout_decal_base: int | None = None
        for ki in kept_order:
            base = shapes[ki]
            if _tier(base) > cur_t:
                continue
            if len(base.vertices) == n_v and len(base.triangles) == n_f:
                diff = np.linalg.norm(base.vertices - v_cur, axis=1)
                if float(np.median(diff)) < 0.15:
                    # Preserve crisp alpha-test cutout decals (e.g. printed text/logos on translucent PVC
                    # jackets like `EFR_Jacket.j2` / `g2` over `EFR_Jacket.j`) because HD2's true `translucent`
                    # shader has no albedo texture slot; stagger normal offsets (+0.8/+1.2 mm) to avoid Z-fighting!
                    if (
                        sh.has_alpha_test
                        and not sh.has_alpha_blend
                        and base.shader.has_alpha_blend
                        and not base.shader.has_alpha_test
                    ):
                        keep_cutout_decal_base = ki
                        break
                    is_coplanar_dup = True
                    # Attach overlay texture only when UV layouts actually match (prevent cross-atlas bleed)
                    uv_ok = (
                        len(base.uvs) != n_v
                        or len(sh_cur.uvs) != n_v
                        or float(np.median(_uv_wrap_dist(base.uvs, sh_cur.uvs))) < 0.05
                    )
                    if uv_ok:
                        matched_bases.append(base)
                    break

        if keep_cutout_decal_base is not None:
            layer_idx = decal_layer_by_base.get(keep_cutout_decal_base, 0)
            decal_layer_by_base[keep_cutout_decal_base] = layer_idx + 1
            if sh_cur.normals is not None and len(sh_cur.normals) == n_v:
                nrm_l = np.linalg.norm(sh_cur.normals, axis=1, keepdims=True)
                nrm_u = np.where(nrm_l > 1e-6, sh_cur.normals / np.maximum(nrm_l, 1e-6), 0.0)
                offset_sky = 0.055 + 0.030 * layer_idx  # +0.8 mm, +1.2 mm, +1.6 mm in HD2 meters
                sh_cur.vertices = (sh_cur.vertices + nrm_u * offset_sky).astype(np.float32)
            kept_idx_set.add(orig_i)
            kept_order.append(orig_i)
            continue

        # Multi-base union coplanar check (e.g. `EFR_MainSuit.tg` spanning `.t` + `Tube.t`)
        if not is_coplanar_dup and kept_order:
            cand_bases = [ki for ki in kept_order if _tier(shapes[ki]) < cur_t or (cur_t == 1 and _tier(shapes[ki]) == 0)]
            if cand_bases:
                union_pts = np.vstack([shapes[ki].vertices for ki in cand_bases])
                union_tree = cKDTree(union_pts)
                d_u, _ = union_tree.query(v_cur, k=1)
                if float((d_u < 0.15).mean()) >= 0.90:
                    is_coplanar_dup = True
                    for ki in cand_bases:
                        base = shapes[ki]
                        if ki not in base_trees:
                            base_trees[ki] = cKDTree(base.vertices)
                        d_b, idx_b = base_trees[ki].query(v_cur, k=1)
                        near = d_b < 0.15
                        if float(near.mean()) >= 0.12:
                            # Only attach overlay to bases that share the same UV atlas on coplanar vertices!
                            if len(base.uvs) == len(base.vertices) and len(sh_cur.uvs) == n_v:
                                uv_d = _uv_wrap_dist(sh_cur.uvs[near], base.uvs[idx_b[near]])
                                if float((uv_d < 0.05).mean()) >= 0.60:
                                    matched_bases.append(base)
                            else:
                                matched_bases.append(base)

        if is_coplanar_dup:
            for mb in matched_bases:
                _attach_overlay(mb, sh_cur)
            dropped_coplanar[orig_i] = ",".join(mb.name for mb in matched_bases) if matched_bases else "coplanar"
        else:
            kept_idx_set.add(orig_i)
            kept_order.append(orig_i)

    # Restore original NIF shape order for kept shapes
    step_a_kept = [shapes[i] for i in range(len(shapes)) if i in kept_idx_set]
    if dropped_coplanar:
        logs.append(
            f"Merged & dropped {len(dropped_coplanar)} coplanar overlay shell(s) to eliminate Z-fighting: "
            + ", ".join(shapes[i].name for i in sorted(dropped_coplanar))
        )

    # ── Step B: Drop concentric semi-transparent glass sheaths tightly wrapping opaque emissive cores ──
    emissive_cores = [s for s in step_a_kept if _is_uniform_emissive_core(s) and len(s.vertices) > 0]
    if not emissive_cores:
        return step_a_kept, logs

    core_tree = cKDTree(np.vstack([c.vertices for c in emissive_cores]))
    final_kept: list[NifShape] = []
    dropped_sheaths: list[str] = []
    for s in step_a_kept:
        sh = s.shader
        is_sheath_cand = (
            sh.has_alpha_blend
            and not sh.has_alpha_test
            and (sh.alpha < 0.99 or "trans" in (sh.diffuse_path or "").lower() or s.name.lower().endswith(".t"))
            and len(s.vertices) > 0
            and not _is_uniform_emissive_core(s)
        )
        if is_sheath_cand:
            d_c, _ = core_tree.query(s.vertices, k=1)
            if float((d_c < 0.25).mean()) >= 0.80:
                dropped_sheaths.append(s.name)
                continue
        final_kept.append(s)

    if dropped_sheaths:
        logs.append(
            f"Removed {len(dropped_sheaths)} concentric translucent glass sheath(s) obscuring emissive cores: "
            + ", ".join(dropped_sheaths)
        )

    return final_kept, logs


def _compute_lscm_conformal_uvs(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray | None:
    """Solve angle-preserving Least-Squares Conformal Map (LSCM) per connected component so
    double-dome sheer breast-cup meshes have near-1.05x isotropic UVs everywhere (top slope,
    cleavage, outer curve, underboob) with zero seams and zero folds."""
    try:
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
    except Exception:
        return None

    V_all = np.asarray(vertices, dtype=np.float64)
    F_all = np.asarray(triangles, dtype=np.int32)
    n_total = len(V_all)
    if n_total < 4 or len(F_all) < 2:
        return None

    # Find connected components over triangles
    parent = list(range(n_total))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in F_all:
        ra, rb, rc = _find(int(a)), _find(int(b)), _find(int(c))
        if rb != ra:
            parent[rb] = ra
        if rc != ra:
            parent[rc] = ra

    comp_tris: dict[int, list[int]] = {}
    for ti, (a, _, _) in enumerate(F_all):
        comp_tris.setdefault(_find(int(a)), []).append(ti)

    out_uv = np.zeros((n_total, 2), dtype=np.float64)
    for t_ids in comp_tris.values():
        sub_f_global = F_all[np.asarray(t_ids, dtype=np.int32)]
        used_v, inv = np.unique(sub_f_global, return_inverse=True)
        V = V_all[used_v]
        F = inv.reshape((-1, 3))
        n_v, n_f = len(V), len(F)
        if n_v < 4 or n_f < 2:
            return None

        mid_z = float(np.median(V[:, 2]))
        left_v = int(np.argmin(V[:, 0] + 0.5 * np.abs(V[:, 2] - mid_z)))
        right_v = int(np.argmax(V[:, 0] - 0.5 * np.abs(V[:, 2] - mid_z)))
        if left_v == right_v:
            return None

        uv: np.ndarray | None = None
        if _igl is not None:
            try:
                b_pin = np.array([left_v, right_v], dtype=np.int64)
                bc_pin = np.array([[0.0, 0.5], [1.0, 0.5]], dtype=np.float64)
                uv_igl, _ = _igl.lscm(
                    np.ascontiguousarray(V, dtype=np.float64),
                    np.ascontiguousarray(F, dtype=np.int64),
                    b_pin,
                    bc_pin,
                )
                if uv_igl.shape == (n_v, 2) and np.all(np.isfinite(uv_igl)):
                    ua0, ub0, uc0 = uv_igl[F[:, 0]], uv_igl[F[:, 1]], uv_igl[F[:, 2]]
                    du10, du20 = ub0 - ua0, uc0 - ua0
                    sa0 = 0.5 * (du10[:, 0] * du20[:, 1] - du10[:, 1] * du20[:, 0])
                    p0_n, n0_n = int((sa0 > 1e-12).sum()), int((sa0 < -1e-12).sum())
                    if p0_n + n0_n > 0 and min(p0_n, n0_n) <= 0.05 * (p0_n + n0_n):
                        uv = np.array(uv_igl, dtype=np.float64, copy=True)
            except Exception:
                uv = None

        if uv is None:
            rows: list[int] = []
            cols: list[int] = []
            vals: list[float] = []
            for ti, (i0, i1, i2) in enumerate(F):
                p0, p1, p2 = V[i0], V[i1], V[i2]
                e1 = p1 - p0
                e2 = p2 - p0
                l1 = float(np.linalg.norm(e1))
                if l1 < 1e-12:
                    continue
                t1 = e1 / l1
                n = np.cross(e1, e2)
                area2 = float(np.linalg.norm(n))
                if area2 < 1e-12:
                    continue
                n /= area2
                t2 = np.cross(n, t1)
                x1 = l1
                x2 = float(np.dot(e2, t1))
                y2 = float(np.dot(e2, t2))
                sc = 1.0 / math.sqrt(area2)
                a0, b0 = (x2 - x1) * sc, y2 * sc
                a1, b1 = (-x2) * sc, (-y2) * sc
                a2, b2 = x1 * sc, 0.0
                r_re = 2 * ti
                r_im = 2 * ti + 1
                for idx, a_c, b_c in ((int(i0), a0, b0), (int(i1), a1, b1), (int(i2), a2, b2)):
                    rows.extend((r_re, r_re, r_im, r_im))
                    cols.extend((idx, n_v + idx, idx, n_v + idx))
                    vals.extend((a_c, -b_c, b_c, a_c))

            if not rows:
                return None
            M = sp.csc_matrix((vals, (rows, cols)), shape=(2 * n_f, 2 * n_v))
            pinned = {left_v: 0.0, n_v + left_v: 0.5, right_v: 1.0, n_v + right_v: 0.5}
            free = np.array([i for i in range(2 * n_v) if i not in pinned], dtype=np.int32)
            pin_idx = np.array(list(pinned.keys()), dtype=np.int32)
            pin_val = np.array([pinned[i] for i in pin_idx], dtype=np.float64)
            M_f = M[:, free]
            M_p = M[:, pin_idx]
            A = (M_f.T @ M_f).tocsc()
            rhs = M_f.T @ (-(M_p @ pin_val))
            try:
                sol_f = spla.spsolve(A, rhs)
            except Exception:
                return None
            if not np.all(np.isfinite(sol_f)):
                return None

            sol = np.zeros(2 * n_v, dtype=np.float64)
            sol[free] = sol_f
            sol[pin_idx] = pin_val
            uv = np.stack([sol[:n_v], sol[n_v:]], axis=1)

        # Orient so +u aligns with +X and -v aligns with +Z (upright hexagons)
        if float(np.std(V[:, 0])) > 1e-6 and float(np.std(uv[:, 0])) > 1e-6:
            if float(np.corrcoef(V[:, 0], uv[:, 0])[0, 1]) < 0.0:
                uv[:, 0] = -uv[:, 0]
        if float(np.std(V[:, 2])) > 1e-6 and float(np.std(uv[:, 1])) > 1e-6:
            if float(np.corrcoef(V[:, 2], uv[:, 1])[0, 1]) > 0.0:
                uv[:, 1] = -uv[:, 1]

        # Reject folded solutions (> 5% flipped triangles)
        ua, ub, uc = uv[F[:, 0]], uv[F[:, 1]], uv[F[:, 2]]
        du1, du2 = ub - ua, uc - ua
        sarea = 0.5 * (du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0])
        pos_n = int((sarea > 1e-12).sum())
        neg_n = int((sarea < -1e-12).sum())
        if pos_n + neg_n == 0 or min(pos_n, neg_n) > 0.05 * (pos_n + neg_n):
            return None

        span = max(
            float(uv[:, 0].max() - uv[:, 0].min()),
            float(uv[:, 1].max() - uv[:, 1].min()),
            1e-6,
        )
        uv[:, 0] = (uv[:, 0] - float(uv[:, 0].min())) / span
        uv[:, 1] = (uv[:, 1] - float(uv[:, 1].min())) / span
        out_uv[used_v] = uv

    return out_uv


def split_sheer_uniform_islands(
    shapes: list[NifShape],
    load_diffuse_rgba: Callable[[str], np.ndarray | None],
) -> tuple[list[NifShape], list[str]]:
    """Split disconnected uniform-dark sheer mesh islands out of mixed-atlas `has_alpha_blend` shapes.

    Example: Skyrim bodysuits like `EFR_MainSuit.t` (`has_alpha_blend=True`, `alpha=0.85`) pack both
    a smooth sheer black nylon breast-cup island (flat uniform RGB~20, zero pattern, radially stretched
    glow rim) and high-contrast patterned belly/back panels (glowing honeycomb + printed markings) into
    one `NifShape`. Keeping them fused forces the breast cups into opaque `advanced` (flat clay look +
    18x UV-stretched root hexagons). Splitting the uniform sheer island into `<name>__sheer` with
    `emissive_overlays=[]` lets it upgrade cleanly to HD2's genuine `translucent` sheer black nylon
    while the patterned belly/back panels retain full `advanced` PBR + glowing honeycomb!
    """
    out_shapes: list[NifShape] = []
    logs: list[str] = []

    def _subset_shape(src: NifShape, tri_mask: np.ndarray, new_name: str, clear_overlays: bool) -> NifShape:
        sub_tris = src.triangles[tri_mask]
        used_v, inv = np.unique(sub_tris, return_inverse=True)
        remap_tris = inv.reshape((-1, 3)).astype(np.int32)
        new_sh = copy.deepcopy(src.shader)
        if clear_overlays:
            new_sh.emissive_overlays = []
        return NifShape(
            name=new_name,
            source_nif=src.source_nif,
            vertices=src.vertices[used_v].copy(),
            normals=src.normals[used_v].copy() if len(src.normals) == len(src.vertices) else src.normals.copy(),
            uvs=src.uvs[used_v].copy() if len(src.uvs) == len(src.vertices) else src.uvs.copy(),
            triangles=remap_tris,
            colors=src.colors[used_v].copy() if (src.colors is not None and len(src.colors) == len(src.vertices)) else None,
            bone_names=list(src.bone_names),
            bone_indices=src.bone_indices[used_v].copy() if len(src.bone_indices) == len(src.vertices) else src.bone_indices.copy(),
            bone_weights=src.bone_weights[used_v].copy() if len(src.bone_weights) == len(src.vertices) else src.bone_weights.copy(),
            shader=new_sh,
            bone_inv_binds=[m.copy() for m in src.bone_inv_binds],
            skin_overall_mat=src.skin_overall_mat.copy() if src.skin_overall_mat is not None else None,
            body_partitions=list(src.body_partitions),
            is_dynamic_head=src.is_dynamic_head,
        )

    for s in shapes:
        sh = s.shader
        if (
            not sh.has_alpha_blend
            or sh.has_alpha_test
            or sh.alpha >= 0.96
            or not sh.diffuse_path
            or len(s.vertices) < 600
            or len(s.triangles) < 200
            or len(s.uvs) != len(s.vertices)
        ):
            out_shapes.append(s)
            continue

        rgba = load_diffuse_rgba(sh.diffuse_path)
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 4:
            out_shapes.append(s)
            continue

        # Connected components over triangle graph (union-find)
        n_v = len(s.vertices)
        parent = list(range(n_v))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b, c in s.triangles:
            ra, rb, rc = _find(int(a)), _find(int(b)), _find(int(c))
            if rb != ra:
                parent[rb] = ra
            if rc != ra:
                parent[rc] = ra

        comp_tris: dict[int, list[int]] = {}
        comp_verts: dict[int, set[int]] = {}
        for ti, (a, b, c) in enumerate(s.triangles):
            r = _find(int(a))
            comp_tris.setdefault(r, []).append(ti)
            sv = comp_verts.setdefault(r, set())
            sv.add(int(a))
            sv.add(int(b))
            sv.add(int(c))

        if len(comp_tris) < 2:
            out_shapes.append(s)
            continue

        th, tw = rgba.shape[:2]
        sheer_roots: list[int] = []
        patterned_roots: list[int] = []
        for r, vs in comp_verts.items():
            vi_arr = np.fromiter(vs, dtype=np.int32)
            uv_c = s.uvs[vi_arr]
            px = np.clip((np.mod(uv_c[:, 0], 1.0) * (tw - 1)).astype(np.int32), 0, tw - 1)
            py = np.clip((np.mod(uv_c[:, 1], 1.0) * (th - 1)).astype(np.int32), 0, th - 1)
            samp = rgba[py, px]
            rgb_std = float(samp[:, :3].astype(np.float32).std())
            rgb_mean = float(samp[:, :3].astype(np.float32).mean())
            a_min = int(samp[:, 3].min())
            if len(vs) >= 300 and rgb_std < 8.0 and rgb_mean < 45.0 and a_min >= 64:
                sheer_roots.append(r)
            elif rgb_std >= 15.0:
                patterned_roots.append(r)

        if not sheer_roots or not patterned_roots:
            out_shapes.append(s)
            continue

        sheer_set = set(sheer_roots)
        n_t = len(s.triangles)
        sheer_tri_mask = np.zeros(n_t, dtype=bool)
        for r in sheer_set:
            sheer_tri_mask[comp_tris[r]] = True
        keep_tri_mask = ~sheer_tri_mask
        if not np.any(keep_tri_mask) or not np.any(sheer_tri_mask):
            out_shapes.append(s)
            continue

        s_pat = _subset_shape(s, keep_tri_mask, s.name, clear_overlays=False)
        s_sheer = _subset_shape(s, sheer_tri_mask, f"{s.name}__sheer", clear_overlays=True)

        # Re-project angle-preserving conformal LSCM UVs onto the split-out uniform breast-cup
        # island so regular hexagons stay near-1.05x isotropic everywhere (upper breast slope,
        # cleavage, outer curve, underboob) with zero stretching or slanted zigzags!
        lscm_uv = _compute_lscm_conformal_uvs(s_sheer.vertices, s_sheer.triangles)
        if lscm_uv is not None:
            s_sheer.uvs = lscm_uv
        else:
            sv = s_sheer.vertices.astype(np.float64)
            new_uv = np.zeros((len(sv), 2), dtype=np.float64)
            span_x = float(sv[:, 0].max() - sv[:, 0].min())
            span_z = float(sv[:, 2].max() - sv[:, 2].min())
            tile_scale = max(span_x, span_z, 10.0)
            cx_all = 0.5 * (float(sv[:, 0].min()) + float(sv[:, 0].max()))
            cz_all = 0.5 * (float(sv[:, 2].min()) + float(sv[:, 2].max()))
            cy_rib = float(np.percentile(sv[:, 1], 95)) + 6.0
            dx = sv[:, 0] - cx_all
            dy = cy_rib - sv[:, 1]
            r_cyl = max(float(np.median(np.sqrt(dx * dx + dy * dy))), 8.0)
            arc_x = r_cyl * np.arctan2(dx, np.maximum(dy, 1.0))
            dz = sv[:, 2] - cz_all
            new_uv[:, 0] = 0.5 + arc_x / tile_scale
            new_uv[:, 1] = 0.5 - dz / tile_scale
            s_sheer.uvs = new_uv

        out_shapes.append(s_pat)
        out_shapes.append(s_sheer)
        logs.append(
            f"Split uniform sheer island out of {s.name}: "
            f"{s_sheer.name} ({len(s_sheer.vertices)}v -> isotropic micro-weave PBR) + "
            f"{s_pat.name} ({len(s_pat.vertices)}v -> patterned/emissive PBR)"
        )

    return out_shapes, logs


def extract_translucent_patterned_net_shells(
    shapes: list[NifShape],
    load_diffuse_rgba: Callable[[str], np.ndarray | None],
) -> tuple[list[NifShape], list[str]]:
    """Clone a crisp depth-writing `alphaclip` honeycomb/pattern net companion shell (`<name>__net`)
    for continuous semi-transparent PVC garments whose diffuse texture embeds a colored fine mesh
    or opaque patches over a dark semi-transparent field (e.g. `EFR_Jacket.j` with fine cyan-blue
    hexagonal honeycomb mesh + black diamond patches + cyan trims over smoky PVC).

    Because HD2's true `translucent.material` has only a single uniform `BaseColor` float3 (no albedo
    texture slot), the base shape (`EFR_Jacket.j`) provides the smooth glossy smoky PVC film while
    the companion `+0.55 mm` net shell (`EFR_Jacket.j__net`) renders the razor-sharp fine blue
    honeycomb lines and opaque patches in full RGB via `alphaclip.material` with zero Bayer dithering!
    """
    out_shapes: list[NifShape] = []
    logs: list[str] = []

    for s in shapes:
        out_shapes.append(s)
        sh = s.shader
        if (
            not sh.has_alpha_blend
            or sh.has_alpha_test
            or not sh.diffuse_path
            or len(s.vertices) < 100
            or len(s.uvs) != len(s.vertices)
            or s.name.endswith("__sheer")
            or s.name.endswith("__net")
        ):
            continue

        rgba = load_diffuse_rgba(sh.diffuse_path)
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 4:
            continue

        th, tw = rgba.shape[:2]
        px = np.clip((np.mod(s.uvs[:, 0], 1.0) * (tw - 1)).astype(np.int32), 0, tw - 1)
        py = np.clip((np.mod(s.uvs[:, 1], 1.0) * (th - 1)).astype(np.int32), 0, th - 1)
        samp_a = rgba[py, px, 3]
        if int(samp_a.min()) < 64 or float(np.median(samp_a)) > 185.0:
            continue

        # Check ONLY inside this shape's actual rendered UV triangles (ignoring unrelated islands
        # on shared texture atlases like `TransB_Base_color B.dds`!) for a fine colored mesh /
        # opaque patch pattern over a dark semi-transparent field.
        uv_pts = s.uvs
        if len(s.triangles) > 0:
            uv_pts = np.vstack([uv_pts, s.uvs[s.triangles].mean(axis=1)])
        px_u = np.clip((np.mod(uv_pts[:, 0], 1.0) * (tw - 1)).astype(np.int32), 0, tw - 1)
        py_u = np.clip((np.mod(uv_pts[:, 1], 1.0) * (th - 1)).astype(np.int32), 0, th - 1)
        samp_rgb = rgba[py_u, px_u, :3]
        samp_a_all = rgba[py_u, px_u, 3]
        samp_mx = samp_rgb.max(axis=1)
        samp_net = (samp_mx >= 22) | (samp_a_all >= 200)
        samp_cov = float(samp_net.mean())
        samp_line_cov = float(((samp_mx >= 22) & (samp_a_all < 200)).mean())
        samp_bg = ~samp_net
        if not (0.08 <= samp_cov <= 0.78 and samp_line_cov >= 0.03 and np.any(samp_bg)):
            continue
        bg_rgb_mean = float(samp_rgb[samp_bg].astype(np.float32).mean())
        bg_a_p50 = float(np.median(samp_a_all[samp_bg]))
        if bg_rgb_mean >= 18.0 or bg_a_p50 > 185.0:
            continue
        cov, line_cov = samp_cov, samp_line_cov

        # Clone companion net shell offset +0.038 Skyrim units (+0.55 mm) along vertex normals
        v_net = s.vertices.copy()
        if s.normals is not None and len(s.normals) == len(v_net):
            nl = np.linalg.norm(s.normals, axis=1, keepdims=True)
            nu = np.where(nl > 1e-6, s.normals / np.maximum(nl, 1e-6), 0.0)
            v_net = (v_net + nu * 0.038).astype(v_net.dtype)
        sh_net = copy.deepcopy(sh)
        sh_net.alpha_flags = 4844  # alpha_test=True, alpha_blend=False
        sh_net.alpha_threshold = 128
        sh_net.emissive_overlays = [{"kind": "translucent_net"}]
        s_net = NifShape(
            name=f"{s.name}__net",
            source_nif=s.source_nif,
            vertices=v_net,
            normals=s.normals.copy(),
            uvs=s.uvs.copy(),
            triangles=s.triangles.copy(),
            colors=s.colors.copy() if s.colors is not None else None,
            bone_names=list(s.bone_names),
            bone_indices=s.bone_indices.copy(),
            bone_weights=s.bone_weights.copy(),
            shader=sh_net,
            bone_inv_binds=[m.copy() for m in s.bone_inv_binds],
            skin_overall_mat=s.skin_overall_mat.copy() if s.skin_overall_mat is not None else None,
            body_partitions=list(s.body_partitions),
            is_dynamic_head=s.is_dynamic_head,
        )
        out_shapes.append(s_net)
        logs.append(
            f"Cloned crisp alphaclip mesh-net shell {s_net.name} over translucent PVC {s.name} "
            f"(net_cov={cov * 100:.1f}%, fine_lines={line_cov * 100:.1f}%)"
        )

    return out_shapes, logs

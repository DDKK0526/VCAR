"""Artifact-aware six-face view curation and 3D directional sampling.

Usage:
    diagnostics, points = compute_view_diagnostics(
        full_model, pool_indices, observations, masks_by_id,
        target, support_radius, support=support,
    )
    kept_obs, curated_masks, fit_obs, info = curate_completion_views(
        full_model, pool_indices, observations, masks_by_id,
        target, support, enabled=True, fit_count=8,
    )

Decomposes the Query coarse candidate pool into three 3D subsets:
  1. Target core (q_core): inside support.bbox with strong Query inside-mask dominance.
  2. Target extension (tail_obj): in-box surface points near q_core with bounded scale/anisotropy.
  3. Frustum artifact tail (tail_art): behind-object background cone and oversized anisotropic floaters.

Renders a 3-channel semantic pass (R=core, G=tail_art, B=tail_obj) on the coarse
pool to measure per-view core visibility, SAM mask artifact dominance, and core
occlusion by artifacts, combined with a 3D sightline-cylinder blocking score.
Rejects bottom views (elevation < -15 deg) and artifact-dominated views, and selects
supervision views via quality-weighted farthest-point sampling (Q_v^0.75 * angle).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from gsplat import rasterization
import numpy as np
import torch

from seg_utils.camera_types import CameraSpec
from seg_utils.dino_gate import ThreeZoneMask
from seg_utils.render_utils import _render_pixel_contributions


DEFAULT_DIAG_MAX_DIM = 512
DEFAULT_TRAIN_MAX_DIM = 768


@dataclass(frozen=True)
class ViewDiagnostic:
    """Per-view visibility, coarse artifact dominance, and 3D directional quality."""

    camera_id: str
    elevation_deg: float
    is_bottom_leg: bool
    full_vis_ratio: float
    core_cov: float
    dino_reject_ratio: float
    raw_mask_pct: float
    coarse_core_vis: float = 1.0
    mask_art_dom: float = 0.0
    core_art_occ: float = 0.0
    spatial_dir_score: float = 1.0
    quality_score: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_observation_camera(obs: Any) -> CameraSpec:
    """Return CameraSpec from either production Observation or CaseObservation."""
    cam = getattr(obs, "camera_spec", None)
    if cam is not None:
        return cam
    cam = getattr(obs, "camera", None)
    if cam is not None:
        return cam
    raise AttributeError(f"Observation object has no camera_spec or camera: {type(obs)}")


def scale_camera_spec(
    camera: CameraSpec,
    max_dimension: int = DEFAULT_TRAIN_MAX_DIM,
) -> CameraSpec:
    """Return a CameraSpec scaled so its longer side does not exceed max_dimension."""
    longer = max(camera.width, camera.height)
    if longer <= max_dimension:
        return camera
    scale = max_dimension / float(longer)
    width = max(1, round(camera.width * scale))
    height = max(1, round(camera.height * scale))
    intrinsics = np.array(camera.intrinsics, dtype=np.float32, copy=True)
    intrinsics[0] *= width / float(camera.width)
    intrinsics[1] *= height / float(camera.height)
    return CameraSpec(
        camera_id=camera.camera_id,
        width=width,
        height=height,
        intrinsics=intrinsics,
        world_to_camera=np.array(camera.world_to_camera, dtype=np.float32, copy=True),
        source=camera.source,
        source_index=camera.source_index,
        image_name=camera.image_name,
        znear=camera.znear,
        zfar=camera.zfar,
    )


def _render_subset_alpha(
    model: Any,
    row_indices: np.ndarray,
    camera: CameraSpec,
) -> np.ndarray:
    """Render standalone alpha silhouette for a subset of model rows."""
    if len(row_indices) == 0:
        return np.zeros((camera.height, camera.width), dtype=np.float32)
    device = model.get_xyz.device
    idx = torch.as_tensor(row_indices, dtype=torch.long, device=device)
    xyz = model.get_xyz.detach()[idx].float()
    rot = model.get_rotation.detach()[idx].float()
    scales = model.get_scaling.detach()[idx].float()
    opacities = model.get_opacity.detach()[idx].reshape(-1).float()
    dummy = torch.zeros((len(idx), 1), dtype=torch.float32, device=device)
    W = torch.as_tensor(camera.world_to_camera, dtype=torch.float32, device=device)[None]
    K = torch.as_tensor(camera.intrinsics, dtype=torch.float32, device=device)[None]
    with torch.no_grad():
        _, alphas, _ = rasterization(
            xyz,
            rot,
            scales,
            opacities,
            dummy,
            W,
            K,
            camera.width,
            camera.height,
            near_plane=camera.znear,
            far_plane=camera.zfar,
        )
    return alphas[0, ..., 0].clamp(0.0, 1.0).cpu().numpy().astype(np.float32)


def _render_label_probability(
    model: Any,
    label_mask: np.ndarray,
    camera: CameraSpec,
) -> np.ndarray:
    """Render full-scene foreground label probability map in [0, 1]."""
    device = model.get_xyz.device
    xyz = model.get_xyz.detach().float()
    rot = model.get_rotation.detach().float()
    scales = model.get_scaling.detach().float()
    opacities = model.get_opacity.detach().reshape(-1).float()
    labels = torch.as_tensor(label_mask, dtype=torch.float32, device=device)[:, None]
    W = torch.as_tensor(camera.world_to_camera, dtype=torch.float32, device=device)[None]
    K = torch.as_tensor(camera.intrinsics, dtype=torch.float32, device=device)[None]
    with torch.no_grad():
        pixels, _, _ = rasterization(
            xyz,
            rot,
            scales,
            opacities,
            labels,
            W,
            K,
            camera.width,
            camera.height,
            near_plane=camera.znear,
            far_plane=camera.zfar,
        )
    return pixels[0, ..., 0].clamp(0.0, 1.0).cpu().numpy().astype(np.float32)


def compute_view_diagnostics(
    full_model: Any,
    pool: np.ndarray,
    observations: list[Any],
    masks_by_id: dict[str, ThreeZoneMask],
    target: np.ndarray,
    support_radius: float,
    *,
    support: Any | None = None,
    diag_max_dim: int = DEFAULT_DIAG_MAX_DIM,
) -> tuple[list[ViewDiagnostic], dict[str, np.ndarray]]:
    """Measure elevation, full-scene & coarse core visibility, artifact dominance, and 3D spatial score."""
    device = full_model.get_xyz.device
    q_obs = observations[0]
    q_cam_raw = get_observation_camera(q_obs)
    q_up = -q_cam_raw.world_to_camera[1, :3].astype(np.float64)
    q_up = q_up / max(float(np.linalg.norm(q_up)), 1e-8)
    target_f64 = np.asarray(target, dtype=np.float64)

    q_cam_s = scale_camera_spec(q_cam_raw, diag_max_dim)
    q_raw = masks_by_id[q_obs.camera_id].resize(q_cam_s.width, q_cam_s.height).raw
    w_q = np.stack([q_raw.astype(np.float32), (~q_raw).astype(np.float32)], axis=-1)
    q_mass = _render_pixel_contributions(full_model, q_cam_s, w_q).detach().cpu().numpy()

    pool_idx = np.asarray(pool, dtype=np.int64)
    q_in = q_mass[pool_idx, 0]
    q_out = q_mass[pool_idx, 1]
    xyz_p = full_model.get_xyz.detach()[pool_idx].cpu().numpy()
    sc_p = full_model.get_scaling.detach()[pool_idx].cpu().numpy()
    op_p = full_model.get_opacity.detach().reshape(-1)[pool_idx].cpu().numpy()

    if support is not None:
        in_box = np.all(
            (xyz_p >= support.bbox_min) & (xyz_p <= support.bbox_max), axis=1
        )
    else:
        in_box = np.ones(len(pool_idx), dtype=bool)

    core_mask = in_box & (q_in >= 0.05) & (q_in >= 2.0 * q_out)
    if int(core_mask.sum()) < 32:
        cand_idx = (
            np.flatnonzero(in_box) if in_box.any() else np.arange(len(pool_idx))
        )
        top_k = min(len(cand_idx), max(64, int(0.25 * len(cand_idx))))
        order = np.argsort(-q_in[cand_idx])[:top_k]
        core_mask = np.zeros(len(pool_idx), dtype=bool)
        core_mask[cand_idx[order]] = True

    max_sc_p = sc_p.max(axis=1)
    med_sc_p = np.median(sc_p, axis=1)
    aniso_p = max_sc_p / np.maximum(med_sc_p, 1e-6)
    med_core_sc = (
        float(np.median(max_sc_p[core_mask]))
        if core_mask.any()
        else float(np.median(max_sc_p))
    )

    w_core = np.maximum(q_in[core_mask], 1e-4)
    mu_core = (xyz_p[core_mask] * w_core[:, None]).sum(axis=0) / max(
        float(w_core.sum()), 1e-6
    )
    d_core = np.linalg.norm(xyz_p - mu_core[None, :], axis=1)
    r_core = max(
        float(np.percentile(d_core[core_mask], 90))
        if int(core_mask.sum()) > 4
        else float(support_radius),
        1e-3,
    )

    tail_obj_mask = (
        (~core_mask)
        & in_box
        & (
            ((q_in > 1e-4) & (q_in >= 1.5 * q_out))
            | (
                (d_core <= 1.65 * r_core)
                & (max_sc_p <= 3.2 * med_core_sc)
                & (aniso_p <= 6.5)
            )
        )
    )
    tail_art_mask = (~core_mask) & (~tail_obj_mask)

    art_xyz = xyz_p[tail_art_mask] - mu_core[None, :]
    art_sc = max_sc_p[tail_art_mask]
    art_mass_w = op_p[tail_art_mask] * np.square(art_sc)
    core_mass_sum = max(
        float((op_p[core_mask] * np.square(max_sc_p[core_mask])).sum()), 1e-6
    )
    if len(art_xyz) > 0 and float(art_mass_w.sum()) > 1e-8:
        s_art_vec = (art_xyz * art_mass_w[:, None]).sum(axis=0)
        s_art_norm = float(np.linalg.norm(s_art_vec))
        s_art_dir = (
            s_art_vec / s_art_norm if s_art_norm > 1e-8 else np.zeros(3, dtype=np.float64)
        )
    else:
        s_art_dir = np.zeros(3, dtype=np.float64)

    q_core_ids = pool_idx[core_mask]
    q_core_mask_full = np.zeros(len(full_model.get_xyz), dtype=bool)
    q_core_mask_full[q_core_ids] = True

    pool_t = torch.as_tensor(pool_idx, dtype=torch.long, device=device)
    p_xyz_t = full_model.get_xyz.detach()[pool_t].float()
    p_rot_t = full_model.get_rotation.detach()[pool_t].float()
    p_sc_t = full_model.get_scaling.detach()[pool_t].float()
    p_op_t = full_model.get_opacity.detach()[pool_t].reshape(-1).float()

    sem_colors_np = np.zeros((len(pool_idx), 3), dtype=np.float32)
    sem_colors_np[core_mask, 0] = 1.0
    sem_colors_np[tail_art_mask, 1] = 1.0
    sem_colors_np[tail_obj_mask, 2] = 1.0
    sem_colors_t = torch.as_tensor(sem_colors_np, dtype=torch.float32, device=device)

    diagnostics: list[ViewDiagnostic] = []
    with torch.no_grad():
        for idx, obs in enumerate(observations):
            obs_cam = get_observation_camera(obs)
            vec = obs_cam.position.astype(np.float64) - target_f64
            vec_n = vec / max(float(np.linalg.norm(vec)), 1e-8)
            elevation_deg = float(
                np.degrees(np.arcsin(np.clip(np.dot(vec_n, q_up), -1.0, 1.0)))
            )
            is_bottom_leg = (
                (idx != 0) and ("bottom" in obs.camera_id) and (elevation_deg < -15.0)
            )

            cam = scale_camera_spec(obs_cam, diag_max_dim)
            tz = masks_by_id[obs.camera_id].resize(cam.width, cam.height)
            std_alpha = _render_subset_alpha(full_model, q_core_ids, cam)
            std_mass = float(std_alpha.sum())

            if idx == 0:
                full_vis_ratio = 1.0
            else:
                full_prob = _render_label_probability(
                    full_model, q_core_mask_full, cam
                )
                full_vis_ratio = float(
                    np.clip(full_prob.sum() / max(std_mass, 1e-4), 0.0, 1.0)
                )

            W_c = torch.as_tensor(
                cam.world_to_camera, dtype=torch.float32, device=device
            )[None]
            K_c = torch.as_tensor(
                cam.intrinsics, dtype=torch.float32, device=device
            )[None]
            pix_c, _, _ = rasterization(
                p_xyz_t,
                p_rot_t,
                p_sc_t,
                p_op_t,
                sem_colors_t,
                W_c,
                K_c,
                cam.width,
                cam.height,
                near_plane=cam.znear,
                far_plane=cam.zfar,
                packed=True,
                render_mode="RGB",
            )
            c_np = pix_c[0].clamp(0.0, 1.0).cpu().numpy()
            c_core, c_art, c_obj = c_np[..., 0], c_np[..., 1], c_np[..., 2]

            coarse_core_vis = (
                1.0
                if idx == 0
                else float(np.clip(c_core.sum() / max(std_mass, 1e-4), 0.0, 1.0))
            )
            raw_m = tz.raw
            if raw_m.any():
                m_tot = float((c_core[raw_m] + c_art[raw_m] + c_obj[raw_m]).sum())
                mask_art_dom = (
                    0.0
                    if idx == 0
                    else float(np.clip(c_art[raw_m].sum() / max(m_tot, 1e-4), 0.0, 1.0))
                )
            else:
                mask_art_dom = 0.0 if idx == 0 else 1.0

            p_core = std_alpha > 0.10
            if p_core.any():
                p_tot = float((c_core[p_core] + c_art[p_core] + c_obj[p_core]).sum())
                core_art_occ = (
                    0.0
                    if idx == 0
                    else float(
                        np.clip(c_art[p_core].sum() / max(p_tot, 1e-4), 0.0, 1.0)
                    )
                )
            else:
                core_art_occ = 0.0 if idx == 0 else 1.0

            if idx == 0:
                spatial_dir_score = 1.0
            else:
                d_v = obs_cam.position.astype(np.float64) - mu_core
                d_v = d_v / max(float(np.linalg.norm(d_v)), 1e-8)
                if len(art_xyz) > 0:
                    t_ax = art_xyz @ d_v
                    r_sq = np.maximum(
                        np.sum(np.square(art_xyz), axis=1) - np.square(t_ax), 0.0
                    )
                    in_cyl = (t_ax > 0.10 * r_core) & (
                        np.sqrt(r_sq) <= 1.15 * r_core + 2.0 * art_sc
                    )
                    occ_3d = float(art_mass_w[in_cyl].sum()) / core_mass_sum
                else:
                    occ_3d = 0.0
                cone_align = max(0.0, float(np.dot(d_v, s_art_dir)) - 0.20)
                el_fac = float(
                    np.clip(0.70 + 0.30 * ((elevation_deg + 15.0) / 60.0), 0.25, 1.0)
                )
                spatial_dir_score = float(
                    np.clip(
                        np.exp(-0.8 * occ_3d)
                        * np.exp(-0.5 * cone_align * cone_align)
                        * el_fac,
                        0.10,
                        1.0,
                    )
                )

            core_cov = float(std_alpha[tz.allowed_foreground].sum() / max(std_mass, 1e-4))
            raw_sum = int(tz.raw.sum())
            removed_pos = int((tz.raw & ~tz.positive).sum())
            dino_reject = float(removed_pos / max(raw_sum, 1))
            raw_pct = float(100.0 * tz.raw.mean())

            if idx == 0:
                q_score = 1.0
            else:
                fv_fac = float(np.clip(0.45 + 2.2 * full_vis_ratio, 0.35, 1.0))
                q_score = float(
                    (max(coarse_core_vis, 1e-3) ** 0.6)
                    * (max(1.0 - mask_art_dom, 1e-3) ** 1.5)
                    * max(1.0 - core_art_occ, 1e-3)
                    * max(1.0 - 0.55 * dino_reject, 0.15)
                    * fv_fac
                    * spatial_dir_score
                )

            diagnostics.append(
                ViewDiagnostic(
                    camera_id=obs.camera_id,
                    elevation_deg=round(elevation_deg, 2),
                    is_bottom_leg=bool(is_bottom_leg),
                    full_vis_ratio=round(full_vis_ratio, 4),
                    core_cov=round(core_cov, 4),
                    dino_reject_ratio=round(dino_reject, 4),
                    raw_mask_pct=round(raw_pct, 2),
                    coarse_core_vis=round(coarse_core_vis, 4),
                    mask_art_dom=round(mask_art_dom, 4),
                    core_art_occ=round(core_art_occ, 4),
                    spatial_dir_score=round(spatial_dir_score, 4),
                    quality_score=round(q_score, 4),
                )
            )

    points_info = {
        "core_xyz": xyz_p[core_mask].astype(np.float32),
        "tail_art_xyz": xyz_p[tail_art_mask].astype(np.float32),
        "tail_obj_xyz": xyz_p[tail_obj_mask].astype(np.float32),
    }
    return diagnostics, points_info


def select_fit_indices_from_pool(
    observations: list[Any],
    candidate_indices: list[int],
    target: np.ndarray,
    fit_count: int = 8,
    quality_weights: list[float] | None = None,
) -> list[int]:
    """Greedily pick direction-separated fit views anchored on Query (index 0)."""
    if not observations:
        return []
    target_f64 = np.asarray(target, dtype=np.float64)
    dirs = []
    for obs in observations:
        cam = get_observation_camera(obs)
        vec = cam.position.astype(np.float64) - target_f64
        dirs.append(vec / max(float(np.linalg.norm(vec)), 1e-8))
    dirs_np = np.asarray(dirs, dtype=np.float64)

    chosen = [0]
    pool = [i for i in candidate_indices if i != 0]
    while len(chosen) < fit_count and pool:

        def _score(i: int) -> float:
            ang = min(1.0 - float(dirs_np[i] @ dirs_np[j]) for j in chosen)
            if quality_weights is None:
                return ang
            w = max(float(quality_weights[i]), 0.15) ** 0.75
            return w * ang

        best_i = max(pool, key=_score)
        if min(1.0 - float(dirs_np[best_i] @ dirs_np[j]) for j in chosen) < 1e-6:
            break
        chosen.append(best_i)
        pool.remove(best_i)
    return chosen


def curate_completion_views(
    full_model: Any,
    pool: np.ndarray,
    observations: list[Any],
    masks_by_id: dict[str, ThreeZoneMask],
    target: np.ndarray,
    support: Any,
    *,
    enabled: bool = True,
    is_six_face: bool = True,
    fit_count: int = 8,
    min_full_vis: float = 0.20,
    compute_diagnostics_when_disabled: bool = False,
) -> tuple[list[Any], dict[str, ThreeZoneMask], list[Any], dict[str, Any]]:
    """Run artifact-aware view screening and quality-weighted fit-view sampling."""
    n_obs = len(observations)
    support_radius = float(getattr(support, "radius", 1.0))

    if not enabled or not is_six_face or n_obs <= 1:
        if compute_diagnostics_when_disabled and n_obs > 0 and full_model is not None:
            diagnostics, points_info = compute_view_diagnostics(
                full_model,
                pool,
                observations,
                masks_by_id,
                target,
                support_radius,
                support=support,
            )
            diag_by_id = {d.camera_id: d.to_dict() for d in diagnostics}
            diagnostics_skipped = False
        else:
            diag_by_id = {}
            points_info = {}
            diagnostics_skipped = True
        cand_indices = [
            i
            for i, obs in enumerate(observations)
            if i == 0 or getattr(obs, "vote_mode", "rendered_full") != "rendered_positive_only"
        ]
        if len(cand_indices) < min(3, n_obs):
            cand_indices = list(range(n_obs))
        fit_idx = select_fit_indices_from_pool(
            observations, cand_indices, target, fit_count=fit_count, quality_weights=None
        )
        fit_obs = [observations[i] for i in fit_idx]
        return (
            list(observations),
            dict(masks_by_id),
            fit_obs,
            {
                "enabled": False,
                "policy": "uniform_angle",
                "diagnostics_skipped": diagnostics_skipped,
                "total_views": n_obs,
                "kept_views": n_obs,
                "dropped_views": [],
                "fit_camera_ids": [o.camera_id for o in fit_obs],
                "diagnostics_by_camera": diag_by_id,
                "decomposition_points": points_info,
            },
        )

    diagnostics, points_info = compute_view_diagnostics(
        full_model,
        pool,
        observations,
        masks_by_id,
        target,
        support_radius,
        support=support,
    )
    diag_by_id = {d.camera_id: d.to_dict() for d in diagnostics}

    min_keep = min(n_obs, 12)
    keep_mask = [True] * n_obs
    hard_excluded = [False] * n_obs
    rejection_reasons_by_id: dict[str, list[str]] = {}
    for i in range(1, n_obs):
        d = diagnostics[i]
        reasons: list[str] = []
        if d.is_bottom_leg or d.elevation_deg < -15.0:
            reasons.append("bottom_or_steep_upward_view")
            hard_excluded[i] = True
        if d.full_vis_ratio < 0.04:
            reasons.append("target_core_occluded_in_full_scene")
            hard_excluded[i] = True
        if d.core_art_occ > 0.42 or d.coarse_core_vis < 0.35:
            reasons.append("coarse_artifact_occludes_target_core")
        if d.spatial_dir_score < 0.25:
            reasons.append("sightline_blocked_by_3d_artifact_cone")

        ok = len(reasons) == 0
        if ok and d.full_vis_ratio >= min_full_vis:
            if d.mask_art_dom > 0.48 and d.dino_reject_ratio > 0.45:
                ok = False
                reasons.append("mask_dominated_by_colorful_artifacts")
        elif ok and d.full_vis_ratio < min_full_vis:
            if not (
                (d.dino_reject_ratio <= 0.45)
                and (d.core_cov >= 0.58)
                and (d.core_art_occ <= 0.35)
            ):
                ok = False
                reasons.append("low_visibility_without_clean_core_support")
        keep_mask[i] = bool(ok)
        if not ok:
            rejection_reasons_by_id[d.camera_id] = reasons

    rank_key = lambda idx: diagnostics[idx].quality_score - (
        0.6 if diagnostics[idx].is_bottom_leg else 0.0
    )
    kept_indices = [i for i, k in enumerate(keep_mask) if k]
    if len(kept_indices) < min_keep:
        rest = sorted(
            [
                i
                for i in range(1, n_obs)
                if not keep_mask[i] and not hard_excluded[i]
            ],
            key=rank_key,
            reverse=True,
        )
        for i in rest:
            kept_indices.append(i)
            keep_mask[i] = True
            rejection_reasons_by_id.pop(diagnostics[i].camera_id, None)
            if len(kept_indices) >= min_keep:
                break
        kept_indices.sort()

    dropped_views = [
        observations[i].camera_id for i in range(n_obs) if not keep_mask[i]
    ]
    kept_obs = [observations[i] for i in kept_indices]
    kept_fit_pool = list(range(len(kept_obs)))
    q_weights = [diagnostics[i].quality_score for i in kept_indices]
    fit_new_idx = select_fit_indices_from_pool(
        kept_obs,
        kept_fit_pool,
        target,
        fit_count=fit_count,
        quality_weights=q_weights,
    )
    fit_obs = [kept_obs[i] for i in fit_new_idx]

    return (
        kept_obs,
        dict(masks_by_id),
        fit_obs,
        {
            "enabled": True,
            "policy": "artifact_spatial",
            "diagnostics_skipped": False,
            "total_views": n_obs,
            "kept_views": len(kept_obs),
            "dropped_views": dropped_views,
            "rejection_reasons_by_camera": rejection_reasons_by_id,
            "fit_camera_ids": [o.camera_id for o in fit_obs],
            "diagnostics_by_camera": diag_by_id,
            "decomposition_points": points_info,
        },
    )

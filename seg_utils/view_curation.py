"""Pose-gated six-face view curation and continuous soft quality weighting.

Usage:
    diagnostics, points = compute_view_diagnostics(
        full_model, pool_indices, observations, masks_by_id,
        target, support_radius, support=support,
    )
    kept_obs, curated_masks, fit_obs, info = curate_completion_views(
        full_model, pool_indices, observations, masks_by_id,
        target, support, enabled=True, fit_count=8,
    )

Replaces heuristic 3-way coarse decomposition and 6-clause filtering with:
  1. Two geometric hard exclusions:
       - Steep upward / bottom views (elevation < -15 deg, skipped without rendering)
       - Severely occluded views (full_vis_ratio < 0.04 on the Step-2 support core)
  2. One continuous dimensionless quality weight per retained view:
       w_v = clip(full_vis_ratio, 0.10, 1.0) * max(1.0 - dino_reject_ratio, 0.10)
     used uniformly for weighted continuous voting (Step 5) and fit-view selection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from gsplat import rasterization
import numpy as np
import torch

from seg_utils.camera_types import CameraSpec
from seg_utils.dino_gate import ThreeZoneMask
from seg_utils.render_utils import (
    FRUSTUM_CULL_MAX_KEEP_RATIO,
    FRUSTUM_CULL_MIN_GAUSSIANS,
    PreparedSceneArrays,
    frustum_visible_mask,
)


DEFAULT_DIAG_MAX_DIM = 512
DEFAULT_TRAIN_MAX_DIM = 768
DEFAULT_MIN_ELEVATION_DEG = -15.0
DEFAULT_MIN_FULL_VIS_RATIO = 0.04


@dataclass(frozen=True)
class ViewDiagnostic:
    """Per-view pose, full-scene target visibility, and soft quality weight."""

    camera_id: str
    elevation_deg: float
    is_bottom_leg: bool
    full_vis_ratio: float
    core_cov: float
    dino_reject_ratio: float
    raw_mask_pct: float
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
    *,
    prepared: PreparedSceneArrays | None = None,
) -> np.ndarray:
    """Render standalone alpha silhouette for a subset of model rows."""
    if len(row_indices) == 0:
        return np.zeros((camera.height, camera.width), dtype=np.float32)
    scene = prepared if prepared is not None else PreparedSceneArrays.from_model(model)
    device = scene.xyz.device
    idx = torch.as_tensor(row_indices, dtype=torch.long, device=device)
    xyz = scene.xyz[idx]
    quats = scene.rot[idx]
    scales = scene.scales[idx]
    opacities = scene.opacity[idx]
    colors = torch.ones((len(idx), 1), dtype=torch.float32, device=device)
    W = torch.as_tensor(camera.world_to_camera, dtype=torch.float32, device=device)[None]
    K = torch.as_tensor(camera.intrinsics, dtype=torch.float32, device=device)[None]
    with torch.no_grad():
        _, alphas, _ = rasterization(
            xyz,
            quats,
            scales,
            opacities,
            colors,
            W,
            K,
            camera.width,
            camera.height,
            near_plane=camera.znear,
            far_plane=camera.zfar,
            packed=True,
        )
    return alphas[0, ..., 0].clamp(0.0, 1.0).cpu().numpy().astype(np.float32)


def _render_label_probability(
    model: Any,
    label_mask: np.ndarray | torch.Tensor,
    camera: CameraSpec,
    *,
    prepared: PreparedSceneArrays | None = None,
) -> np.ndarray:
    """Render accumulated foreground probability in the full scene for a boolean row mask."""
    scene = prepared if prepared is not None else PreparedSceneArrays.from_model(model)
    device = scene.xyz.device
    if isinstance(label_mask, torch.Tensor):
        labels = label_mask
    else:
        labels = torch.as_tensor(label_mask, dtype=torch.float32, device=device).unsqueeze(-1)
    W = torch.as_tensor(camera.world_to_camera, dtype=torch.float32, device=device)
    K = torch.as_tensor(camera.intrinsics, dtype=torch.float32, device=device)
    with torch.no_grad():
        if len(scene.xyz) > FRUSTUM_CULL_MIN_GAUSSIANS:
            vis_mask = scene.alive & frustum_visible_mask(
                scene.xyz,
                scene.scales_max,
                W,
                K,
                camera.width,
                camera.height,
                camera.znear,
                camera.zfar,
            )
            vis_idx = torch.nonzero(vis_mask, as_tuple=False).reshape(-1)
            if len(vis_idx) == 0:
                return np.zeros((camera.height, camera.width), dtype=np.float32)
            if len(vis_idx) < int(len(scene.xyz) * FRUSTUM_CULL_MAX_KEEP_RATIO):
                xyz = scene.xyz[vis_idx]
                quats = scene.rot[vis_idx]
                scales = scene.scales[vis_idx]
                opacities = scene.opacity[vis_idx]
                labels_v = labels[vis_idx]
            else:
                xyz = scene.xyz
                quats = scene.rot
                scales = scene.scales
                opacities = scene.opacity
                labels_v = labels
        else:
            xyz = scene.xyz
            quats = scene.rot
            scales = scene.scales
            opacities = scene.opacity
            labels_v = labels
        pixels, _, _ = rasterization(
            xyz,
            quats,
            scales,
            opacities,
            labels_v,
            W[None],
            K[None],
            camera.width,
            camera.height,
            near_plane=camera.znear,
            far_plane=camera.zfar,
            packed=True,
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
    min_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
) -> tuple[list[ViewDiagnostic], dict[str, np.ndarray]]:
    """Measure per-view elevation, full-scene support visibility, and soft quality weight."""
    _ = support_radius
    pool_idx = np.asarray(pool, dtype=np.int64)
    xyz_p = full_model.get_xyz.detach()[pool_idx].cpu().numpy()

    # Reuse Step-2 3D support bounding box directly as core proxy (zero extra Query render).
    if support is not None:
        in_box = np.all(
            (xyz_p >= support.bbox_min) & (xyz_p <= support.bbox_max), axis=1
        )
    else:
        in_box = np.ones(len(pool_idx), dtype=bool)
    core_mask = in_box if int(in_box.sum()) >= 32 else np.ones(len(pool_idx), dtype=bool)
    core_ids = pool_idx[core_mask]
    prepared_full = PreparedSceneArrays.from_model(full_model)
    core_mask_full = np.zeros(len(prepared_full.xyz), dtype=bool)
    core_mask_full[core_ids] = True
    core_labels_t = torch.as_tensor(
        core_mask_full, dtype=torch.float32, device=prepared_full.xyz.device
    ).unsqueeze(-1)

    q_cam_raw = get_observation_camera(observations[0])
    q_up = -q_cam_raw.world_to_camera[1, :3].astype(np.float64)
    q_up = q_up / max(float(np.linalg.norm(q_up)), 1e-8)
    target_f64 = np.asarray(target, dtype=np.float64)

    diagnostics: list[ViewDiagnostic] = []
    with torch.no_grad():
        for idx, obs in enumerate(observations):
            obs_cam = get_observation_camera(obs)
            vec = obs_cam.position.astype(np.float64) - target_f64
            vec_n = vec / max(float(np.linalg.norm(vec)), 1e-8)
            elevation_deg = float(
                np.degrees(np.arcsin(np.clip(np.dot(vec_n, q_up), -1.0, 1.0)))
            )
            is_bottom_leg = (idx != 0) and (elevation_deg < min_elevation_deg)

            cam = scale_camera_spec(obs_cam, diag_max_dim)
            tz = masks_by_id[obs.camera_id].resize(cam.width, cam.height)
            raw_sum = int(tz.raw.sum())
            dino_reject = float(int((tz.raw & ~tz.positive).sum()) / max(raw_sum, 1))
            raw_pct = float(100.0 * tz.raw.mean())

            if idx == 0:
                diagnostics.append(
                    ViewDiagnostic(
                        camera_id=obs.camera_id,
                        elevation_deg=round(elevation_deg, 2),
                        is_bottom_leg=False,
                        full_vis_ratio=1.0,
                        core_cov=1.0,
                        dino_reject_ratio=0.0,
                        raw_mask_pct=round(raw_pct, 2),
                        quality_score=1.0,
                    )
                )
                continue

            # Skip rendering completely on steep upward / bottom views.
            if is_bottom_leg:
                diagnostics.append(
                    ViewDiagnostic(
                        camera_id=obs.camera_id,
                        elevation_deg=round(elevation_deg, 2),
                        is_bottom_leg=True,
                        full_vis_ratio=0.0,
                        core_cov=0.0,
                        dino_reject_ratio=round(dino_reject, 4),
                        raw_mask_pct=round(raw_pct, 2),
                        quality_score=0.0,
                    )
                )
                continue

            std_alpha = _render_subset_alpha(
                full_model, core_ids, cam, prepared=prepared_full
            )
            std_mass = float(std_alpha.sum())
            full_prob = _render_label_probability(
                full_model, core_labels_t, cam, prepared=prepared_full
            )
            full_vis_ratio = float(
                np.clip(full_prob.sum() / max(std_mass, 1e-4), 0.0, 1.0)
            )
            core_cov = float(
                std_alpha[tz.allowed_foreground].sum() / max(std_mass, 1e-4)
            )
            q_score = float(
                np.clip(full_vis_ratio, 0.10, 1.0) * max(1.0 - dino_reject, 0.10)
            )

            diagnostics.append(
                ViewDiagnostic(
                    camera_id=obs.camera_id,
                    elevation_deg=round(elevation_deg, 2),
                    is_bottom_leg=False,
                    full_vis_ratio=round(full_vis_ratio, 4),
                    core_cov=round(core_cov, 4),
                    dino_reject_ratio=round(dino_reject, 4),
                    raw_mask_pct=round(raw_pct, 2),
                    quality_score=round(q_score, 4),
                )
            )

    points_info = {"core_xyz": xyz_p[core_mask].astype(np.float32)}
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
    min_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
    min_full_vis: float = DEFAULT_MIN_FULL_VIS_RATIO,
    compute_diagnostics_when_disabled: bool = False,
) -> tuple[list[Any], dict[str, ThreeZoneMask], list[Any], dict[str, Any]]:
    """Run pose-gated view screening and continuous soft quality weighting."""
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
                min_elevation_deg=min_elevation_deg,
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
        weights_by_cam = {obs.camera_id: 1.0 for obs in observations}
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
                "view_weights_by_camera": weights_by_cam,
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
        min_elevation_deg=min_elevation_deg,
    )
    diag_by_id = {d.camera_id: d.to_dict() for d in diagnostics}

    keep_mask = [True] * n_obs
    rejection_reasons_by_id: dict[str, list[str]] = {}
    for i in range(1, n_obs):
        d = diagnostics[i]
        reasons: list[str] = []
        if d.is_bottom_leg or d.elevation_deg < min_elevation_deg:
            reasons.append("bottom_or_steep_upward_view")
        elif d.full_vis_ratio < min_full_vis:
            reasons.append("target_core_occluded_in_full_scene")
        if reasons:
            keep_mask[i] = False
            rejection_reasons_by_id[d.camera_id] = reasons

    kept_indices = [i for i, k in enumerate(keep_mask) if k]
    dropped_views = [
        observations[i].camera_id for i in range(n_obs) if not keep_mask[i]
    ]
    kept_obs = [observations[i] for i in kept_indices]
    q_weights = [diagnostics[i].quality_score for i in kept_indices]
    weights_by_cam = {
        observations[i].camera_id: diagnostics[i].quality_score for i in kept_indices
    }
    fit_new_idx = select_fit_indices_from_pool(
        kept_obs,
        list(range(len(kept_obs))),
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
            "policy": "pose_gate_soft_weight",
            "diagnostics_skipped": False,
            "total_views": n_obs,
            "kept_views": len(kept_obs),
            "dropped_views": dropped_views,
            "rejection_reasons_by_camera": rejection_reasons_by_id,
            "fit_camera_ids": [o.camera_id for o in fit_obs],
            "view_weights_by_camera": weights_by_cam,
            "diagnostics_by_camera": diag_by_id,
            "decomposition_points": points_info,
        },
    )

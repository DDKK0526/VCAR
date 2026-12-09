"""Domain-aligned occlusion detection and upstream hidden-background filtering.

Usage:
    occ_mask, std_alpha, std_depth = compute_domain_occlusion(
        domain_model, fg_ids_dom, bg_ids_dom, fg_mask_dom, camera, support_radius
    )
    kept_pool_idx, kept_fg_ids, info = filter_hidden_background(
        full_model, coarse_model, fg_pool_idx, fg_ids,
        fit_obs, query_camera_id, masks_by_id, support_radius, passes=2
    )

Solves two coupled failure modes in arbitrary-view 3DGS segmentation:
  1. Domain-aligned transmittance+depth occlusion: checks occlusion strictly in
     the rendering domain from which each view's SAM mask was segmented
     (full_scene for Query; coarse.ply for supplemental views), requiring both
     foreground transmittance extinction and strict closer-surface depth.
  2. Upstream hidden-background / visual-hull filtering: removes Gaussians in
     F_0 that slipped through coarse continuous voting while buried beneath
     full-scene background surfaces (Clause A1: low full-scene FG visibility +
     Query-occluded exterior leakage; Clause A2: oversized >=3x Query-occluded
     spikes leaking >85% outside Query), as well as buried single-view (Clause B)
     and >=2-view unoccluded visual-hull violators (Clause C).
"""

from __future__ import annotations

from time import perf_counter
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
    _render_pixel_contributions,
    frustum_visible_mask,
)
from seg_utils.view_curation import (
    DEFAULT_TRAIN_MAX_DIM,
    get_observation_camera,
    scale_camera_spec,
)


class SubsetGaussianView:
    """Lightweight read-only view over a subset of GaussianModel rows."""

    def __init__(
        self,
        model: Any,
        row_ids: np.ndarray,
        *,
        scales: torch.Tensor | None = None,
        opacities: torch.Tensor | None = None,
        xyz: torch.Tensor | None = None,
    ) -> None:
        device = model.get_xyz.device
        idx = torch.as_tensor(row_ids, dtype=torch.long, device=device)
        self._xyz = (
            model.get_xyz.detach()[idx]
            if xyz is None
            else xyz.to(device=device, dtype=torch.float32)
        )
        self._rot = model.get_rotation.detach()[idx]
        self._scales = (
            model.get_scaling.detach()[idx]
            if scales is None
            else scales.to(device=device, dtype=torch.float32)
        )
        self._opacity = (
            model.get_opacity.detach()[idx]
            if opacities is None
            else opacities.to(device=device, dtype=torch.float32)
        )
        self._features = model.get_features.detach()[idx]
        self.max_sh_degree = int(model.max_sh_degree)

    @property
    def get_xyz(self) -> torch.Tensor:
        return self._xyz

    @property
    def get_rotation(self) -> torch.Tensor:
        return self._rot

    @property
    def get_scaling(self) -> torch.Tensor:
        return self._scales

    @property
    def get_opacity(self) -> torch.Tensor:
        return self._opacity

    @property
    def get_features(self) -> torch.Tensor:
        return self._features


def render_depth_and_alpha(
    model: Any,
    row_ids: np.ndarray,
    camera: CameraSpec,
    *,
    prepared: PreparedSceneArrays | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render expected depth and alpha for a subset of Gaussians via gsplat ED."""
    h, w = camera.height, camera.width
    if len(row_ids) == 0:
        return (
            np.full((h, w), np.inf, dtype=np.float32),
            np.zeros((h, w), dtype=np.float32),
        )

    scene = prepared if prepared is not None else PreparedSceneArrays.from_model(model)
    device = scene.xyz.device
    W = torch.as_tensor(camera.world_to_camera, dtype=torch.float32, device=device)
    K = torch.as_tensor(camera.intrinsics, dtype=torch.float32, device=device)
    with torch.no_grad():
        idx = torch.as_tensor(row_ids, dtype=torch.long, device=device)
        if len(idx) > FRUSTUM_CULL_MIN_GAUSSIANS:
            vis = scene.alive[idx] & frustum_visible_mask(
                scene.xyz[idx],
                scene.scales_max[idx],
                W,
                K,
                w,
                h,
                camera.znear,
                camera.zfar,
            )
            idx = idx[vis]
            if len(idx) == 0:
                return (
                    np.full((h, w), np.inf, dtype=np.float32),
                    np.zeros((h, w), dtype=np.float32),
                )
        xyz = scene.xyz[idx]
        rot = scene.rot[idx]
        scales = scene.scales[idx]
        opacities = scene.opacity[idx]
        dummy = torch.zeros((len(idx), 1), dtype=torch.float32, device=device)

        depth_t, alpha_t, _ = rasterization(
            xyz,
            rot,
            scales,
            opacities,
            dummy,
            W[None],
            K[None],
            w,
            h,
            near_plane=camera.znear,
            far_plane=camera.zfar,
            packed=True,
            render_mode="ED",
        )
    depth = depth_t[0, ..., 0].cpu().numpy().astype(np.float32)
    alpha = alpha_t[0, ..., 0].clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
    return depth, alpha


def render_domain_fg_prob(
    domain_model: Any,
    fg_mask_domain: np.ndarray,
    camera: CameraSpec,
    *,
    prepared: PreparedSceneArrays | None = None,
) -> np.ndarray:
    """Render semantic foreground probability in a given model domain."""
    scene = prepared if prepared is not None else PreparedSceneArrays.from_model(domain_model)
    device = scene.xyz.device
    W = torch.as_tensor(camera.world_to_camera, dtype=torch.float32, device=device)
    K = torch.as_tensor(camera.intrinsics, dtype=torch.float32, device=device)
    with torch.no_grad():
        labels = torch.as_tensor(fg_mask_domain, dtype=torch.float32, device=device)[:, None]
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
                rot = scene.rot[vis_idx]
                scales = scene.scales[vis_idx]
                opacities = scene.opacity[vis_idx]
                labels_v = labels[vis_idx]
            else:
                xyz = scene.xyz
                rot = scene.rot
                scales = scene.scales
                opacities = scene.opacity
                labels_v = labels
        else:
            xyz = scene.xyz
            rot = scene.rot
            scales = scene.scales
            opacities = scene.opacity
            labels_v = labels
        pix, _, _ = rasterization(
            xyz,
            rot,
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
    return pix[0, ..., 0].clamp(0.0, 1.0).cpu().numpy().astype(np.float32)


def compute_domain_occlusion(
    domain_model: Any,
    fg_ids_domain: np.ndarray,
    bg_ids_domain: np.ndarray,
    fg_mask_domain: np.ndarray,
    camera: CameraSpec,
    support_radius: float,
    *,
    fg_alpha_min: float = 0.15,
    occ_alpha_min: float = 0.40,
    prob_ratio_max: float = 0.35,
    prepared: PreparedSceneArrays | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify pixels where non-foreground geometry in domain_model occludes the foreground."""
    if prepared is not None:
        model_arg: Any = prepared
    elif isinstance(domain_model, PreparedSceneArrays):
        model_arg = domain_model
    elif hasattr(domain_model, "get_xyz"):
        model_arg = PreparedSceneArrays.from_model(domain_model)
    else:
        model_arg = domain_model

    std_depth, std_alpha = render_depth_and_alpha(model_arg, fg_ids_domain, camera)
    if len(bg_ids_domain) == 0:
        return np.zeros_like(std_alpha, dtype=bool), std_alpha, std_depth

    occ_depth, occ_alpha = render_depth_and_alpha(model_arg, bg_ids_domain, camera)
    dom_prob = render_domain_fg_prob(model_arg, fg_mask_domain, camera)
    margin = max(0.01 * float(support_radius), 1e-3)

    occluded = (
        (std_alpha > fg_alpha_min)
        & (dom_prob < prob_ratio_max * std_alpha)
        & (occ_alpha > occ_alpha_min)
        & (occ_depth + margin < std_depth)
    )
    return occluded, std_alpha, std_depth


def filter_hidden_background(
    full_model: Any,
    coarse_model: Any,
    fg_pool_indices: np.ndarray,
    fg_global_indices: np.ndarray,
    fit_observations: list[Any],
    query_camera_id: str,
    masks_by_id: dict[str, ThreeZoneMask],
    support_radius: float,
    *,
    max_dim: int = DEFAULT_TRAIN_MAX_DIM,
    fin_max: float = 0.05,
    spill_ratio_min: float = 0.85,
    spill_mass_min: float = 1.0,
    query_occ_ratio_max: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Strip buried background and hull-violating floaters via a single unified spill pass."""
    t0 = perf_counter()
    cur_pool = np.asarray(fg_pool_indices, dtype=np.int64).copy()
    cur_ids = np.asarray(fg_global_indices, dtype=np.int64).copy()
    initial_count = int(len(cur_ids))
    if initial_count <= 1 or not fit_observations:
        return (
            cur_pool,
            cur_ids,
            {
                "enabled": True,
                "policy": "unified_1pass",
                "initial": initial_count,
                "kept": initial_count,
                "removed": 0,
                "passes_run": 0,
                "seconds": round(perf_counter() - t0, 3),
            },
        )

    n_full = len(full_model.get_xyz)
    n_coarse = len(coarse_model.get_xyz)

    scaled_views: list[tuple[bool, Any, ThreeZoneMask]] = []
    q_col = 0
    for idx_v, obs in enumerate(fit_observations):
        is_q = obs.camera_id == query_camera_id
        if is_q:
            q_col = idx_v
        cam = scale_camera_spec(get_observation_camera(obs), max_dim)
        tz = masks_by_id[obs.camera_id].resize(cam.width, cam.height)
        scaled_views.append((is_q, cam, tz))

    num_fit = len(scaled_views)
    prepared_full = PreparedSceneArrays.from_model(full_model)
    prepared_coarse = PreparedSceneArrays.from_model(coarse_model)
    # Full-scene legitimate foreground evidence across fit views (computed once).
    all_full_in = np.zeros(initial_count, dtype=np.float32)
    q_full_vis = np.zeros(initial_count, dtype=np.float32)
    for is_q, cam, tz in scaled_views:
        allowed = tz.allowed_foreground.astype(np.float32)
        if is_q:
            ones = np.ones((cam.height, cam.width), dtype=np.float32)
            w_f = np.stack([allowed, ones], axis=-1)
            c_f = _render_pixel_contributions(
                prepared_full, cam, w_f
            ).detach().cpu().numpy()
            all_full_in += c_f[cur_ids, 0]
            q_full_vis = c_f[cur_ids, 1]
        else:
            w_f = allowed[..., None]
            c_f = _render_pixel_contributions(
                prepared_full, cam, w_f
            ).detach().cpu().numpy()
            all_full_in += c_f[cur_ids, 0]

    # Single standalone foreground render pass with domain-occlusion-exempt negative masks.
    coarse_fg_mask = np.zeros(n_coarse, dtype=bool)
    coarse_fg_mask[cur_pool] = True
    coarse_bg_ids = np.flatnonzero(~coarse_fg_mask)
    fg_sub = SubsetGaussianView(full_model, cur_ids)
    prepared_fg = PreparedSceneArrays.from_model(fg_sub)

    v_std_in = np.zeros((initial_count, num_fit), dtype=np.float32)
    v_std_out = np.zeros((initial_count, num_fit), dtype=np.float32)
    v_std_vis = np.zeros((initial_count, num_fit), dtype=np.float32)
    v_allows_neg = np.zeros(num_fit, dtype=bool)

    for vi, (is_q, cam, tz) in enumerate(scaled_views):
        v_allows_neg[vi] = tz.allows_negative
        allowed = tz.allowed_foreground.astype(np.float32)
        if is_q:
            neg_eff = tz.negative.astype(np.float32)
        else:
            occ, _, _ = compute_domain_occlusion(
                prepared_coarse,
                cur_pool,
                coarse_bg_ids,
                coarse_fg_mask,
                cam,
                support_radius,
            )
            neg_eff = (tz.negative & ~occ).astype(np.float32)
        ones = np.ones((cam.height, cam.width), dtype=np.float32)
        w_std = np.stack([allowed, neg_eff, ones], axis=-1)
        c_std = _render_pixel_contributions(prepared_fg, cam, w_std).detach().cpu().numpy()
        v_std_in[:, vi] = c_std[:, 0]
        v_std_out[:, vi] = c_std[:, 1]
        v_std_vis[:, vi] = c_std[:, 2]

    all_std_vis = v_std_vis.sum(axis=1)
    fin_frac = all_full_in / np.maximum(all_std_vis, 1e-6)

    # Unified exterior-spill indicator across negative-eligible fit views.
    spill_hits = np.zeros((initial_count, num_fit), dtype=bool)
    for vi in range(num_fit):
        if not v_allows_neg[vi]:
            continue
        s_in = v_std_in[:, vi]
        s_out = v_std_out[:, vi]
        r_out = s_out / np.maximum(s_in + s_out, 1e-6)
        hit = (s_out >= spill_mass_min) & (r_out >= spill_ratio_min)
        if vi == q_col:
            hit &= q_full_vis < query_occ_ratio_max * v_std_vis[:, vi]
        spill_hits[:, vi] = hit

    n_spill = spill_hits.sum(axis=1)
    hidden_spill = (fin_frac < fin_max) & (n_spill >= 1)
    hull_spill = n_spill >= 2
    drop_mask = hidden_spill | hull_spill
    if drop_mask.all():
        drop_mask[:] = False

    keep = ~drop_mask
    out_pool = cur_pool[keep]
    out_ids = cur_ids[keep]
    info = {
        "enabled": True,
        "policy": "unified_1pass",
        "initial": initial_count,
        "kept": int(len(out_ids)),
        "removed": int(drop_mask.sum()),
        "hidden_spill_count": int(hidden_spill.sum()),
        "hull_spill_count": int(hull_spill.sum()),
        "passes_run": 1,
        "seconds": round(perf_counter() - t0, 3),
    }
    return out_pool, out_ids, info

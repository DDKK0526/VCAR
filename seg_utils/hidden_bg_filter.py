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
from seg_utils.render_utils import _render_pixel_contributions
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
) -> tuple[np.ndarray, np.ndarray]:
    """Render expected depth and alpha for a subset of Gaussians via gsplat ED."""
    h, w = camera.height, camera.width
    if len(row_ids) == 0:
        return (
            np.full((h, w), np.inf, dtype=np.float32),
            np.zeros((h, w), dtype=np.float32),
        )

    device = model.get_xyz.device
    idx = torch.as_tensor(row_ids, dtype=torch.long, device=device)
    xyz = model.get_xyz.detach()[idx].float()
    rot = model.get_rotation.detach()[idx].float()
    scales = model.get_scaling.detach()[idx].float()
    opacities = model.get_opacity.detach()[idx].reshape(-1).float()
    dummy = torch.zeros((len(idx), 1), dtype=torch.float32, device=device)

    W = torch.as_tensor(camera.world_to_camera, dtype=torch.float32, device=device)[None]
    K = torch.as_tensor(camera.intrinsics, dtype=torch.float32, device=device)[None]
    with torch.no_grad():
        depth_t, alpha_t, _ = rasterization(
            xyz,
            rot,
            scales,
            opacities,
            dummy,
            W,
            K,
            w,
            h,
            near_plane=camera.znear,
            far_plane=camera.zfar,
            render_mode="ED",
        )
    depth = depth_t[0, ..., 0].cpu().numpy().astype(np.float32)
    alpha = alpha_t[0, ..., 0].clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
    return depth, alpha


def render_domain_fg_prob(
    domain_model: Any,
    fg_mask_domain: np.ndarray,
    camera: CameraSpec,
) -> np.ndarray:
    """Render semantic foreground probability in a given model domain."""
    device = domain_model.get_xyz.device
    xyz = domain_model.get_xyz.detach().float()
    rot = domain_model.get_rotation.detach().float()
    scales = domain_model.get_scaling.detach().float()
    opacities = domain_model.get_opacity.detach().reshape(-1).float()
    labels = torch.as_tensor(fg_mask_domain, dtype=torch.float32, device=device)[:, None]

    W = torch.as_tensor(camera.world_to_camera, dtype=torch.float32, device=device)[None]
    K = torch.as_tensor(camera.intrinsics, dtype=torch.float32, device=device)[None]
    with torch.no_grad():
        pix, _, _ = rasterization(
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify pixels where non-foreground geometry in domain_model occludes the foreground."""
    std_depth, std_alpha = render_depth_and_alpha(domain_model, fg_ids_domain, camera)
    if len(bg_ids_domain) == 0:
        return np.zeros_like(std_alpha, dtype=bool), std_alpha, std_depth

    occ_depth, occ_alpha = render_depth_and_alpha(domain_model, bg_ids_domain, camera)
    dom_prob = render_domain_fg_prob(domain_model, fg_mask_domain, camera)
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
    fg_pool_idx: np.ndarray,
    fg_ids: np.ndarray,
    fit_obs: list[Any],
    query_camera_id: str,
    masks_by_id: dict[str, ThreeZoneMask],
    support_radius: float,
    *,
    passes: int = 2,
    max_dimension: int = DEFAULT_TRAIN_MAX_DIM,
    hidden_q_fin_max: float = 0.05,
    hidden_q_out_ratio_min: float = 0.70,
    hidden_q_occ_ratio_max: float = 0.30,
    hidden_q_out_mass_min: float = 0.5,
    spike_q_rel_scale_min: float = 3.0,
    spike_q_out_ratio_min: float = 0.85,
    spike_q_occ_ratio_max: float = 0.10,
    spike_q_out_mass_min: float = 10.0,
    buried_view_fin_max: float = 0.02,
    buried_view_ratio_min: float = 0.95,
    buried_view_mass_min: float = 5.0,
    hull_2v_ratio_min: float = 0.90,
    hull_2v_mass_min: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Strip hidden under-surface background and multi-view visual-hull violators from F_0."""
    t0 = perf_counter()
    cur_pool = np.asarray(fg_pool_idx, dtype=np.int64).copy()
    cur_ids = np.asarray(fg_ids, dtype=np.int64).copy()
    initial_count = len(cur_ids)
    if initial_count <= 1:
        return cur_pool, cur_ids, {
            "enabled": True,
            "initial": initial_count,
            "kept": initial_count,
            "removed": 0,
            "passes": [],
            "seconds": 0.0,
        }

    device = full_model.get_xyz.device
    n_full = len(full_model.get_xyz)
    n_coarse = len(coarse_model.get_xyz)

    scales_full = full_model.get_scaling.detach()[
        torch.as_tensor(cur_ids, dtype=torch.long, device=device)
    ]
    max_scale_orig = scales_full.max(dim=-1).values.cpu().numpy()
    med_scale = max(float(np.median(max_scale_orig)), 1e-6)
    rel_scale_orig = max_scale_orig / med_scale

    scaled_views = []
    q_col = 0
    for idx, obs in enumerate(fit_obs):
        cam = scale_camera_spec(get_observation_camera(obs), max_dimension)
        tz = masks_by_id[obs.camera_id].resize(cam.width, cam.height)
        is_q = obs.camera_id == query_camera_id
        if is_q:
            q_col = idx
        scaled_views.append((is_q, cam, tz))

    num_fit = len(scaled_views)
    orig_ids_t = torch.as_tensor(cur_ids, dtype=torch.long, device=device)

    all_full_in_orig = np.zeros(initial_count, dtype=np.float32)
    q_full_vis_orig = np.zeros(initial_count, dtype=np.float32)
    for is_q, cam, tz in scaled_views:
        weights = np.stack(
            [
                tz.allowed_foreground.astype(np.float32),
                np.ones((cam.height, cam.width), dtype=np.float32),
            ],
            axis=-1,
        )
        contrib = _render_pixel_contributions(full_model, cam, weights)[orig_ids_t]
        vals = contrib.detach().cpu().numpy()
        all_full_in_orig += vals[:, 0]
        if is_q:
            q_full_vis_orig = vals[:, 1]

    active_orig_idx = np.arange(initial_count, dtype=np.int64)
    pass_logs: list[dict[str, int]] = []

    for pass_num in range(1, max(1, passes) + 1):
        n_cur = len(cur_ids)
        if n_cur <= 1:
            break

        full_fg_mask = np.zeros(n_full, dtype=bool)
        full_fg_mask[cur_ids] = True
        full_bg_ids = np.flatnonzero(~full_fg_mask)

        coarse_fg_mask = np.zeros(n_coarse, dtype=bool)
        coarse_fg_mask[cur_pool] = True
        coarse_bg_ids = np.flatnonzero(~coarse_fg_mask)

        fg_sub = SubsetGaussianView(full_model, cur_ids)

        v_std_in = np.zeros((n_cur, num_fit), dtype=np.float32)
        v_std_out_raw = np.zeros((n_cur, num_fit), dtype=np.float32)
        v_std_out_dom = np.zeros((n_cur, num_fit), dtype=np.float32)
        v_std_vis = np.zeros((n_cur, num_fit), dtype=np.float32)
        v_allows_neg = np.zeros(num_fit, dtype=bool)

        for vi, (is_q, cam, tz) in enumerate(scaled_views):
            v_allows_neg[vi] = tz.allows_negative
            if is_q:
                occ, _, _ = compute_domain_occlusion(
                    full_model, cur_ids, full_bg_ids, full_fg_mask, cam, support_radius
                )
            else:
                occ, _, _ = compute_domain_occlusion(
                    coarse_model,
                    cur_pool,
                    coarse_bg_ids,
                    coarse_fg_mask,
                    cam,
                    support_radius,
                )

            allowed = tz.allowed_foreground.astype(np.float32)
            neg_raw = tz.negative.astype(np.float32)
            neg_dom = (tz.negative & ~occ).astype(np.float32)
            ones = np.ones((cam.height, cam.width), dtype=np.float32)

            w_std = np.stack([allowed, neg_raw, neg_dom, ones], axis=-1)
            c_std = (
                _render_pixel_contributions(fg_sub, cam, w_std).detach().cpu().numpy()
            )
            v_std_in[:, vi] = c_std[:, 0]
            v_std_out_raw[:, vi] = c_std[:, 1]
            v_std_out_dom[:, vi] = c_std[:, 2]
            v_std_vis[:, vi] = c_std[:, 3]

        all_full_in = all_full_in_orig[active_orig_idx]
        q_full_vis = q_full_vis_orig[active_orig_idx]
        rel_scale = rel_scale_orig[active_orig_idx]
        all_std_vis = v_std_vis.sum(axis=1)
        fin_frac = all_full_in / np.maximum(all_std_vis, 1e-6)

        q_in = v_std_in[:, q_col]
        q_out = v_std_out_raw[:, q_col]
        q_sv = v_std_vis[:, q_col]
        q_out_ratio = q_out / np.maximum(q_in + q_out, 1e-6)
        clause_a1 = (
            (fin_frac < hidden_q_fin_max)
            & (q_out_ratio > hidden_q_out_ratio_min)
            & (q_full_vis < hidden_q_occ_ratio_max * q_sv)
            & (q_out >= hidden_q_out_mass_min)
        )

        clause_a2 = (
            (rel_scale >= spike_q_rel_scale_min)
            & (q_out_ratio > spike_q_out_ratio_min)
            & (q_full_vis < spike_q_occ_ratio_max * q_sv)
            & (q_out >= spike_q_out_mass_min)
        )

        neg_cols = np.flatnonzero(v_allows_neg)
        if len(neg_cols):
            s_in = v_std_in[:, neg_cols]
            s_out = v_std_out_dom[:, neg_cols]
            s_tot = np.maximum(s_in + s_out, 1e-6)
            bad_b = (s_out >= buried_view_mass_min) & (
                s_out >= buried_view_ratio_min * s_tot
            )
            clause_b = (fin_frac < buried_view_fin_max) & (bad_b.sum(axis=1) >= 1)

            bad_c = (s_out >= hull_2v_mass_min) & (s_out >= hull_2v_ratio_min * s_tot)
            clause_c = bad_c.sum(axis=1) >= 2
        else:
            clause_b = np.zeros(n_cur, dtype=bool)
            clause_c = np.zeros(n_cur, dtype=bool)

        drop_mask = clause_a1 | clause_a2 | clause_b | clause_c
        if drop_mask.all():
            drop_mask[:] = False

        n_drop = int(drop_mask.sum())
        pass_logs.append(
            {
                "pass": pass_num,
                "removed": n_drop,
                "clause_a1": int(clause_a1.sum()),
                "clause_a2": int(clause_a2.sum()),
                "clause_b": int(clause_b.sum()),
                "clause_c": int(clause_c.sum()),
            }
        )
        if n_drop == 0:
            break

        keep = ~drop_mask
        cur_pool = cur_pool[keep]
        cur_ids = cur_ids[keep]
        active_orig_idx = active_orig_idx[keep]

    info = {
        "enabled": True,
        "initial": int(initial_count),
        "kept": int(len(cur_ids)),
        "removed": int(initial_count - len(cur_ids)),
        "passes_run": len(pass_logs),
        "passes": pass_logs,
        "seconds": round(perf_counter() - t0, 3),
    }
    return cur_pool, cur_ids, info

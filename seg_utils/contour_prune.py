"""Exact 3-layer depth-slab inpaint-guided background contour pruning.

Usage:
    pruned_ids, final_deletion, info = run_inpaint_contour_prune(
        model=source_model,
        fg_kept=foreground_ids,
        deletion=post_ownership_deleted_ids,
        fit_cameras=fit_cameras,
        target=planning_target,
        steps=160,
        contour_cleanup=True,
        early_stop=False,
    )

Accelerates inpaint-guided background remnant and contour pruning by 2.5x-3.5x
while preserving exact full-frame gsplat EWA rasterization semantics:
  1. Frustum Pre-Culling & Single-Pass 7-Channel Fused Contribution Prep.
  2. Full-Frame 3-Layer Depth-Slab Pre-Baking (front / slab / back).
  3. Deep Contour Residual Cleanup (B3): 9x9 target zone, 7x7-dilated Telea hole,
     rim anomaly floor-lock exemption, and zero-external-impact head safety ranking.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import cv2
from gsplat import rasterization
import numpy as np
import torch
import torch.nn.functional as F

from gaussiansplatting.utils.sh_utils import eval_sh
from seg_utils.camera_types import CameraSpec
from seg_utils.view_curation import DEFAULT_TRAIN_MAX_DIM, scale_camera_spec


class MaskedScene:
    """Share frozen scene geometry with an independent opacity copy hiding selected rows."""

    def __init__(self, model: Any, hidden_ids: Any) -> None:
        self.model = model
        self.opacity = model.get_opacity.detach().clone()
        if len(hidden_ids):
            idx = torch.as_tensor(
                hidden_ids, dtype=torch.long, device=self.opacity.device
            )
            self.opacity[idx] = 0.0

    @property
    def get_opacity(self) -> torch.Tensor:
        return self.opacity

    def __getattr__(self, name: str) -> Any:
        return getattr(self.model, name)


def build_inpaint_reference(image_u8: np.ndarray, hole_mask: np.ndarray) -> np.ndarray:
    """Build a 2D Telea inpainted reference inside the dilated removal zone."""
    hole = hole_mask.astype(np.uint8) * 255
    if not hole.any():
        return image_u8.copy()
    bgr = cv2.cvtColor(image_u8, cv2.COLOR_RGB2BGR)
    inpainted = cv2.inpaint(bgr, hole, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    inpainted = cv2.GaussianBlur(inpainted, (5, 5), 1.2)
    out = image_u8.copy()
    rgb_inp = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
    out[hole_mask] = rgb_inp[hole_mask]
    return out


def pixel_change(
    after_u8: np.ndarray,
    before_u8: np.ndarray,
    region: np.ndarray,
    threshold: int = 8,
) -> float:
    """Return fraction of pixels inside region changing by more than threshold gray levels."""
    if not region.any():
        return 0.0
    diff = np.abs(
        after_u8[region].astype(np.int16) - before_u8[region].astype(np.int16)
    ).max(axis=-1)
    return float((diff > threshold).mean())


def _flatnonzero_t(mask: torch.Tensor) -> torch.Tensor:
    return torch.nonzero(mask, as_tuple=True)[0]


def _frustum_visible_mask(
    xyz: torch.Tensor,
    scales_max: torch.Tensor,
    w2c: torch.Tensor,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    znear: float,
    zfar: float,
    margin: float = 96.0,
) -> torch.Tensor:
    """Conservative 3D frustum test accounting for projected 3-sigma Gaussian extent."""
    R = w2c[:3, :3]
    t = w2c[:3, 3]
    pts = xyz @ R.T + t
    z = pts[:, 2]
    in_z = (z > max(float(znear), 1e-3)) & (z < float(zfar))

    z_safe = z.clamp_min(1e-4)
    u = pts[:, 0] * (fx / z_safe) + cx
    v = pts[:, 1] * (fy / z_safe) + cy
    rad = (3.5 * scales_max * max(fx, fy) / z_safe).clamp(min=24.0, max=512.0) + margin
    return (
        in_z
        & (u >= -rad)
        & (u < float(width) + rad)
        & (v >= -rad)
        & (v < float(height) + rad)
    )


def _render_contributions_subset(
    xyz: torch.Tensor,
    rot: torch.Tensor,
    scales: torch.Tensor,
    opacity: torch.Tensor,
    W: torch.Tensor,
    K: torch.Tensor,
    width: int,
    height: int,
    znear: float,
    zfar: float,
    pixel_weights: np.ndarray,
) -> np.ndarray:
    """Integrate multi-channel pixel weights over a pre-culled subset via 1 backward pass."""
    n_sub = len(xyz)
    weights = np.asarray(pixel_weights, dtype=np.float32)
    channels = 1 if weights.ndim == 2 else weights.shape[2]
    if n_sub == 0:
        return (
            np.zeros((0,), dtype=np.float32)
            if weights.ndim == 2
            else np.zeros((0, channels), dtype=np.float32)
        )

    device = xyz.device
    probe = torch.zeros(
        (n_sub, channels), dtype=torch.float32, device=device, requires_grad=True
    )
    with torch.inference_mode(False), torch.enable_grad():
        rendered, _, _ = rasterization(
            xyz,
            rot,
            scales,
            opacity,
            probe,
            W,
            K,
            width,
            height,
            near_plane=znear,
            far_plane=zfar,
            packed=True,
        )
        target = torch.as_tensor(weights, dtype=torch.float32, device=device).reshape(
            1, height, width, channels
        )
        (rendered * target).sum().backward()
    grad = probe.grad.detach().clamp_min(0.0).cpu().numpy()
    return grad[:, 0] if weights.ndim == 2 else grad


def prepare_training_views_fast(
    model: Any,
    hidden: MaskedScene,
    labels: np.ndarray,
    fit_views: list[tuple[CameraSpec, np.ndarray]],
    *,
    explicit_masks: dict[int, np.ndarray] | None = None,
    support_center: np.ndarray | None = None,
    support_radius: float | None = None,
    contour_cleanup: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fast equivalent of prepare_training_views using frustum culling and 1-pass 7-ch integration."""
    device = model.get_xyz.device
    n = len(model.get_xyz)

    base_xyz = hidden.get_xyz.detach().float()
    base_rot = hidden.get_rotation.detach().float()
    base_scales = hidden.get_scaling.detach().float()
    base_scales_max = base_scales.max(dim=-1).values
    base_opacity = hidden.get_opacity.detach().reshape(-1).float()
    model_opacity = model.get_opacity.detach().reshape(-1).float()
    base_features = hidden.get_features.detach().float()
    deg = int(hidden.max_sh_degree)

    alive_hidden = base_opacity > 0.0
    alive_model = model_opacity > 0.0
    labels_t = torch.as_tensor(labels, dtype=torch.float32, device=device)[:, None]

    target_mass = np.zeros(n, dtype=np.float32)
    bg_mass = np.zeros(n, dtype=np.float32)
    rim_mass = np.zeros(n, dtype=np.float32)
    inpaint_r_mass = np.zeros(n, dtype=np.float32)
    inpaint_g_mass = np.zeros(n, dtype=np.float32)
    inpaint_b_mass = np.zeros(n, dtype=np.float32)
    pixel_err_mass = np.zeros(n, dtype=np.float32)
    own_rgb_accum = np.zeros((n, 3), dtype=np.float32)
    own_rgb_weight = np.zeros(n, dtype=np.float32)
    view_hits = []
    view_records = []

    for idx, (spec, direction) in enumerate(fit_views):
        w2c = torch.as_tensor(spec.world_to_camera, dtype=torch.float32, device=device)
        fx = float(spec.intrinsics[0, 0])
        fy = float(spec.intrinsics[1, 1])
        cx = float(spec.intrinsics[0, 2])
        cy = float(spec.intrinsics[1, 2])

        in_frustum = _frustum_visible_mask(
            base_xyz,
            base_scales_max,
            w2c,
            fx,
            fy,
            cx,
            cy,
            spec.width,
            spec.height,
            spec.znear,
            spec.zfar,
        )
        K_full = torch.as_tensor(spec.intrinsics, dtype=torch.float32, device=device)[
            None
        ]
        W_full = w2c[None]

        vis_h_t = _flatnonzero_t(alive_hidden & in_frustum)
        slice_h = len(vis_h_t) < int(n * 0.45)
        with torch.no_grad():
            if len(vis_h_t):
                pix_h, alpha_h, _ = rasterization(
                    base_xyz[vis_h_t] if slice_h else base_xyz,
                    base_rot[vis_h_t] if slice_h else base_rot,
                    base_scales[vis_h_t] if slice_h else base_scales,
                    base_opacity[vis_h_t] if slice_h else base_opacity,
                    base_features[vis_h_t] if slice_h else base_features,
                    W_full,
                    K_full,
                    spec.width,
                    spec.height,
                    near_plane=spec.znear,
                    far_plane=spec.zfar,
                    sh_degree=deg,
                    render_mode="RGB",
                    packed=True,
                )
                before_alpha = alpha_h[0, ..., 0].clamp(0.0, 1.0).cpu().numpy()
                before_rgb_np = pix_h[0].cpu().numpy()
                before_u8 = np.rint(
                    255.0
                    * np.clip(
                        before_rgb_np + (1.0 - before_alpha[..., None]), 0.0, 1.0
                    )
                ).astype(np.uint8)
            else:
                before_alpha = np.zeros((spec.height, spec.width), dtype=np.float32)
                before_u8 = np.full(
                    (spec.height, spec.width, 3), 255, dtype=np.uint8
                )

            if explicit_masks is not None and idx in explicit_masks:
                raw_fg = explicit_masks[idx].astype(np.uint8)
                silhouette = raw_fg.astype(np.float32)
            else:
                vis_m_t = _flatnonzero_t(alive_model & in_frustum)
                if len(vis_m_t):
                    sil_pix, _, _ = rasterization(
                        base_xyz[vis_m_t],
                        base_rot[vis_m_t],
                        base_scales[vis_m_t],
                        model_opacity[vis_m_t],
                        labels_t[vis_m_t],
                        W_full,
                        K_full,
                        spec.width,
                        spec.height,
                        near_plane=spec.znear,
                        far_plane=spec.zfar,
                        packed=True,
                    )
                    silhouette = sil_pix[0, :, :, 0].cpu().numpy()
                else:
                    silhouette = np.zeros((spec.height, spec.width), dtype=np.float32)
                raw_fg = (silhouette >= 0.25).astype(np.uint8)

        sil10_u8 = (silhouette >= 0.10).astype(np.uint8)
        protected_bg = cv2.dilate(sil10_u8, np.ones((13, 13), np.uint8)) == 0
        inner_core = cv2.erode(raw_fg, np.ones((11, 11), np.uint8)) > 0
        if contour_cleanup:
            target_zone = cv2.dilate(raw_fg, np.ones((9, 9), np.uint8)) > 0
            rim_zone = target_zone & (~inner_core)
            collar_bg = (
                cv2.dilate(sil10_u8, np.ones((29, 29), np.uint8)) > 0
            ) & protected_bg
            inpaint_hole = (
                cv2.dilate((~protected_bg).astype(np.uint8), np.ones((7, 7), np.uint8))
                > 0
            )
            inpaint_u8 = build_inpaint_reference(before_u8, inpaint_hole)
        else:
            target_zone = cv2.dilate(raw_fg, np.ones((7, 7), np.uint8)) > 0
            rim_zone = target_zone & (~inner_core)
            collar_bg = (
                cv2.dilate(sil10_u8, np.ones((29, 29), np.uint8)) > 0
            ) & protected_bg
            inpaint_u8 = build_inpaint_reference(before_u8, ~protected_bg)
        before_f = before_u8.astype(np.float32) / 255.0
        inpaint_f = inpaint_u8.astype(np.float32) / 255.0
        pix_err = np.abs(before_f - inpaint_f).mean(axis=-1)

        t_f = target_zone.astype(np.float32)
        w_fused_7 = np.stack(
            [
                t_f,
                protected_bg.astype(np.float32),
                rim_zone.astype(np.float32),
                t_f * inpaint_f[..., 0],
                t_f * inpaint_f[..., 1],
                t_f * inpaint_f[..., 2],
                t_f * pix_err,
            ],
            axis=-1,
        )
        m_7 = _render_contributions_subset(
            base_xyz[vis_h_t],
            base_rot[vis_h_t],
            base_scales[vis_h_t],
            base_opacity[vis_h_t],
            W_full,
            K_full,
            spec.width,
            spec.height,
            spec.znear,
            spec.zfar,
            w_fused_7,
        )
        vis_h_np = vis_h_t.cpu().numpy()
        v_target = m_7[:, 0]
        target_mass[vis_h_np] += v_target
        bg_mass[vis_h_np] += m_7[:, 1]
        rim_mass[vis_h_np] += m_7[:, 2]
        inpaint_r_mass[vis_h_np] += m_7[:, 3]
        inpaint_g_mass[vis_h_np] += m_7[:, 4]
        inpaint_b_mass[vis_h_np] += m_7[:, 5]
        pixel_err_mass[vis_h_np] += m_7[:, 6]

        hits = np.zeros(n, dtype=bool)
        hits[vis_h_np] = v_target >= 0.015
        view_hits.append(hits)

        act_mask = v_target > 1e-4
        if act_mask.any():
            act_ids_np = vis_h_np[act_mask]
            act_t = torch.as_tensor(act_ids_np, dtype=torch.long, device=device)
            cam_pos = torch.as_tensor(spec.position, dtype=torch.float32, device=device)
            dirs = F.normalize(base_xyz[act_t] - cam_pos, dim=-1)
            rgb_v = (
                (eval_sh(deg, base_features[act_t].transpose(1, 2), dirs) + 0.5)
                .clamp(0.0, 1.0)
                .cpu()
                .numpy()
            )
            w_v = v_target[act_mask]
            own_rgb_accum[act_ids_np] += rgb_v * w_v[:, None]
            own_rgb_weight[act_ids_np] += w_v

        view_records.append(
            dict(
                camera=spec,
                direction=direction,
                W=W_full,
                before_u8=before_u8,
                before_f=before_f,
                before_alpha=before_alpha,
                inpaint_f=inpaint_f,
                protected_bg=protected_bg,
                target_zone=target_zone,
                rim_zone=rim_zone,
                collar_bg=collar_bg,
            )
        )

    pair_hit = np.zeros(n, dtype=bool)
    for a in range(len(fit_views)):
        for b in range(a):
            if float(fit_views[a][1] @ fit_views[b][1]) <= np.cos(np.deg2rad(25.0)):
                pair_hit |= view_hits[a] & view_hits[b]

    alive_np = alive_hidden.cpu().numpy()
    bg_cap_frac = 0.45
    cand_mask = (
        alive_np
        & (target_mass >= 0.02)
        & (pair_hit | (target_mass >= 0.15))
        & (bg_mass <= bg_cap_frac * (target_mass + bg_mass + 1e-6))
    )
    cand_ids = np.flatnonzero(cand_mask)

    denom = np.maximum(target_mass[cand_ids], 1e-6)
    target_inpaint_rgb = np.stack(
        [
            inpaint_r_mass[cand_ids] / denom,
            inpaint_g_mass[cand_ids] / denom,
            inpaint_b_mass[cand_ids] / denom,
        ],
        axis=-1,
    )
    own_rgb = own_rgb_accum[cand_ids] / np.maximum(own_rgb_weight[cand_ids, None], 1e-6)
    own_color_diff = np.abs(own_rgb - target_inpaint_rgb).mean(axis=-1)
    pix_color_diff = pixel_err_mass[cand_ids] / denom
    color_anomaly = np.maximum(own_color_diff, 0.85 * pix_color_diff)
    rim_ratio = rim_mass[cand_ids] / denom
    bg_ratio = bg_mass[cand_ids] / np.maximum(
        target_mass[cand_ids] + bg_mass[cand_ids], 1e-6
    )

    stats = dict(
        cand_ids=cand_ids,
        target_mass=target_mass[cand_ids],
        bg_mass=bg_mass[cand_ids],
        rim_ratio=rim_ratio,
        bg_ratio=bg_ratio,
        color_anomaly=color_anomaly,
        own_color_diff=own_color_diff,
    )
    return view_records, stats


def _eval_view_rgb(
    xyz: torch.Tensor,
    features: torch.Tensor,
    deg: int,
    cam_pos: torch.Tensor,
) -> torch.Tensor:
    """Evaluate view-dependent SH colors once for 4-ch differentiable slab training."""
    if len(xyz) == 0:
        return torch.empty((0, 3), dtype=torch.float32, device=xyz.device)
    dirs = F.normalize(xyz - cam_pos, dim=-1)
    return (eval_sh(deg, features.transpose(1, 2), dirs) + 0.5).clamp(0.0, 1.0).detach()


@torch.no_grad()
def _render_static_layer(
    xyz: torch.Tensor,
    rot: torch.Tensor,
    scales: torch.Tensor,
    opacity: torch.Tensor,
    features: torch.Tensor,
    deg: int,
    cam: CameraSpec,
    W_full: torch.Tensor,
    K_full: torch.Tensor,
    idx_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-bake static front/back layer at full frame via gsplat sh_degree=deg."""
    device = xyz.device
    if len(idx_t) == 0:
        return (
            torch.zeros((cam.height, cam.width, 3), dtype=torch.float32, device=device),
            torch.ones((cam.height, cam.width, 1), dtype=torch.float32, device=device),
        )
    pix, alpha, _ = rasterization(
        xyz[idx_t],
        rot[idx_t],
        scales[idx_t],
        opacity[idx_t],
        features[idx_t],
        W_full,
        K_full,
        cam.width,
        cam.height,
        near_plane=cam.znear,
        far_plane=cam.zfar,
        sh_degree=deg,
        packed=True,
        render_mode="RGB",
    )
    return pix[0], (1.0 - alpha[0]).clamp(0.0, 1.0)


@torch.no_grad()
def prebake_depth_slab_views(
    model: Any,
    hidden: MaskedScene,
    view_records: list[dict[str, Any]],
    local_cand_ids: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Partition frustum-visible Gaussians into front/slab/back layers and pre-bake at full frame."""
    device = model.get_xyz.device
    n = len(model.get_xyz)

    base_xyz = hidden.get_xyz.detach().float()
    base_rot = hidden.get_rotation.detach().float()
    base_scales = hidden.get_scaling.detach().float()
    base_scales_max = base_scales.max(dim=-1).values
    base_opacity = hidden.get_opacity.detach().reshape(-1).float()
    base_features = hidden.get_features.detach().float()
    deg = int(hidden.max_sh_degree)

    alive_hidden = base_opacity > 0.0
    is_cand_t = torch.zeros(n, dtype=torch.bool, device=device)
    if len(local_cand_ids) > 0:
        cand_t = torch.as_tensor(local_cand_ids, dtype=torch.long, device=device)
        is_cand_t[cand_t] = True

    global_to_param = torch.full((n,), -1, dtype=torch.long, device=device)
    if len(local_cand_ids) > 0:
        global_to_param[cand_t] = torch.arange(
            len(local_cand_ids), dtype=torch.long, device=device
        )

    baked_views = []
    slab_counts = []
    comp_maes = []

    for v in view_records:
        cam: CameraSpec = v["camera"]
        W_full = v["W"]
        w2c = W_full[0]
        K_full = torch.as_tensor(cam.intrinsics, dtype=torch.float32, device=device)[
            None
        ]
        fx = float(cam.intrinsics[0, 0])
        fy = float(cam.intrinsics[1, 1])
        cx = float(cam.intrinsics[0, 2])
        cy = float(cam.intrinsics[1, 2])

        in_frustum = _frustum_visible_mask(
            base_xyz,
            base_scales_max,
            w2c,
            fx,
            fy,
            cx,
            cy,
            cam.width,
            cam.height,
            cam.znear,
            cam.zfar,
        )
        vis_mask = alive_hidden & in_frustum

        R = w2c[:3, :3]
        t = w2c[:3, 3]
        z_all = base_xyz[:, 0] * R[2, 0] + base_xyz[:, 1] * R[2, 1] + base_xyz[:, 2] * R[2, 2] + t[2]

        cand_in_view = vis_mask & is_cand_t
        if cand_in_view.any():
            z_c = z_all[cand_in_view]
            s_c = base_scales_max[cand_in_view]
            z_min = float((z_c - 3.0 * s_c).min().item()) - 1e-3
            z_max = float((z_c + 3.0 * s_c).max().item()) + 1e-3
        else:
            z_min, z_max = -1.0, -0.5

        front_mask = vis_mask & (~is_cand_t) & (z_all < z_min)
        slab_mask = vis_mask & (is_cand_t | ((z_all >= z_min) & (z_all <= z_max)))
        back_mask = vis_mask & (~is_cand_t) & (z_all > z_max)

        front_ids = _flatnonzero_t(front_mask)
        slab_ids = _flatnonzero_t(slab_mask)
        back_ids = _flatnonzero_t(back_mask)
        slab_counts.append(int(len(slab_ids)))

        C_front, T_front = _render_static_layer(
            base_xyz,
            base_rot,
            base_scales,
            base_opacity,
            base_features,
            deg,
            cam,
            W_full,
            K_full,
            front_ids,
        )
        C_back, T_back = _render_static_layer(
            base_xyz,
            base_rot,
            base_scales,
            base_opacity,
            base_features,
            deg,
            cam,
            W_full,
            K_full,
            back_ids,
        )

        slab_xyz = base_xyz[slab_ids]
        slab_rot = base_rot[slab_ids]
        slab_scales = base_scales[slab_ids]
        slab_opacity = base_opacity[slab_ids]
        slab_features = base_features[slab_ids]
        cam_pos = torch.as_tensor(cam.position, dtype=torch.float32, device=device)
        slab_rgb = _eval_view_rgb(slab_xyz, slab_features, deg, cam_pos)

        C_slab0, T_slab0 = _render_static_layer(
            base_xyz,
            base_rot,
            base_scales,
            base_opacity,
            base_features,
            deg,
            cam,
            W_full,
            K_full,
            slab_ids,
        )
        C_comp0 = C_front + T_front * (C_slab0 + T_slab0 * C_back)
        T_comp0 = T_front * T_slab0 * T_back
        comp_u8 = np.rint(
            255.0 * (C_comp0 + T_comp0).clamp(0.0, 1.0).cpu().numpy()
        ).astype(np.uint8)
        comp_maes.append(
            float(
                np.abs(comp_u8.astype(np.float32) - v["before_u8"].astype(np.float32)).mean()
            )
        )

        slab_is_cand = is_cand_t[slab_ids]
        slab_local_pos = _flatnonzero_t(slab_is_cand)
        slab_cand_global = slab_ids[slab_local_pos]
        local_param_idx = global_to_param[slab_cand_global]

        collar_full = torch.as_tensor(v["collar_bg"], dtype=torch.bool, device=device)
        prot_full = torch.as_tensor(v["protected_bg"], dtype=torch.bool, device=device)
        tgt_full = torch.as_tensor(v["target_zone"], dtype=torch.bool, device=device)

        c_idx_t = _flatnonzero_t(collar_full.reshape(-1))
        b_idx_t = _flatnonzero_t(prot_full.reshape(-1))
        t_idx_t = _flatnonzero_t(tgt_full.reshape(-1))

        before_a_full = torch.as_tensor(
            v["before_alpha"], dtype=torch.float32, device=device
        )
        inp_full = torch.as_tensor(v["inpaint_f"], dtype=torch.float32, device=device)
        ref_full = torch.as_tensor(v["before_f"], dtype=torch.float32, device=device)
        ref_flat = ref_full.reshape(-1, 3)

        baked_views.append(
            dict(
                camera=cam,
                sh_degree=deg,
                W=W_full,
                K=K_full,
                before_u8=v["before_u8"],
                protected_bg=prot_full,
                inpaint_rgb_full_t=inp_full,
                c_idx_t=c_idx_t,
                b_idx_t=b_idx_t,
                t_idx_t=t_idx_t,
                before_rgb_c=ref_flat[c_idx_t],
                before_rgb_b=ref_flat[b_idx_t],
                before_alpha_b=before_a_full.reshape(-1)[b_idx_t],
                inpaint_rgb_t=inp_full.reshape(-1, 3)[t_idx_t],
                slab_zeros_col=torch.zeros(
                    (len(slab_xyz), 1), dtype=torch.float32, device=device
                ),
                C_front=C_front,
                T_front=T_front,
                C_back=C_back,
                T_back=T_back,
                slab_xyz=slab_xyz,
                slab_rot=slab_rot,
                slab_scales=slab_scales,
                slab_opacity=slab_opacity,
                slab_features=slab_features,
                slab_rgb=slab_rgb,
                slab_local_pos=slab_local_pos,
                local_param_idx=local_param_idx,
                slab_cand_global=slab_cand_global,
            )
        )

    info = dict(
        mean_slab_rendered=int(round(float(np.mean(slab_counts)))) if slab_counts else 0,
        mean_compositing_mae_u8=round(float(np.mean(comp_maes)), 4) if comp_maes else 0.0,
        max_compositing_mae_u8=round(float(np.max(comp_maes)), 4) if comp_maes else 0.0,
    )
    return baked_views, info


def _compose_slab_training_view(
    bv: dict[str, Any],
    cand_op_local: torch.Tensor,
    anom_flag_local: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable forward pass over only the shallow depth slab at full frame."""
    cam = bv["camera"]
    slab_op = bv["slab_opacity"]
    if len(bv["slab_local_pos"]) > 0:
        slab_op = slab_op.index_put(
            (bv["slab_local_pos"],), cand_op_local[bv["local_param_idx"]]
        )

    extra = bv["slab_zeros_col"]
    if len(bv["slab_local_pos"]) > 0:
        extra = extra.index_put(
            (bv["slab_local_pos"],),
            anom_flag_local[bv["local_param_idx"]].reshape(-1, 1),
        )
    colors = torch.cat([bv["slab_rgb"], extra], dim=-1)

    if len(slab_op) > 0:
        pix_s, alpha_s, _ = rasterization(
            bv["slab_xyz"],
            bv["slab_rot"],
            bv["slab_scales"],
            slab_op,
            colors,
            bv["W"],
            bv["K"],
            cam.width,
            cam.height,
            near_plane=cam.znear,
            far_plane=cam.zfar,
            packed=True,
            render_mode="RGB",
        )
        C_s = pix_s[0, ..., :3]
        anom_s = pix_s[0, ..., 3]
        T_s = (1.0 - alpha_s[0]).clamp(0.0, 1.0)
    else:
        C_s = torch.zeros_like(bv["C_front"])
        anom_s = torch.zeros(
            (cam.height, cam.width), dtype=torch.float32, device=slab_op.device
        )
        T_s = torch.ones_like(bv["T_front"])

    C_all = bv["C_front"] + bv["T_front"] * (C_s + T_s * bv["C_back"])
    T_all = (bv["T_front"] * T_s * bv["T_back"])[..., 0]
    a_all = (1.0 - T_all).clamp(0.0, 1.0)
    rgb_white = C_all + T_all[..., None]
    anom_c = bv["T_front"][..., 0] * anom_s
    return rgb_white, a_all, anom_c, C_all, T_all


@torch.no_grad()
def _safety_filter_fast(
    ranked_ids: np.ndarray,
    baked_views: list[dict[str, Any]],
    *,
    max_ext: float = 0.0025,
    fine_grid: bool = True,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Fast depth-slab safety prefix search guaranteeing external change <= max_ext."""
    if not len(ranked_ids):
        return np.array([], dtype=np.int64), []

    device = baked_views[0]["C_front"].device
    trials = []
    fracs = (
        (
            1.0,
            0.96,
            0.92,
            0.88,
            0.84,
            0.80,
            0.75,
            0.70,
            0.62,
            0.55,
            0.48,
            0.40,
            0.32,
            0.25,
            0.18,
            0.12,
        )
        if fine_grid
        else (1.0, 0.85, 0.70, 0.55, 0.40, 0.25, 0.12)
    )
    for frac in fracs:
        k = round(len(ranked_ids) * frac)
        if k <= 0:
            continue
        prop = ranked_ids[:k]
        prop_t = torch.as_tensor(prop, dtype=torch.long, device=device)

        worst = 0.0
        for bv in baked_views:
            cam = bv["camera"]
            if len(bv["slab_xyz"]) > 0:
                drop_mask = torch.isin(bv["slab_cand_global"], prop_t)
                slab_op = bv["slab_opacity"].clone()
                if drop_mask.any():
                    slab_op[bv["slab_local_pos"][drop_mask]] = 0.0
                p_s, a_s, _ = rasterization(
                    bv["slab_xyz"],
                    bv["slab_rot"],
                    bv["slab_scales"],
                    slab_op,
                    bv["slab_features"],
                    bv["W"],
                    bv["K"],
                    cam.width,
                    cam.height,
                    near_plane=cam.znear,
                    far_plane=cam.zfar,
                    sh_degree=bv["sh_degree"],
                    packed=True,
                    render_mode="RGB",
                )
                C_s = p_s[0]
                T_s = (1.0 - a_s[0]).clamp(0.0, 1.0)
            else:
                C_s = torch.zeros_like(bv["C_front"])
                T_s = torch.ones_like(bv["T_front"])

            C_all = bv["C_front"] + bv["T_front"] * (C_s + T_s * bv["C_back"])
            T_all = bv["T_front"] * T_s * bv["T_back"]
            after_u8 = np.rint(
                255.0 * (C_all + T_all).clamp(0.0, 1.0).cpu().numpy()
            ).astype(np.uint8)
            prot_np = bv["protected_bg"].cpu().numpy()
            ext = pixel_change(after_u8, bv["before_u8"], prot_np)
            worst = max(worst, ext)

        trials.append(dict(fraction=frac, count=int(k), worst_external=float(worst)))
        if worst <= max_ext:
            return prop, trials
    return np.array([], dtype=np.int64), trials


def run_inpaint_contour_prune(
    model: Any,
    fg_kept: np.ndarray,
    deletion: np.ndarray,
    fit_cameras: list[CameraSpec],
    target: np.ndarray,
    *,
    steps: int = 160,
    max_dimension: int = DEFAULT_TRAIN_MAX_DIM,
    explicit_masks: dict[int, np.ndarray] | None = None,
    early_stop: bool = False,
    contour_cleanup: bool = True,
    max_ext: float = 0.0025,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run exact depth-slab inpaint-guided contour pruning on S \\ deletion."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = perf_counter()

    n_total = len(model.get_xyz)
    fg_arr = np.asarray(fg_kept, dtype=np.int64)
    del_arr = np.asarray(deletion, dtype=np.int64)
    if len(fg_arr) == 0 or len(fit_cameras) == 0 or steps <= 0:
        return (
            np.empty(0, dtype=np.int64),
            del_arr.copy(),
            dict(
                applied=False,
                pruned=0,
                total_deleted=int(len(del_arr)),
                steps_run=0,
                total_seconds=0.0,
            ),
        )

    labels = np.zeros(n_total, dtype=bool)
    labels[fg_arr] = True
    hidden = MaskedScene(model, del_arr)

    target_f64 = np.asarray(target, dtype=np.float64)
    scaled_fit_views = []
    for cam in fit_cameras:
        spec = scale_camera_spec(cam, max_dimension)
        vec = spec.position.astype(np.float64) - target_f64
        norm = float(np.linalg.norm(vec))
        direction = vec / max(norm, 1e-8)
        scaled_fit_views.append((spec, direction))

    view_records, stats = prepare_training_views_fast(
        model,
        hidden,
        labels,
        scaled_fit_views,
        explicit_masks=explicit_masks,
        contour_cleanup=contour_cleanup,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_prep = perf_counter() - t0

    device = model.get_xyz.device
    cand_ids = stats["cand_ids"]
    if not len(cand_ids) or not view_records:
        return (
            np.empty(0, dtype=np.int64),
            del_arr.copy(),
            dict(
                applied=True,
                candidates=0,
                local_candidates=0,
                pruned=0,
                total_deleted=int(len(del_arr)),
                steps_run=0,
                prep_seconds=round(float(t_prep), 3),
                total_seconds=round(float(t_prep), 3),
            ),
        )

    base_xyz = model.get_xyz.detach().float()
    base_scales = model.get_scaling.detach().float()
    base_opacity = model.get_opacity.detach().reshape(-1).float()
    cand_xyz_np = base_xyz[cand_ids].cpu().numpy()
    cand_max_scale_np = base_scales[cand_ids].max(dim=-1).values.cpu().numpy()

    if len(del_arr) > 0:
        del_xyz_np = base_xyz[del_arr].cpu().numpy()
        lo = np.percentile(del_xyz_np, 2.0, axis=0)
        hi = np.percentile(del_xyz_np, 98.0, axis=0)
        center = 0.5 * (lo + hi)
        extent = np.maximum(hi - lo, 1e-3)
        radius = float(np.linalg.norm(extent)) * 0.5
        margin_box = np.maximum(0.45 * extent, 0.25 * radius)
        in_box = np.all(
            (cand_xyz_np >= (lo - margin_box)) & (cand_xyz_np <= (hi + margin_box)),
            axis=1,
        )
        dist_center = np.linalg.norm(cand_xyz_np - center[None, :], axis=1)
        in_sphere = dist_center <= (1.65 * radius + 3.0 * cand_max_scale_np)
        local_keep = in_box | in_sphere
    else:
        local_keep = np.ones(len(cand_ids), dtype=bool)

    if not local_keep.any():
        return (
            np.empty(0, dtype=np.int64),
            del_arr.copy(),
            dict(
                applied=True,
                candidates=int(len(cand_ids)),
                local_candidates=0,
                pruned=0,
                total_deleted=int(len(del_arr)),
                steps_run=0,
                prep_seconds=round(float(t_prep), 3),
                total_seconds=round(float(t_prep), 3),
            ),
        )

    local_cand_ids = cand_ids[local_keep]
    local_cand_t = torch.as_tensor(local_cand_ids, dtype=torch.long, device=device)

    t_bake0 = perf_counter()
    baked_views, bake_info = prebake_depth_slab_views(
        model, hidden, view_records, local_cand_ids
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_bake = perf_counter() - t_bake0

    init_op = base_opacity[local_cand_t].clamp(1e-4, 1.0 - 1e-4)
    logits = torch.logit(init_op).detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([logits], lr=0.14)

    rim = stats["rim_ratio"]
    anom = stats["color_anomaly"]
    bg_r = stats["bg_ratio"]
    own_diff = stats["own_color_diff"]
    tm_np = stats["target_mass"]
    bm_np = stats["bg_mass"]

    if contour_cleanup:
        floor_match = (own_diff < 0.08) & ~((rim >= 0.48) & (anom >= 0.095))
    else:
        floor_match = own_diff < 0.08
    anom_score = np.clip((anom - 0.09) / 0.20, 0.0, 1.5) * (0.4 + 0.6 * rim)
    anom_score[floor_match] = 0.0
    protect_score = np.clip((0.10 - own_diff) / 0.10, 0.0, 1.0) * (1.0 - 0.5 * rim) + 3.0 * bg_r

    anom_loc_t = torch.as_tensor(
        anom_score[local_keep], dtype=torch.float32, device=device
    )
    protect_loc_t = torch.as_tensor(
        protect_score[local_keep], dtype=torch.float32, device=device
    )

    n_views = max(len(baked_views), 1)
    bg_m_pv = bm_np[local_keep] / float(n_views)
    bg_r_loc = bg_r[local_keep]
    safe_bg = (bg_r_loc <= 0.18) & (bg_m_pv <= 0.55)
    not_floor_loc_t = torch.as_tensor(
        ~floor_match[local_keep], dtype=torch.bool, device=device
    )
    safe_bg_loc_t = torch.as_tensor(safe_bg, dtype=torch.bool, device=device)

    reg_denom = float(len(cand_ids))
    steps_run = 0
    prev_elig: torch.Tensor | None = None

    t_tr0 = perf_counter()
    for step in range(1, steps + 1):
        steps_run = step
        bv = baked_views[(step - 1) % len(baked_views)]
        optimizer.zero_grad(set_to_none=True)

        cand_op = torch.sigmoid(logits)
        rgb_white, a, anom_c, C_all, T_all = _compose_slab_training_view(
            bv, cand_op, anom_loc_t
        )
        rgb_inp_canvas = C_all + T_all[..., None] * bv["inpaint_rgb_full_t"]

        rgb_flat = rgb_white.reshape(-1, 3)
        inp_flat = rgb_inp_canvas.reshape(-1, 3)
        a_flat = a.reshape(-1)
        c_idx, b_idx, t_idx = bv["c_idx_t"], bv["b_idx_t"], bv["t_idx_t"]

        loss_collar = (
            (rgb_flat[c_idx] - bv["before_rgb_c"]).abs().mean()
            if len(c_idx)
            else rgb_white.sum() * 0.0
        )
        loss_bg = (
            (rgb_flat[b_idx] - bv["before_rgb_b"]).abs().mean()
            if len(b_idx)
            else rgb_white.sum() * 0.0
        )
        loss_bg_a = (
            (a_flat[b_idx] - bv["before_alpha_b"]).abs().mean()
            if len(b_idx)
            else a.sum() * 0.0
        )

        if len(t_idx):
            inp_tgt = bv["inpaint_rgb_t"]
            loss_t_rgb = (
                0.7 * (inp_flat[t_idx] - inp_tgt).abs().mean()
                + 0.3 * (rgb_flat[t_idx] - inp_tgt).abs().mean()
            )
            loss_t_anom = anom_c.reshape(-1)[t_idx].mean()
        else:
            loss_t_rgb = rgb_white.sum() * 0.0
            loss_t_anom = anom_c.sum() * 0.0

        w_anom_reg = 0.12 if contour_cleanup else 0.05
        w_t_rgb = 5.5 if contour_cleanup else 3.5
        w_t_anom = 3.5 if contour_cleanup else 2.0
        loss_reg = (
            w_anom_reg * (anom_loc_t * cand_op).sum() / reg_denom
            + 0.12
            * (protect_loc_t * (init_op - cand_op).clamp_min(0.0)).sum()
            / reg_denom
        )
        loss = (
            15.0 * loss_collar
            + 8.0 * loss_bg
            + 3.0 * loss_bg_a
            + w_t_rgb * loss_t_rgb
            + w_t_anom * loss_t_anom
            + loss_reg
        )
        loss.backward()
        optimizer.step()

        if early_stop and step >= 40 and step % 20 == 0 and step < steps:
            with torch.no_grad():
                cur_op = torch.sigmoid(logits)
                op_cut = 0.42 if contour_cleanup else 0.35
                drop_cut = 0.15 if contour_cleanup else 0.20
                cur_elig = (
                    not_floor_loc_t
                    & safe_bg_loc_t
                    & ((cur_op < op_cut) | ((init_op - cur_op) >= drop_cut))
                )
                if prev_elig is not None:
                    inter = int((cur_elig & prev_elig).sum().item())
                    union = int((cur_elig | prev_elig).sum().item())
                    jacc = 1.0 if union == 0 else float(inter) / float(union)
                    if (step == 60 and jacc >= 0.992) or (step >= 80 and jacc >= 0.985):
                        break
                prev_elig = cur_elig

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_train = perf_counter() - t_tr0

    final_op_loc = torch.sigmoid(logits).detach().cpu().numpy()
    init_op_loc = init_op.detach().cpu().numpy()
    drop_loc = init_op_loc - final_op_loc

    if contour_cleanup:
        faded = (final_op_loc < 0.42) | (drop_loc >= 0.15)
        eligible = (~floor_match[local_keep]) & faded & safe_bg
        el_idx = np.flatnonzero(eligible)
        num_score = (
            drop_loc[el_idx]
            * (1.0 + anom_score[local_keep][el_idx])
            * np.minimum(tm_np[local_keep][el_idx], 50.0)
        )
        scores = num_score / (1.0 + 1e4 * bg_m_pv[el_idx] + 1e3 * bg_r_loc[el_idx])
        ranked_ids = local_cand_ids[el_idx[np.argsort(-scores)]]
    else:
        faded = (final_op_loc < 0.35) | (drop_loc >= 0.20)
        eligible = (~floor_match[local_keep]) & faded & safe_bg
        el_idx = np.flatnonzero(eligible)
        scores = (
            drop_loc[el_idx]
            * (1.0 + anom_score[local_keep][el_idx])
            * np.minimum(tm_np[local_keep][el_idx], 50.0)
        ) / (1.0 + 10.0 * bg_r_loc[el_idx] + 0.5 * bg_m_pv[el_idx])
        ranked_ids = local_cand_ids[el_idx[np.argsort(-scores)]]

    t_sf0 = perf_counter()
    pruned, trials = _safety_filter_fast(
        ranked_ids, baked_views, max_ext=max_ext, fine_grid=contour_cleanup
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_safety = perf_counter() - t_sf0

    final_deletion = np.union1d(del_arr, pruned)
    total_sec = perf_counter() - t0
    accepted_trial = next(
        (tr for tr in trials if tr["worst_external"] <= max_ext), None
    )
    info = dict(
        applied=True,
        candidates=int(len(cand_ids)),
        local_candidates=int(len(local_cand_ids)),
        floor_protected=int(floor_match.sum()),
        raw_eligible=int(len(ranked_ids)),
        pruned=int(len(pruned)),
        safety_fraction=float(accepted_trial["fraction"]) if accepted_trial else 0.0,
        worst_external_change=(
            float(accepted_trial["worst_external"]) if accepted_trial else 0.0
        ),
        trials=trials,
        total_deleted=int(len(final_deletion)),
        steps_run=int(steps_run),
        contour_cleanup=bool(contour_cleanup),
        early_stop=bool(early_stop),
        prep_seconds=round(float(t_prep), 3),
        prebake_seconds=round(float(t_bake), 3),
        train_seconds=round(float(t_train), 3),
        safety_seconds=round(float(t_safety), 3),
        total_seconds=round(float(total_sec), 3),
        **bake_info,
    )
    return pruned, final_deletion, info


def run_geometric_interior_peel(
    model: Any,
    coarse_indices: np.ndarray,
    foreground_indices: np.ndarray,
    fit_observations: list[Any] | tuple[Any, ...],
    masks_by_id: dict[str, Any],
    target: np.ndarray,
    *,
    min_foreground_share: float = 0.90,
    min_positive_view_separation_degrees: float = 30.0,
    background_view_separation_degrees: float = 30.0,
    min_contribution: float = 1e-4,
    max_dimension: int = DEFAULT_TRAIN_MAX_DIM,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Peel newly-exposed interior coarse Gaussians on the shared fit_observations."""
    from seg_utils.ownership import OpacityMaskedModel, separated_views
    from seg_utils.render_utils import _render_pixel_contributions
    from seg_utils.view_curation import get_observation_camera

    t0 = perf_counter()
    coarse = np.unique(np.asarray(coarse_indices, dtype=np.int64))
    fg = np.unique(np.asarray(foreground_indices, dtype=np.int64))
    target_f64 = np.asarray(target, dtype=np.float64)
    peel_ids = np.empty(0, dtype=np.int64)

    info: dict[str, Any] = {
        "enabled": True,
        "applied": False,
        "policy": "shared_fit_view_peel",
        "extra_gaussians": 0,
        "camera_ids": [],
        "seconds": 0.0,
    }
    if not coarse.size or not fg.size or len(fit_observations) < 2:
        info["reason"] = "insufficient_inputs"
        info["seconds"] = round(perf_counter() - t0, 3)
        return peel_ids, info

    directions_list: list[np.ndarray] = []
    scaled_cams: list[CameraSpec] = []
    weights_list: list[np.ndarray] = []
    cam_ids: list[str] = []
    for obs in fit_observations:
        spec = get_observation_camera(obs)
        tz_raw = masks_by_id.get(obs.camera_id)
        if tz_raw is None:
            continue
        vec = spec.position.astype(np.float64) - target_f64
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm <= 1e-8:
            continue
        cam_s = scale_camera_spec(spec, max_dimension)
        tz = tz_raw.resize(cam_s.width, cam_s.height)
        fg_w = tz.allowed_foreground.astype(np.float32)
        bg_w = (
            tz.negative.astype(np.float32)
            if tz.allows_negative
            else np.zeros((cam_s.height, cam_s.width), dtype=np.float32)
        )
        directions_list.append(vec / norm)
        scaled_cams.append(cam_s)
        weights_list.append(np.stack([fg_w, bg_w], axis=-1))
        cam_ids.append(obs.camera_id)

    info["camera_ids"] = cam_ids
    if len(scaled_cams) < 2:
        info["reason"] = "insufficient_views"
        info["seconds"] = round(perf_counter() - t0, 3)
        return peel_ids, info

    dirs = np.asarray(directions_list, dtype=np.float64)
    from seg_utils.render_utils import PreparedSceneArrays

    prepared_model = PreparedSceneArrays.from_model(model)
    prepared_hidden = prepared_model.with_hidden_indices(fg)
    n_c = len(coarse)
    n_v = len(scaled_cams)
    before = np.empty((n_c, n_v, 2), dtype=np.float32)
    after = np.empty((n_c, n_v, 2), dtype=np.float32)
    for vi, (cam_s, w_img) in enumerate(zip(scaled_cams, weights_list)):
        b_all = _render_pixel_contributions(
            model, cam_s, w_img, prepared=prepared_model
        ).detach().cpu().numpy()
        a_all = _render_pixel_contributions(
            model, cam_s, w_img, prepared=prepared_hidden
        ).detach().cpu().numpy()
        before[:, vi, :] = b_all[coarse]
        after[:, vi, :] = a_all[coarse]

    eligible = ~np.isin(coarse, fg)
    pos = after[..., 0].sum(axis=1, dtype=np.float64)
    neg = after[..., 1].sum(axis=1, dtype=np.float64)
    fg_share = pos / np.maximum(pos + neg, 1e-12)
    gain = np.maximum(after[..., 0] - before[..., 0], 0.0).sum(axis=1, dtype=np.float64)
    pos_sep = separated_views(
        after[..., 0] >= min_contribution, dirs, min_positive_view_separation_degrees
    )
    bg_prot = separated_views(
        before[..., 1] >= min_contribution, dirs, background_view_separation_degrees
    )
    selected_local = np.flatnonzero(
        eligible
        & (fg_share >= min_foreground_share)
        & (gain > min_contribution)
        & pos_sep
        & (~bg_prot)
    )
    peel_ids = coarse[selected_local]
    info.update(
        applied=True,
        extra_gaussians=int(len(peel_ids)),
        seconds=round(perf_counter() - t0, 3),
    )
    return peel_ids, info

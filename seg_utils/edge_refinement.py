"""Occlusion-aware foreground edge refinement and collapsed-speck cleanup.

Usage:
    abr_asset, abr_info = apply_domain_abr(
        full_model, coarse_model, fg_pool_idx, fg_ids,
        fit_obs, query_camera_id, masks_by_id, support_radius,
        min_compression=0.40, tolerance_ratio=0.70,
    )
    refined_asset, refine_info = refine_foreground_edges(
        full_model, coarse_model, fg_pool_idx, fg_ids,
        fit_obs, query_camera_id, masks_by_id, support_radius,
        init_scales=abr_asset.scales, steps=40, speck_governance=True,
    )
    save_foreground_asset_ply(full_model, refined_asset, output_dir / "compression.ply")

Combines analytic axis-attributed boundary compression (ABR) with a fast
(default 40-step) joint boundary scale-and-opacity optimization. Prevents
boundary Gaussians from collapsing into high-opacity sub-pixel pinpoint specks
by enforcing a 0.18x scale floor, coupling scale compression with opacity decay,
and pruning collapsed-scale boundary specks and faded floaters at the end.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
from gsplat import rasterization
import numpy as np
from seg_utils.general_utils import write_gaussian_ply
import torch
import torch.nn.functional as F

from gaussiansplatting.utils.sh_utils import eval_sh
from seg_utils.boundary_compression import compute_boundary_compression_axes
from seg_utils.camera_types import CameraSpec
from seg_utils.dino_gate import ThreeZoneMask
from seg_utils.hidden_bg_filter import SubsetGaussianView, compute_domain_occlusion
from seg_utils.render_utils import PreparedSceneArrays, _render_pixel_contributions
from seg_utils.view_curation import (
    DEFAULT_TRAIN_MAX_DIM,
    get_observation_camera,
    scale_camera_spec,
)


FIXED_MIN_SCALE_RATIO = 0.05
ABR_REBOUND_RATIO = 1.35


@dataclass(frozen=True)
class ForegroundAsset:
    """Refined foreground Gaussian subset with optional modified scales and opacities."""

    kept_ids: np.ndarray
    pruned_ids: np.ndarray
    scales: torch.Tensor | None = None
    opacities: torch.Tensor | None = None
    xyz: torch.Tensor | None = None


def prepare_domain_arrays(
    full_model: Any,
    coarse_model: Any | None,
    fg_pool_idx: np.ndarray | None,
    fg_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Build foreground boolean masks and non-foreground occluder index arrays."""
    n_full = len(full_model.get_xyz)
    full_fg_mask = np.zeros(n_full, dtype=bool)
    full_fg_mask[fg_ids] = True
    full_bg_ids = np.flatnonzero(~full_fg_mask)

    if coarse_model is None or fg_pool_idx is None:
        return full_fg_mask, full_bg_ids, None, None

    n_coarse = len(coarse_model.get_xyz)
    coarse_fg_mask = np.zeros(n_coarse, dtype=bool)
    coarse_fg_mask[fg_pool_idx] = True
    coarse_bg_ids = np.flatnonzero(~coarse_fg_mask)
    return full_fg_mask, full_bg_ids, coarse_fg_mask, coarse_bg_ids


def render_standalone_foreground(
    model: Any,
    asset: ForegroundAsset,
    camera: CameraSpec,
    *,
    bg_value: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render a ForegroundAsset standalone without background Gaussians."""
    device = model.get_xyz.device
    if len(asset.kept_ids) == 0:
        empty_rgb = np.full(
            (camera.height, camera.width, 3), bg_value, dtype=np.float32
        )
        empty_alpha = np.zeros((camera.height, camera.width), dtype=np.float32)
        return (empty_rgb * 255).astype(np.uint8), empty_rgb, empty_alpha

    sub = SubsetGaussianView(
        model,
        asset.kept_ids,
        scales=asset.scales,
        opacities=asset.opacities,
        xyz=asset.xyz,
    )
    W = torch.as_tensor(camera.world_to_camera, dtype=torch.float32, device=device)[None]
    K = torch.as_tensor(camera.intrinsics, dtype=torch.float32, device=device)[None]

    with torch.no_grad():
        pixels, alphas, _ = rasterization(
            sub.get_xyz.float(),
            sub.get_rotation.float(),
            sub.get_scaling.float(),
            sub.get_opacity.reshape(-1).float(),
            sub.get_features.float(),
            W,
            K,
            camera.width,
            camera.height,
            sh_degree=sub.max_sh_degree,
            near_plane=camera.znear,
            far_plane=camera.zfar,
        )
    alpha_t = alphas[0, ..., 0].clamp(0.0, 1.0)
    rgb_t = (pixels[0] + (1.0 - alpha_t[..., None]) * float(bg_value)).clamp(0.0, 1.0)
    rgb_f = rgb_t.cpu().numpy()
    alpha_f = alpha_t.cpu().numpy()
    rgb_u8 = np.clip(np.round(rgb_f * 255.0), 0, 255).astype(np.uint8)
    return rgb_u8, rgb_f, alpha_f


def apply_domain_abr(
    full_model: Any,
    coarse_model: Any | None,
    fg_pool_idx: np.ndarray | None,
    fg_ids: np.ndarray,
    fit_obs: list[Any],
    query_camera_id: str,
    masks_by_id: dict[str, ThreeZoneMask],
    support_radius: float,
    *,
    min_compression: float = 0.4,
    tolerance_ratio: float = 0.7,
    max_dimension: int = DEFAULT_TRAIN_MAX_DIM,
    occlusion_cache: dict[str, np.ndarray] | None = None,
) -> tuple[ForegroundAsset, dict[str, Any]]:
    """Apply axis-attributed boundary compression with domain-aligned occlusion exemptions."""
    t0 = perf_counter()
    fg_ids = np.asarray(fg_ids, dtype=np.int64)
    device = full_model.get_xyz.device
    eligible = [obs for obs in fit_obs if masks_by_id[obs.camera_id].allows_negative]

    if len(fg_ids) == 0 or not eligible:
        return ForegroundAsset(fg_ids.copy(), np.empty(0, dtype=np.int64)), {
            "applied": False,
            "min_compression": float(min_compression),
            "tolerance_ratio": float(tolerance_ratio),
            "original_points": int(len(fg_ids)),
            "compressed_points": 0,
            "aligned_views": len(eligible),
            "seconds": 0.0,
        }

    full_fg_mask, full_bg_ids, coarse_fg_mask, coarse_bg_ids = prepare_domain_arrays(
        full_model, coarse_model, fg_pool_idx, fg_ids
    )
    prepared_full = PreparedSceneArrays.from_model(full_model)
    prepared_coarse = (
        PreparedSceneArrays.from_model(coarse_model)
        if coarse_model is not None
        else None
    )
    sub = SubsetGaussianView(full_model, fg_ids)

    render_metadata = []
    view_matrices = []
    intrinsics_list = []
    mask_tensors = []

    with torch.no_grad():
        for obs in eligible:
            cam = scale_camera_spec(get_observation_camera(obs), max_dimension)
            W = torch.as_tensor(cam.world_to_camera, dtype=torch.float32, device=device)
            K = torch.as_tensor(cam.intrinsics, dtype=torch.float32, device=device)
            _, _, meta = rasterization(
                sub.get_xyz.float(),
                sub.get_rotation.float(),
                sub.get_scaling.float(),
                sub.get_opacity.reshape(-1).float(),
                sub.get_features.float(),
                W[None],
                K[None],
                cam.width,
                cam.height,
                sh_degree=sub.max_sh_degree,
                near_plane=cam.znear,
                far_plane=cam.zfar,
            )
            if occlusion_cache is not None and obs.camera_id in occlusion_cache:
                occluded = occlusion_cache[obs.camera_id]
            else:
                if (
                    obs.camera_id == query_camera_id
                    or coarse_model is None
                    or fg_pool_idx is None
                ):
                    occluded, _, _ = compute_domain_occlusion(
                        full_model,
                        fg_ids,
                        full_bg_ids,
                        full_fg_mask,
                        cam,
                        support_radius,
                        prepared=prepared_full,
                    )
                else:
                    occluded, _, _ = compute_domain_occlusion(
                        coarse_model,
                        fg_pool_idx,
                        coarse_bg_ids,
                        coarse_fg_mask,
                        cam,
                        support_radius,
                        prepared=prepared_coarse,
                    )
                if occlusion_cache is not None:
                    occlusion_cache[obs.camera_id] = occluded

            tz_s = masks_by_id[obs.camera_id].resize(cam.width, cam.height)
            allowed = tz_s.allowed_foreground | occluded

            render_metadata.append(meta)
            view_matrices.append(W)
            intrinsics_list.append(
                (
                    float(cam.intrinsics[0, 0]),
                    float(cam.intrinsics[1, 1]),
                    float(cam.intrinsics[0, 2]),
                    float(cam.intrinsics[1, 2]),
                )
            )
            mask_tensors.append(torch.from_numpy((allowed.astype(np.uint8)) * 255))

    factors = compute_boundary_compression_axes(
        len(fg_ids),
        render_metadata,
        mask_tensors,
        rotations=sub.get_rotation.float(),
        scales_3d=sub.get_scaling.float(),
        view_matrices=view_matrices,
        intrinsics_list=intrinsics_list,
        min_compression=min_compression,
        tolerance_ratio=tolerance_ratio,
        device=device,
    )
    compressed_mask = (factors < 1.0).any(dim=1)
    compressed_count = int(compressed_mask.sum().item())
    new_scales = (sub.get_scaling.float() * factors.clamp(min=1e-6)).detach().cpu()
    asset = ForegroundAsset(
        kept_ids=fg_ids.copy(),
        pruned_ids=np.empty(0, dtype=np.int64),
        scales=new_scales,
    )
    return asset, {
        "applied": True,
        "min_compression": float(min_compression),
        "tolerance_ratio": float(tolerance_ratio),
        "original_points": int(len(fg_ids)),
        "compressed_points": compressed_count,
        "aligned_views": len(eligible),
        "seconds": round(perf_counter() - t0, 3),
    }


def refine_foreground_edges(
    full_model: Any,
    coarse_model: Any | None,
    fg_pool_idx: np.ndarray | None,
    fg_ids: np.ndarray,
    fit_obs: list[Any],
    query_camera_id: str,
    masks_by_id: dict[str, ThreeZoneMask],
    support_radius: float,
    *,
    init_scales: torch.Tensor | None = None,
    steps: int = 40,
    max_dimension: int = DEFAULT_TRAIN_MAX_DIM,
    speck_governance: bool = True,
    occlusion_cache: dict[str, np.ndarray] | None = None,
) -> tuple[ForegroundAsset, dict[str, Any]]:
    """Run domain-aligned joint boundary fine-tuning and scale-collapse speck cleanup."""
    fg_ids = np.asarray(fg_ids, dtype=np.int64)
    device = full_model.get_xyz.device
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_start = perf_counter()

    if len(fg_ids) == 0:
        empty = ForegroundAsset(fg_ids.copy(), np.empty(0, dtype=np.int64))
        return empty, {
            "trainable": 0,
            "pruned": 0,
            "kept": 0,
            "speck_kept_count": 0,
            "steps": int(steps),
            "speck_governance": bool(speck_governance),
            "seconds": 0.0,
        }

    sub_orig = SubsetGaussianView(full_model, fg_ids)
    orig_xyz = sub_orig.get_xyz.detach().float()
    orig_rot = sub_orig.get_rotation.detach().float()
    orig_scales = sub_orig.get_scaling.detach().float()
    orig_op = sub_orig.get_opacity.detach().reshape(-1).float()
    orig_feat = sub_orig.get_features.detach().float()
    deg = sub_orig.max_sh_degree

    start_scales = (
        orig_scales if init_scales is None else init_scales.to(device).float()
    )
    if steps <= 0 or not fit_obs:
        asset = ForegroundAsset(
            kept_ids=fg_ids.copy(),
            pruned_ids=np.empty(0, dtype=np.int64),
            scales=start_scales.detach().cpu(),
            opacities=None,
        )
        return asset, {
            "trainable": 0,
            "pruned": 0,
            "kept": int(len(fg_ids)),
            "speck_kept_count": 0,
            "steps": 0,
            "speck_governance": bool(speck_governance),
            "seconds": round(perf_counter() - t_start, 3),
        }

    abr_modified = (
        (start_scales < orig_scales * 0.999).any(dim=1).cpu().numpy()
        if init_scales is not None
        else np.zeros(len(fg_ids), dtype=bool)
    )

    full_fg_mask, full_bg_ids, coarse_fg_mask, coarse_bg_ids = prepare_domain_arrays(
        full_model, coarse_model, fg_pool_idx, fg_ids
    )
    prepared_full = None
    prepared_coarse = None
    prepared_sub_orig = PreparedSceneArrays.from_model(sub_orig)
    base_asset = ForegroundAsset(fg_ids, np.empty(0, dtype=np.int64))

    in_mass = np.zeros(len(fg_ids), dtype=np.float32)
    out_mass = np.zeros(len(fg_ids), dtype=np.float32)
    q_out_mass = np.zeros(len(fg_ids), dtype=np.float32)
    neg_out_views = np.zeros(len(fg_ids), dtype=np.int32)
    max_view_out_ratio = np.zeros(len(fg_ids), dtype=np.float32)
    view_records = []

    for obs in fit_obs:
        is_q = obs.camera_id == query_camera_id
        cam = scale_camera_spec(get_observation_camera(obs), max_dimension)
        tz = masks_by_id[obs.camera_id].resize(cam.width, cam.height)

        _, ref_rgb_f, ref_alpha_f = render_standalone_foreground(
            full_model, base_asset, cam, bg_value=1.0
        )
        if occlusion_cache is not None and obs.camera_id in occlusion_cache:
            occluded = occlusion_cache[obs.camera_id]
        else:
            if is_q or coarse_model is None or fg_pool_idx is None:
                if prepared_full is None:
                    prepared_full = PreparedSceneArrays.from_model(full_model)
                occluded, _, _ = compute_domain_occlusion(
                    full_model,
                    fg_ids,
                    full_bg_ids,
                    full_fg_mask,
                    cam,
                    support_radius,
                    prepared=prepared_full,
                )
            else:
                if prepared_coarse is None:
                    prepared_coarse = PreparedSceneArrays.from_model(coarse_model)
                occluded, _, _ = compute_domain_occlusion(
                    coarse_model,
                    fg_pool_idx,
                    coarse_bg_ids,
                    coarse_fg_mask,
                    cam,
                    support_radius,
                    prepared=prepared_coarse,
                )
            if occlusion_cache is not None:
                occlusion_cache[obs.camera_id] = occluded

        anchor_fg = tz.allowed_foreground
        neg_mask = tz.negative & ~occluded
        core_mask = (
            cv2.erode(anchor_fg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        )
        if not core_mask.any():
            core_mask = anchor_fg
        edge_in_mask = anchor_fg & ~core_mask
        rim_out_mask = (
            cv2.dilate(anchor_fg.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
        ) & neg_mask

        weights = np.stack(
            [anchor_fg.astype(np.float32), neg_mask.astype(np.float32)], axis=-1
        )
        contrib = (
            _render_pixel_contributions(sub_orig, cam, weights, prepared=prepared_sub_orig).detach().cpu().numpy()
        )
        v_in, v_out = contrib[:, 0], contrib[:, 1]
        in_mass += v_in
        if tz.allows_negative and neg_mask.any():
            out_mass += v_out
            if is_q:
                q_out_mass += v_out
            neg_out_views += (
                (v_out > 0.02) & (v_out > 0.05 * np.maximum(v_in, 1e-4))
            ).astype(np.int32)
            v_ratio = v_out / np.maximum(v_in + v_out, 1e-6)
            max_view_out_ratio = np.maximum(
                max_view_out_ratio, np.where(v_out > 0.05, v_ratio, 0.0)
            )

        W = torch.as_tensor(cam.world_to_camera, dtype=torch.float32, device=device)[
            None
        ]
        K = torch.as_tensor(cam.intrinsics, dtype=torch.float32, device=device)[None]
        cam_pos = torch.as_tensor(cam.position, dtype=torch.float32, device=device)
        dirs = F.normalize(orig_xyz - cam_pos, dim=-1)
        with torch.no_grad():
            view_colors = (eval_sh(deg, orig_feat.transpose(1, 2), dirs) + 0.5).clamp(
                0.0, 1.0
            )

        view_records.append(
            {
                "cam": cam,
                "W": W,
                "K": K,
                "colors": view_colors,
                "ref_rgb": torch.as_tensor(ref_rgb_f, dtype=torch.float32, device=device),
                "ref_alpha": torch.as_tensor(
                    ref_alpha_f, dtype=torch.float32, device=device
                ),
                "core_mask": torch.as_tensor(
                    core_mask, dtype=torch.bool, device=device
                ),
                "edge_in_mask": torch.as_tensor(
                    edge_in_mask, dtype=torch.bool, device=device
                ),
                "neg_mask": torch.as_tensor(neg_mask, dtype=torch.bool, device=device),
                "rim_out_mask": torch.as_tensor(
                    rim_out_mask, dtype=torch.bool, device=device
                ),
                "has_neg": bool(tz.allows_negative and neg_mask.any()),
                "fg_area": max(float(anchor_fg.sum()), 64.0),
                "rim_area": max(float(rim_out_mask.sum()), 32.0),
            }
        )

    overflow_trainable = (out_mass > 0.01) & (out_mass > 0.015 * in_mass)
    trainable_mask = overflow_trainable | abr_modified
    if not trainable_mask.any():
        asset = ForegroundAsset(
            kept_ids=fg_ids.copy(),
            pruned_ids=np.empty(0, dtype=np.int64),
            scales=start_scales.detach().cpu(),
            opacities=None,
        )
        return asset, {
            "trainable": 0,
            "pruned": 0,
            "kept": int(len(fg_ids)),
            "speck_kept_count": 0,
            "steps": 0,
            "speck_governance": bool(speck_governance),
            "seconds": round(perf_counter() - t_start, 3),
        }

    train_local = np.flatnonzero(trainable_mask)
    train_t = torch.as_tensor(train_local, dtype=torch.long, device=device)

    init_op = orig_op[train_t].clamp(1e-4, 1.0 - 1e-4)
    logits = torch.logit(init_op).detach().clone().requires_grad_(True)

    orig_log_sc = torch.log(orig_scales[train_t].clamp_min(1e-7)).detach()
    start_log_sc = torch.log(start_scales[train_t].clamp_min(1e-7)).detach()

    min_ratio = 0.18 if speck_governance else FIXED_MIN_SCALE_RATIO
    min_log_sc = torch.minimum(orig_log_sc + float(np.log(min_ratio)), start_log_sc)

    shrink_only_np = (out_mass[train_local] > 0.10 * in_mass[train_local]) | (
        max_view_out_ratio[train_local] > 0.35
    )
    if speck_governance:
        abr_min_r_tr = (
            (start_scales[train_t] / orig_scales[train_t].clamp_min(1e-7))
            .min(dim=-1)
            .values.cpu()
            .numpy()
        )
        shrink_only_np = shrink_only_np | (
            (abr_min_r_tr < 0.999)
            & (out_mass[train_local] > 0.03 * in_mass[train_local])
        )
    shrink_only_t = torch.as_tensor(shrink_only_np, dtype=torch.bool, device=device)[
        :, None
    ]
    rebound_cap = torch.minimum(
        orig_log_sc, start_log_sc + float(np.log(ABR_REBOUND_RATIO))
    )
    max_log_sc = torch.where(shrink_only_t, start_log_sc, rebound_cap)
    log_scales = start_log_sc.clone().requires_grad_(True)

    tot_m = in_mass[train_local] + out_mass[train_local]
    floater_w_np = out_mass[train_local] / np.maximum(tot_m, 1e-6)
    floater_weight_t = torch.as_tensor(floater_w_np, dtype=torch.float32, device=device)

    leak_couple_w_np = np.where(
        out_mass[train_local] > 0.25 * in_mass[train_local],
        np.clip(
            out_mass[train_local] / np.maximum(in_mass[train_local], 1e-4), 0.15, 2.0
        ),
        0.0,
    ).astype(np.float32)
    leak_couple_w_t = torch.as_tensor(
        leak_couple_w_np, dtype=torch.float32, device=device
    )

    optimizer = torch.optim.Adam(
        [
            {"params": [logits], "lr": 0.08},
            {"params": [log_scales], "lr": 0.025},
        ]
    )

    n_views = len(view_records)
    for step in range(1, steps + 1):
        v = view_records[(step - 1) % n_views]
        cam = v["cam"]
        optimizer.zero_grad(set_to_none=True)

        cand_op = torch.sigmoid(logits)
        clamped_log_sc = torch.minimum(torch.maximum(log_scales, min_log_sc), max_log_sc)
        cand_sc = torch.exp(clamped_log_sc)

        full_op = orig_op.clone()
        full_sc = start_scales.clone()
        full_op[train_t] = cand_op
        full_sc[train_t] = cand_sc

        pix, alphas, _ = rasterization(
            orig_xyz,
            orig_rot,
            full_sc,
            full_op,
            v["colors"],
            v["W"],
            v["K"],
            cam.width,
            cam.height,
            near_plane=cam.znear,
            far_plane=cam.zfar,
            packed=True,
            render_mode="RGB",
        )
        alpha = alphas[0, ..., 0].clamp(0.0, 1.0)
        rgb = (pix[0] + (1.0 - alpha[..., None])).clamp(0.0, 1.0)

        core_m, edge_m = v["core_mask"], v["edge_in_mask"]
        loss_in_core = (
            F.l1_loss(rgb[core_m], v["ref_rgb"][core_m])
            + 0.5 * F.relu(v["ref_alpha"][core_m] - alpha[core_m]).mean()
            if core_m.any()
            else torch.zeros((), device=device)
        )
        loss_in_edge = (
            F.l1_loss(rgb[edge_m], v["ref_rgb"][edge_m])
            + 0.25 * F.relu(v["ref_alpha"][edge_m] - alpha[edge_m]).mean()
            if edge_m.any()
            else torch.zeros((), device=device)
        )
        if v["has_neg"]:
            neg_m, rim_m = v["neg_mask"], v["rim_out_mask"]
            loss_out_neg = alpha[neg_m].sum() / v["fg_area"]
            loss_out_rim = (
                alpha[rim_m].sum() / v["rim_area"]
                if rim_m.any()
                else torch.zeros((), device=device)
            )
        else:
            loss_out_neg = torch.zeros((), device=device)
            loss_out_rim = torch.zeros((), device=device)

        loss_op_reg = ((1.0 - floater_weight_t) * (cand_op - init_op).abs()).mean()
        loss_sc_reg = (
            (1.0 - floater_weight_t)[:, None]
            * (clamped_log_sc - start_log_sc).abs()
        ).mean()
        loss = (
            6.0 * loss_in_core
            + 1.5 * loss_in_edge
            + 8.0 * loss_out_neg
            + 12.0 * loss_out_rim
            + 0.02 * loss_op_reg
            + 0.01 * loss_sc_reg
        )
        if speck_governance:
            sc_min_r = torch.exp((clamped_log_sc - orig_log_sc).min(dim=-1).values)
            speck_press = ((0.28 - sc_min_r) / 0.15).clamp(0.0, 1.0) * leak_couple_w_t
            loss_couple = (speck_press * cand_op).mean()
            loss = loss + 0.10 * loss_couple

        loss.backward()
        optimizer.step()
        with torch.no_grad():
            log_scales.clamp_(min=min_log_sc, max=max_log_sc)

    with torch.no_grad():
        final_log_sc_tr = log_scales.clamp(min=min_log_sc, max=max_log_sc)
        final_op_tr = torch.sigmoid(logits)
        final_sc_tr = torch.exp(final_log_sc_tr)
        final_op_all = orig_op.clone()
        final_sc_all = start_scales.clone()
        final_op_all[train_t] = final_op_tr
        final_sc_all[train_t] = final_sc_tr

        op_np = final_op_tr.cpu().numpy()
        drop = init_op.cpu().numpy() - op_np
        r_min_np = (
            torch.exp((final_log_sc_tr - orig_log_sc).min(dim=-1).values)
            .cpu()
            .numpy()
        )

        non_core_leaker = (out_mass[train_local] > 0.5 * in_mass[train_local]) | (
            max_view_out_ratio[train_local] > 0.85
        )
        if speck_governance:
            op_eff_np = op_np * np.clip(r_min_np / 0.28, 0.0, 1.0)
            prune_fade = non_core_leaker & (
                (op_np < 0.09) | ((drop >= 0.42) & (op_np < 0.22))
            )
            speck_leaker = (out_mass[train_local] > 0.20 * in_mass[train_local]) & (
                r_min_np < 0.28
            )
            prune_speck = speck_leaker & (
                (op_eff_np < 0.18) | (op_np < 0.35) | (drop >= 0.20)
            )
            prune_tr = prune_fade | prune_speck
            rem_speck = (
                (~prune_tr)
                & (out_mass[train_local] > 0.20 * in_mass[train_local])
                & (r_min_np < 0.28)
                & (op_np >= 0.15)
            )
            if rem_speck.any():
                op_np = op_np.copy()
                op_np[rem_speck] = np.minimum(op_np[rem_speck], 0.12)
                final_op_all[train_t] = torch.as_tensor(
                    op_np, dtype=torch.float32, device=device
                )
        else:
            prune_tr = non_core_leaker & (
                (op_np < 0.08) | ((drop >= 0.45) & (op_np < 0.20))
            )

        surviving_specks = (
            (~prune_tr)
            & (out_mass[train_local] > 0.20 * in_mass[train_local])
            & (r_min_np < 0.28)
            & (op_np >= 0.15)
        )
        speck_kept_count = int(surviving_specks.sum())

        keep_local = np.ones(len(fg_ids), dtype=bool)
        keep_local[train_local[prune_tr]] = False
        if not keep_local.any():
            keep_local[:] = True
        keep_idx = np.flatnonzero(keep_local)
        prune_idx = np.flatnonzero(~keep_local)
        keep_t = torch.as_tensor(keep_idx, dtype=torch.long, device=device)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = perf_counter() - t_start
    asset = ForegroundAsset(
        kept_ids=fg_ids[keep_idx].copy(),
        pruned_ids=fg_ids[prune_idx].copy(),
        scales=final_sc_all[keep_t].detach().cpu(),
        opacities=final_op_all[keep_t].reshape(-1, 1).detach().cpu(),
    )
    return asset, {
        "trainable": int(len(train_local)),
        "pruned": int(len(prune_idx)),
        "kept": int(len(keep_idx)),
        "speck_kept_count": speck_kept_count,
        "steps": int(steps),
        "speck_governance": bool(speck_governance),
        "seconds": round(elapsed, 3),
    }


def save_foreground_asset_ply(
    source_model: Any,
    asset: ForegroundAsset,
    save_path: str | Path,
) -> Path:
    """Export a ForegroundAsset to a 3DGS PLY file without mutating source_model."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    src_device = source_model._xyz.device
    idx = torch.as_tensor(asset.kept_ids, dtype=torch.long, device=src_device)
    xyz = (
        source_model._xyz.detach()[idx].cpu().numpy()
        if asset.xyz is None
        else asset.xyz.detach().cpu().numpy()
    )
    normals = np.zeros_like(xyz)
    f_dc = (
        source_model._features_dc.detach()[idx]
        .transpose(1, 2)
        .flatten(start_dim=1)
        .contiguous()
        .cpu()
        .numpy()
    )
    f_rest = (
        source_model._features_rest.detach()[idx]
        .transpose(1, 2)
        .flatten(start_dim=1)
        .contiguous()
        .cpu()
        .numpy()
    )
    if asset.opacities is not None:
        clamped_op = asset.opacities.detach().cpu().float().clamp(1e-6, 1.0 - 1e-6)
        opacities = torch.logit(clamped_op).reshape(-1, 1).numpy()
    else:
        opacities = source_model._opacity.detach()[idx].cpu().numpy()

    if asset.scales is not None:
        clamped_sc = asset.scales.detach().cpu().float().clamp_min(1e-8)
        scale = torch.log(clamped_sc).numpy()
    else:
        scale = source_model._scaling.detach()[idx].cpu().numpy()

    rotation = source_model._rotation.detach()[idx].cpu().numpy()
    attr_names = list(source_model.construct_list_of_attributes())
    attributes = np.concatenate(
        (xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1
    )
    return write_gaussian_ply(save_path, attr_names, [attributes], int(xyz.shape[0]))

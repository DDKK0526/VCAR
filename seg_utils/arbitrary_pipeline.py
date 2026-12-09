"""Six-stage arbitrary-query 3DGS segmentation pipeline.

Pipeline stages:
  1. Query coarse extraction & 3D support estimation (coarse.ply).
  2. Adaptive six-face / ring view planning & artifact-aware directional curation.
  3. DINOv3 three-zone mask construction & negative-exempt continuous voting (F0).
  4. Upstream hidden-background & multi-view visual-hull stripping (F0 -> F1, fine.ply).
  5. Occlusion-aware foreground edge refinement & collapsed-speck cleanup (segment.ply).
  6. Two-stage background remnant cleanup: Exposure Cleanup + Fast 3-Layer Depth-Slab
     Inpaint Contour Prune (background.ply).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Optional
import uuid

import cv2
import numpy as np
import torch

from gaussiansplatting.scene.gaussian_model import GaussianModel
from seg_utils import continuous_voting
from seg_utils.camera_registry import CameraRegistry
from seg_utils.camera_types import CameraSpec
from seg_utils.contour_prune import (
    run_geometric_interior_peel,
    run_inpaint_contour_prune,
)
from seg_utils.dino_gate import (
    DEFAULT_NEG_EXEMPT_THRESHOLD,
    ThreeZoneMask,
    build_three_zone_mask,
    upsample_patch_probability,
)
from seg_utils.edge_refinement import (
    apply_domain_abr,
    refine_foreground_edges,
    save_foreground_asset_ply,
)
from seg_utils.ensemble_utils import project_query_centers
from seg_utils.gaussian_model_scope import BorrowedGaussianModel, GaussianModelScope
from seg_utils.general_utils import (
    call_sam_video_segment,
    load_masks_from_folder,
    save_gs,
    validate_sam_service,
)
from seg_utils.hidden_bg_filter import filter_hidden_background
from seg_utils.object_support import (
    ObjectSupport,
    SceneBounds,
    estimate_scene_bounds,
)
from seg_utils.observations import (
    Observation,
    bind_observations,
    load_observation_manifest,
    save_observation_manifest,
)
from seg_utils.pipeline import SegmentationContext
from seg_utils.query_support import QuerySupportEvidence
from seg_utils.render_utils import (
    _render_pixel_contributions,
    mask_render_evidence,
    query_render_contributions,
    render_gsplat_camera,
)
from seg_utils.session import (
    ArbitraryViewConfig,
    SegmentationQuery,
    SegmentationSession,
)
from seg_utils.view_curation import (
    curate_completion_views,
    scale_camera_spec,
)


CAMERAS_FILENAME = "cameras.json"
PARAMS_FILENAME = "segmentation_params.json"
SEGMENT_FILENAME = "segment.ply"
COARSE_FILENAME = "coarse.ply"
FINE_FILENAME = "fine.ply"
COMPRESSION_FILENAME = "compression.ply"
BACKGROUND_FILENAME = "background.ply"
EVIDENCE_MAX_DIMENSION = 1024
COMPLETION_MAX_DIMENSION = 1024


@dataclass(frozen=True)
class ArbitraryPostprocessState:
    """In-memory bindings needed to tune one completed Viser result."""

    session: SegmentationSession
    observations: tuple[Observation, ...]
    vote_source_path: Path
    baseline_path: Path
    planning_target: tuple[float, float, float]
    fit_observations: tuple[Observation, ...] = ()
    evidence_path: Optional[Path] = None
    votes_path: Optional[Path] = None
    view_weights_by_id: dict[str, float] = field(default_factory=dict)

    def resolve_baseline_path(self, params: dict[str, Any] | None = None) -> Path:
        """Resolve a revision's baseline, with a fallback for legacy results."""
        if params is None:
            from seg_utils.result_diagnostics import resolve_active_result_dir

            active_dir = resolve_active_result_dir(self.session.output_dir)
            params = _load_result_params(active_dir)
        if "baseline_path" not in params:
            return self.baseline_path

        relative = params["baseline_path"]
        if (
            not isinstance(relative, str)
            or not relative.strip()
            or Path(relative).is_absolute()
        ):
            raise ValueError(f"Invalid published baseline path: {relative!r}")
        root = Path(self.session.output_dir).resolve()
        path = (root / relative).resolve()
        if path == root or not path.is_relative_to(root):
            raise ValueError(
                f"Published baseline path must be inside the result root: {relative}"
            )
        return path

    @property
    def supports_voting_update(self) -> bool:
        return (self.evidence_path is not None) or (self.votes_path is not None)

    @property
    def active_fit_observations(self) -> tuple[Observation, ...]:
        return self.fit_observations if self.fit_observations else self.observations


def _original_ply_path(ctx: SegmentationContext) -> Path:
    return Path(ctx.ply_path)


def _load_gaussians(
    ctx: SegmentationContext,
    ply_path: Optional[str | Path] = None,
) -> GaussianModel:
    gaussians = GaussianModel(ctx.sh_degree)
    gaussians.load_ply(str(ply_path or _original_ply_path(ctx)))
    return gaussians


def _source_model_scope(ctx: Any, borrowed: BorrowedGaussianModel | None = None):
    """Borrow the validated Viewer source or own an offline stage's model."""
    path = _original_ply_path(ctx)
    if borrowed is None:
        return GaussianModelScope(ctx.sh_degree, path)
    borrowed.require_match(path, ctx.sh_degree, ctx.background.device)
    return nullcontext(borrowed)


def _release_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def inspect_scene_bounds(ctx: SegmentationContext) -> SceneBounds:
    """Load only the trained PLY and estimate navigation bounds."""
    gaussians = _load_gaussians(ctx)
    bounds = estimate_scene_bounds(gaussians.get_xyz)
    del gaussians
    _release_cuda()
    return bounds


def render_camera_preview(
    ctx: SegmentationContext,
    camera_spec: CameraSpec,
    ply_path: Optional[str | Path] = None,
) -> np.ndarray:
    """Render one explicit camera and release its Gaussian model afterward."""
    gaussians = _load_gaussians(ctx, ply_path)
    camera = camera_spec.to_render_camera()
    image, alphas, render_meta = render_gsplat_camera(
        gaussians,
        camera,
        camera_spec.width,
        camera_spec.height,
        znear=camera_spec.znear,
        zfar=camera_spec.zfar,
        backgrounds=ctx.background,
    )
    del gaussians, camera, alphas, render_meta
    _release_cuda()
    return image


def _create_stage_directory(parent: Path, name: str) -> Path:
    path = parent / name
    if path.exists():
        raise FileExistsError(
            f"Refusing to replace an existing arbitrary-view stage: {path}"
        )
    path.mkdir(parents=True)
    return path


def _save_rgb(path: Path, image_rgb: np.ndarray) -> None:
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), image_bgr):
        raise OSError(f"Could not write rendered frame: {path}")


def _sam_prompt(query: SegmentationQuery) -> tuple[list, Optional[list]]:
    points = [[point[0], point[1], 1] for point in query.fg_points]
    points.extend([[point[0], point[1], 0] for point in query.bg_points])
    boxes = [query.box] if query.box else None
    return points, boxes


def _scale_query_for_camera(
    query: SegmentationQuery,
    source_camera: CameraSpec,
    target_camera: CameraSpec,
) -> SegmentationQuery:
    """Scale pixel-space prompt coordinates when completion frames are downscaled."""
    if (
        source_camera.width == target_camera.width
        and source_camera.height == target_camera.height
    ):
        return query
    sx = float(target_camera.width) / float(source_camera.width)
    sy = float(target_camera.height) / float(source_camera.height)
    fg_points = [[int(round(p[0] * sx)), int(round(p[1] * sy))] for p in query.fg_points]
    bg_points = [[int(round(p[0] * sx)), int(round(p[1] * sy))] for p in query.bg_points]
    box = (
        [
            int(round(query.box[0] * sx)),
            int(round(query.box[1] * sy)),
            int(round(query.box[2] * sx)),
            int(round(query.box[3] * sy)),
        ]
        if query.box
        else None
    )
    return replace(query, fg_points=fg_points, bg_points=bg_points, box=box)


def _call_sam(
    frame_folder: Path,
    query: SegmentationQuery,
    api_url: str,
    *,
    save_segframes: bool = False,
) -> tuple[Path, dict[int, dict[str, float | None]]]:
    points, boxes = _sam_prompt(query)
    result = call_sam_video_segment(
        frame_folder=str(frame_folder),
        first_frame_idx=0,
        points=points,
        boxes=boxes,
        text=(query.text.strip() if query.text and query.text.strip() else None),
        object_name=query.object_name,
        api_url=f"{api_url.rstrip('/')}/segment",
        save_segframes=save_segframes,
    )
    if not result.get("success"):
        raise RuntimeError(
            f"SAM segmentation failed: {result.get('message', result)}"
        )
    try:
        mask_folder = result["result_paths"][query.object_name]["mask_folder"]
    except KeyError as error:
        raise RuntimeError(
            "SAM response did not contain the requested object"
        ) from error
    path = Path(mask_folder)
    if not path.is_dir():
        raise FileNotFoundError(f"SAM mask directory does not exist: {path}")

    raw_quality = result.get("frame_quality", {}).get(query.object_name, [])
    if not isinstance(raw_quality, list):
        raise RuntimeError("SAM response frame_quality must be an object list")
    quality_by_frame: dict[int, dict[str, float | None]] = {}
    for record_index, raw_record in enumerate(raw_quality):
        if not isinstance(raw_record, dict):
            raise RuntimeError(
                f"SAM frame_quality record {record_index} must be an object"
            )
        frame_idx = raw_record.get("frame_idx")
        if (
            isinstance(frame_idx, bool)
            or not isinstance(frame_idx, int)
            or frame_idx < 0
        ):
            raise RuntimeError(
                f"SAM frame_quality record {record_index} has invalid frame_idx"
            )
        if frame_idx in quality_by_frame:
            raise RuntimeError(
                f"SAM frame_quality contains duplicate frame {frame_idx}"
            )
        metrics: dict[str, float | None] = {}
        for field_name in (
            "predicted_iou",
            "effective_iou",
            "object_probability",
        ):
            value = raw_record.get(field_name)
            if value is None:
                metrics[field_name] = None
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RuntimeError(
                    f"SAM frame_quality frame {frame_idx} has invalid {field_name}"
                )
            numeric = float(value)
            if not np.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
                raise RuntimeError(
                    f"SAM frame_quality frame {frame_idx} has out-of-range {field_name}"
                )
            metrics[field_name] = numeric
        quality_by_frame[frame_idx] = metrics
    return path, quality_by_frame


def _write_observation_mapping(
    path: Path,
    stage: str,
    camera_specs: list[CameraSpec],
    mask_folder: Optional[Path] = None,
) -> None:
    save_observation_manifest(
        path=path,
        stage=stage,
        camera_specs=camera_specs,
        mask_folder=mask_folder,
    )


def _mask_is_usable(mask: np.ndarray, minimum_ratio: float) -> bool:
    return float((mask > 0).mean()) > minimum_ratio


def _freeze_query_anchor(
    mask_folder: Path,
    initial: dict[str, Any],
    object_name: str,
) -> None:
    """Restore the accepted query mask in both persisted and voting evidence."""
    if mask_folder.resolve() == Path(initial["mask_folder"]).resolve():
        raise ValueError("Completion SAM must not overwrite the original query output")
    mask = (initial["query_observation"].mask > 0).astype(np.uint8)
    zero_files = [
        path
        for path in mask_folder.iterdir()
        if path.suffix.lower() in {".jpg", ".png"}
        and path.stem.isdigit()
        and int(path.stem) == 0
    ]
    if len(zero_files) > 1:
        raise ValueError("Completion SAM returned duplicate query mask files")
    mask_path = zero_files[0] if zero_files else mask_folder / "00000.jpg"
    if not cv2.imwrite(str(mask_path), mask * 255):
        raise OSError(f"Could not preserve the query mask: {mask_path}")
    segframe_dir = mask_folder.parent / f"{object_name}_segframe"
    segframe_dir.mkdir(exist_ok=True)
    rgb = np.where(mask[..., None] > 0, initial["query_rgb"], 255).astype(np.uint8)
    _save_rgb(segframe_dir / "00000.jpg", rgb)


def _collect_observations(
    mapping_path: Path,
    mask_folder: Path,
    camera_registry: CameraRegistry,
    render_cameras_by_id: dict[str, Any],
    minimum_ratio: float,
) -> tuple[list[Observation], list[int]]:
    manifest = load_observation_manifest(mapping_path)
    if manifest.mask_folder is None:
        raise ValueError("Observation manifest is not bound to a SAM mask folder")
    if Path(manifest.mask_folder).resolve() != mask_folder.resolve():
        raise ValueError(
            "Observation manifest mask folder does not match the current SAM result"
        )
    masks_by_frame = load_masks_from_folder(str(mask_folder))
    return bind_observations(
        manifest=manifest,
        masks_by_frame=masks_by_frame,
        camera_registry=camera_registry,
        render_cameras_by_id=render_cameras_by_id,
        mask_is_usable=lambda mask: _mask_is_usable(mask, minimum_ratio),
    )


def _target_identity_metrics(
    observation: Observation,
    support_xyz: np.ndarray,
) -> dict[str, Any]:
    """Check identity against trusted 3D support, independently of SAM's score."""
    camera = observation.camera_spec
    xyz = np.asarray(support_xyz, dtype=np.float32)
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or not len(xyz)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Trusted support must contain finite 3D points")
    points = xyz @ camera.world_to_camera[:3, :3].T + camera.world_to_camera[:3, 3]
    front = points[:, 2] > camera.znear
    projected = points @ camera.intrinsics.T
    uv = projected[:, :2] / np.maximum(points[:, 2:3], 1e-8)
    inside = (
        front
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < camera.width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < camera.height)
    )
    coverage = 0.0
    region_ratio = 0.0
    if inside.any():
        pixels = np.unique(np.floor(uv[inside]).astype(np.int64), axis=0)
        coverage = float((observation.mask[pixels[:, 1], pixels[:, 0]] > 0).mean())
        lo, hi = np.quantile(uv[inside], [0.01, 0.99], axis=0)
        margin = np.maximum((hi - lo) * 0.35, 4.0)
        lo = np.maximum(np.floor(lo - margin), 0).astype(int)
        hi = np.minimum(
            np.ceil(hi + margin) + 1, [camera.width, camera.height]
        ).astype(int)
        mask = observation.mask > 0
        region_ratio = float(
            mask[lo[1] : hi[1], lo[0] : hi[0]].sum() / max(int(mask.sum()), 1)
        )
    return {
        "target_identity_check_applied": True,
        "anchor_in_frame_ratio": float(inside.mean()),
        "anchor_mask_coverage": coverage,
        "mask_inside_target_region_ratio": region_ratio,
    }


def _mask_quality_metrics(
    observation: Observation,
    query_observation: Observation,
    planning_target: np.ndarray,
    sam_quality: dict[str, float | None],
    predicted_iou_threshold: float,
    support_xyz: np.ndarray | None = None,
) -> dict[str, Any]:
    """Combine geometric failures with SAM's native mask-IoU prediction."""
    foreground = np.asarray(observation.mask) > 0
    height, width = foreground.shape
    area_ratio = float(foreground.mean())
    margin = max(1, int(round(min(height, width) * 0.01)))
    border_sides = {
        "top": bool(foreground[:margin, :].any()),
        "bottom": bool(foreground[-margin:, :].any()),
        "left": bool(foreground[:, :margin].any()),
        "right": bool(foreground[:, -margin:].any()),
    }
    border_side_count = sum(border_sides.values())

    query_foreground = np.asarray(query_observation.mask) > 0
    query_area_ratio = float(query_foreground.mean())
    target = np.asarray(planning_target, dtype=np.float32)
    query_distance = float(
        np.linalg.norm(query_observation.camera_spec.position - target)
    )
    observation_distance = float(
        np.linalg.norm(observation.camera_spec.position - target)
    )
    expected_area_ratio = min(
        1.0,
        query_area_ratio * (query_distance / max(observation_distance, 1e-6)) ** 2,
    )
    scale_ratio = area_ratio / max(expected_area_ratio, 1e-8)

    rejection_reasons = []
    partial_reasons = []
    is_query = observation.camera_id == query_observation.camera_id
    identity_metrics = {}
    if not is_query:
        if area_ratio >= 0.92:
            rejection_reasons.append("mask_covers_almost_entire_frame")
        if border_side_count >= 3:
            partial_reasons.append("mask_is_severely_cropped")
        predicted_iou = sam_quality.get("predicted_iou")
        if predicted_iou is not None and predicted_iou < predicted_iou_threshold:
            rejection_reasons.append("sam_predicted_iou_below_threshold")
        if support_xyz is not None:
            identity_metrics = _target_identity_metrics(observation, support_xyz)
            if identity_metrics["anchor_in_frame_ratio"] < 0.5:
                partial_reasons.append("trusted_target_severely_cropped")
            if identity_metrics["anchor_mask_coverage"] < 0.5:
                partial_reasons.append("mask_partially_covers_trusted_target")
            if identity_metrics["mask_inside_target_region_ratio"] < 0.5:
                partial_reasons.append("mask_extends_beyond_trusted_target")
            if (
                identity_metrics["anchor_in_frame_ratio"] >= 0.5
                and identity_metrics["anchor_mask_coverage"] == 0.0
                and identity_metrics["mask_inside_target_region_ratio"] == 0.0
            ):
                rejection_reasons.append("mask_misses_trusted_target")

    predicted_iou = sam_quality.get("predicted_iou")
    if is_query:
        evidence_state = "reliable_query_anchor"
    elif rejection_reasons:
        evidence_state = "invalid"
    elif partial_reasons:
        evidence_state = "positive_only"
    elif predicted_iou is None:
        evidence_state = "unrated"
    else:
        evidence_state = "reliable"

    return {
        "sam_frame_idx": observation.sam_frame_idx,
        "camera_id": observation.camera_id,
        "accepted": not rejection_reasons,
        "evidence_state": evidence_state,
        "rejection_reasons": rejection_reasons,
        "partial_reasons": partial_reasons,
        "vote_mode": (
            "query_anchor"
            if is_query
            else "rendered_positive_only"
            if partial_reasons
            else "rendered_full"
        ),
        "predicted_iou": predicted_iou,
        "effective_iou": sam_quality.get("effective_iou"),
        "object_probability": sam_quality.get("object_probability"),
        "predicted_iou_threshold": predicted_iou_threshold,
        "mask_area_ratio": area_ratio,
        "border_sides": border_sides,
        "border_side_count": border_side_count,
        "camera_distance": observation_distance,
        "expected_area_ratio_from_query": expected_area_ratio,
        "area_scale_ratio": scale_ratio,
        "scale_model_applied": False,
        **identity_metrics,
    }


def _filter_observation_quality(
    observations: list[Observation],
    query_camera_id: str,
    planning_target: np.ndarray,
    sam_quality_by_frame: dict[int, dict[str, float | None]],
    predicted_iou_threshold: float,
    require_predicted_iou: bool,
    support_xyz: np.ndarray | None = None,
) -> tuple[list[Observation], list[dict[str, Any]]]:
    """Reject geometric failures and low-confidence SAM masks."""
    query_matches = [
        item for item in observations if item.camera_id == query_camera_id
    ]
    if len(query_matches) != 1:
        raise ValueError(
            "Adaptive completion must retain exactly one query observation"
        )
    query_observation = query_matches[0]
    quality_records = []
    for item in observations:
        sam_quality = sam_quality_by_frame.get(item.sam_frame_idx, {})
        if (
            require_predicted_iou
            and item.camera_id != query_camera_id
            and sam_quality.get("predicted_iou") is None
        ):
            raise RuntimeError(
                "SAM response is missing predicted_iou for completion frame "
                f"{item.sam_frame_idx} ({item.camera_id}). Restart the updated "
                "sam3_segment_api.py service before running multi-view completion."
            )
        quality_records.append(
            _mask_quality_metrics(
                item,
                query_observation,
                planning_target,
                sam_quality,
                predicted_iou_threshold,
                support_xyz,
            )
        )
    accepted = [
        replace(item, vote_mode=quality["vote_mode"])
        for item, quality in zip(observations, quality_records)
        if quality["accepted"]
    ]
    return accepted, quality_records


def _dino_gate_cache_signature(config: ArbitraryViewConfig) -> dict[str, Any]:
    """Bind baked DINO three-zone settings without requiring model weights during retuning."""
    if not getattr(config, "use_dino_local_positive_gate", False):
        return {"enabled": False}
    from seg_utils.dino_gate import DINO_GATE_VERSION

    return {
        "enabled": True,
        "version": DINO_GATE_VERSION,
        "model_path": getattr(config, "dino_model_path", ""),
        "threshold": float(getattr(config, "dino_local_positive_threshold", 0.5)),
        "negative_exempt_threshold": float(
            getattr(
                config,
                "dino_negative_exempt_threshold",
                DEFAULT_NEG_EXEMPT_THRESHOLD,
            )
        ),
    }


def _prepare_dino_three_zone_masks(
    session: SegmentationSession,
    initial: dict[str, Any],
    observations: list[Observation],
    completion_dir: Path,
    *,
    frames_rgb: dict[str, np.ndarray] | None = None,
) -> tuple[
    dict[str, ThreeZoneMask],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, Any],
]:
    """Fit a fresh Query DINO head and build ThreeZoneMask objects for all views."""
    neg_exempt_thresh = float(
        getattr(
            session.config,
            "dino_negative_exempt_threshold",
            DEFAULT_NEG_EXEMPT_THRESHOLD,
        )
    )
    info: dict[str, Any] = {
        "enabled": session.config.use_dino_local_positive_gate,
        "status": "disabled",
        "negative_exempt_threshold": neg_exempt_thresh,
    }
    masks_by_id: dict[str, ThreeZoneMask] = {}
    gated_masks: dict[str, np.ndarray] = {}
    exempt_masks: dict[str, np.ndarray] = {}

    query_id = session.query.query_camera_id
    for item in observations:
        if item.camera_id == query_id:
            masks_by_id[item.camera_id] = build_three_zone_mask(
                item.mask, allows_negative=True
            )

    if not session.config.use_dino_local_positive_gate:
        for item in observations:
            if item.camera_id == query_id:
                continue
            allows_neg = item.vote_mode != "rendered_positive_only"
            masks_by_id[item.camera_id] = build_three_zone_mask(
                item.mask, allows_negative=allows_neg
            )
        return masks_by_id, gated_masks, exempt_masks, info

    from seg_utils.dino_gate import DinoLocalPositiveGate

    directory = completion_dir / "dino_local_positive"
    directory.mkdir(exist_ok=True)
    mask_dir = directory / "masks"
    mask_dir.mkdir(exist_ok=True)
    exempt_dir = directory / "exempt_masks"
    exempt_dir.mkdir(exist_ok=True)

    if session.dino_provider is None:
        gate = DinoLocalPositiveGate(session.config.dino_model_path, device="cuda")
    else:
        gate = session.dino_provider.new_gate(
            session.config.dino_model_path, device="cuda"
        )

    query_obs = initial["query_observation"]
    query_rgb_mem = initial.get("query_rgb")
    if query_rgb_mem is not None and query_rgb_mem.shape[:2] == (
        query_obs.camera_spec.height,
        query_obs.camera_spec.width,
    ):
        query_rgb_input = query_rgb_mem
    else:
        query_frame = session.output_dir / "query/frames/00000.jpg"
        rgb_bgr = cv2.imread(str(query_frame))
        if rgb_bgr is None:
            raise OSError(f"Cannot read DINO Query RGB: {query_frame}")
        query_rgb_input = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    training = gate.fit(
        query_rgb_input,
        query_obs.mask,
        query_obs.camera_spec,
        initial["support"],
    )
    gate.save_patch_diagnostics(directory / "query_patches.npz", training=True)
    patch_dir = directory / "patches"
    patch_dir.mkdir(exist_ok=True)
    info.update(
        status=training["status"],
        reason=training.get("reason"),
        threshold=session.config.dino_local_positive_threshold,
        negative_exempt_threshold=neg_exempt_thresh,
        query_training=training,
        masks="completion/dino_local_positive/masks",
        exempt_masks="completion/dino_local_positive/exempt_masks",
        views=[],
    )

    if training["status"] == "ready":
        supp_obs = [item for item in observations if item.camera_id != query_id]
        batch_inputs: list[tuple[np.ndarray, np.ndarray, CameraSpec]] = []
        for item in supp_obs:
            rgb_mem = frames_rgb.get(item.camera_id) if frames_rgb is not None else None
            if rgb_mem is not None and rgb_mem.shape[:2] == (
                item.camera_spec.height,
                item.camera_spec.width,
            ):
                rgb_in = rgb_mem
            else:
                frame = completion_dir / "frames" / f"{item.sam_frame_idx:05d}.jpg"
                rgb_bgr = cv2.imread(str(frame))
                if rgb_bgr is None:
                    raise OSError(f"Cannot read DINO supplemental RGB: {frame}")
                rgb_in = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            batch_inputs.append((rgb_in, item.mask, item.camera_spec))

        batch_outputs = gate.filter_masks_batch(
            batch_inputs,
            session.config.dino_local_positive_threshold,
            negative_exempt_threshold=neg_exempt_thresh,
        )
        def _write_dino_artifacts(
            dest_fg: Path,
            arr_fg: np.ndarray,
            dest_ex: Path,
            arr_ex: np.ndarray,
            dest_patch: Path,
            patches_dict: dict[str, Any] | None,
        ) -> None:
            if not cv2.imwrite(str(dest_fg), arr_fg):
                raise OSError(f"Cannot save DINO foreground mask: {dest_fg}")
            if not cv2.imwrite(str(dest_ex), arr_ex):
                raise OSError(f"Cannot save DINO exempt mask: {dest_ex}")
            if patches_dict is not None:
                np.savez(dest_patch, **patches_dict)

        with ThreadPoolExecutor(max_workers=4) as io_pool:
            dino_futures = []
            for item, (gated_u8, exempt_u8, full_prob, view_patches, metrics) in zip(
                supp_obs, batch_outputs
            ):
                gated_masks[item.camera_id] = gated_u8
                exempt_masks[item.camera_id] = exempt_u8
                dino_futures.append(
                    io_pool.submit(
                        _write_dino_artifacts,
                        mask_dir / f"{item.sam_frame_idx:05d}.png",
                        gated_u8,
                        exempt_dir / f"{item.sam_frame_idx:05d}.png",
                        exempt_u8,
                        patch_dir / f"{item.sam_frame_idx:05d}.npz",
                        view_patches,
                    )
                )
                allows_neg = item.vote_mode != "rendered_positive_only"
                masks_by_id[item.camera_id] = build_three_zone_mask(
                    item.mask,
                    gated_u8,
                    exempt_u8,
                    allows_negative=allows_neg,
                    dino_prob=full_prob,
                    neg_exempt_threshold=neg_exempt_thresh,
                )
                info["views"].append(
                    dict(
                        metrics,
                        camera_id=item.camera_id,
                        sam_frame_idx=item.sam_frame_idx,
                    )
                )
            for fut in dino_futures:
                fut.result()
    else:
        for item in observations:
            if item.camera_id == query_id:
                continue
            allows_neg = item.vote_mode != "rendered_positive_only"
            masks_by_id[item.camera_id] = build_three_zone_mask(
                item.mask, allows_negative=allows_neg
            )

    if session.dino_provider is not None:
        info["backbone_preparation"] = session.dino_provider.diagnostics()
    del gate
    _release_cuda()
    return masks_by_id, gated_masks, exempt_masks, info


def _saved_three_zone_masks(
    session: SegmentationSession,
    observations: tuple[Observation, ...] | list[Observation],
) -> tuple[
    dict[str, ThreeZoneMask],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    """Reconstruct ThreeZoneMask objects from saved completion files without loading DINO."""
    masks_by_id: dict[str, ThreeZoneMask] = {}
    gated_masks: dict[str, np.ndarray] = {}
    exempt_masks: dict[str, np.ndarray] = {}
    neg_exempt_thresh = float(
        getattr(
            session.config,
            "dino_negative_exempt_threshold",
            DEFAULT_NEG_EXEMPT_THRESHOLD,
        )
    )

    directory = session.output_dir / "completion/dino_local_positive"
    quality_path = directory / "quality.json"
    dino_ready = False
    records_by_cam: dict[str, dict[str, Any]] = {}
    if session.config.use_dino_local_positive_gate and quality_path.is_file():
        info = json.loads(quality_path.read_text(encoding="utf-8"))
        dino_ready = info.get("status") == "ready"
        records_by_cam = {
            row["camera_id"]: row for row in info.get("views", []) if "camera_id" in row
        }

    for item in observations:
        is_query = (
            getattr(item.camera_spec, "source", None) == "query"
            or item.camera_id == session.query.query_camera_id
        )
        if is_query:
            masks_by_id[item.camera_id] = build_three_zone_mask(
                item.mask, allows_negative=True
            )
            continue

        allows_neg = item.vote_mode != "rendered_positive_only"
        if not dino_ready:
            masks_by_id[item.camera_id] = build_three_zone_mask(
                item.mask, allows_negative=allows_neg
            )
            continue

        record = records_by_cam.get(item.camera_id)
        if record is None or record.get("sam_frame_idx") != item.sam_frame_idx:
            raise ValueError(
                "Saved DINO camera/frame mapping is incomplete; rerun segmentation"
            )
        gated_path = directory / "masks" / f"{item.sam_frame_idx:05d}.png"
        gated = cv2.imread(str(gated_path), cv2.IMREAD_GRAYSCALE)
        if gated is None or gated.shape != item.mask.shape:
            raise ValueError(f"Missing or mismatched saved DINO mask: {gated_path}")
        if np.any((gated > 0) & (item.mask == 0)):
            raise ValueError(
                f"Saved DINO mask expands the original SAM mask: {gated_path}"
            )
        gated_masks[item.camera_id] = gated

        exempt_path = directory / "exempt_masks" / f"{item.sam_frame_idx:05d}.png"
        patch_path = directory / "patches" / f"{item.sam_frame_idx:05d}.npz"
        dino_prob = None
        if patch_path.is_file():
            with np.load(patch_path, allow_pickle=False) as pdata:
                pdict = {k: pdata[k] for k in pdata.files}
            dino_prob = upsample_patch_probability(
                pdict, item.camera_spec.height, item.camera_spec.width
            )

        if exempt_path.is_file():
            exempt = cv2.imread(str(exempt_path), cv2.IMREAD_GRAYSCALE)
        elif dino_prob is not None:
            exempt = (
                ((item.mask == 0) & (dino_prob >= neg_exempt_thresh)).astype(np.uint8)
                * 255
            )
        else:
            exempt = np.zeros_like(gated)
        exempt_masks[item.camera_id] = exempt

        masks_by_id[item.camera_id] = build_three_zone_mask(
            item.mask,
            gated,
            exempt,
            allows_negative=allows_neg,
            dino_prob=dino_prob,
            neg_exempt_threshold=neg_exempt_thresh,
        )
    return masks_by_id, gated_masks, exempt_masks


def _continuous_evidence(
    session: SegmentationSession,
    coarse_path: Path,
    indices: np.ndarray,
    observations: list[Observation] | tuple[Observation, ...],
    gaussians: GaussianModel,
    masks: dict[str, np.ndarray],
    *,
    masks_by_id: dict[str, ThreeZoneMask] | None = None,
    exempt_masks: dict[str, np.ndarray] | None = None,
    require_full_query: bool = True,
    source_model: BorrowedGaussianModel | None = None,
) -> np.ndarray:
    """Compute or load three-zone continuous contribution evidence [pool, views, 3]."""
    indices = np.asarray(indices, dtype=np.int64)
    source = _original_ply_path(session.ctx)
    binding = continuous_voting.completion_binding(
        source,
        coarse_path,
        indices,
        observations,
        masks,
        _dino_gate_cache_signature(session.config),
        exempt_masks=exempt_masks,
    )
    path = session.output_dir / continuous_voting.EVIDENCE_FILENAME
    cached = continuous_voting.load_cache(path, binding)
    queries = [
        i
        for i, item in enumerate(observations)
        if item.camera_spec.source == "query"
        or item.camera_id == session.query.query_camera_id
    ]
    if len(queries) != 1:
        raise ValueError("Continuous voting requires exactly one full-scene Query")
    query_column = queries[0]
    query = observations[query_column]
    full_query = False
    if cached is not None:
        evidence = cached["evidence"]
        full_query = bool(cached["full_query"].item())
        if evidence.shape != (len(indices), len(observations), 3):
            raise ValueError(
                "Continuous cache shape does not match coarse rows and views"
            )
        if full_query or not require_full_query:
            return evidence
    else:
        evidence = np.zeros((len(indices), len(observations), 3), dtype=np.float32)
        for column, item in enumerate(observations):
            if column == query_column:
                continue
            if item.vote_mode not in {"rendered_full", "rendered_positive_only"}:
                raise ValueError(
                    "Continuous voting requires saved rendered completion modes"
                )
            tz = (
                masks_by_id[item.camera_id]
                if masks_by_id is not None and item.camera_id in masks_by_id
                else build_three_zone_mask(
                    item.mask,
                    masks.get(item.camera_id),
                    (exempt_masks or {}).get(item.camera_id),
                    allows_negative=(item.vote_mode != "rendered_positive_only"),
                )
            )
            cam_s = scale_camera_spec(item.camera_spec, EVIDENCE_MAX_DIMENSION)
            tz_s = tz.resize(cam_s.width, cam_s.height)
            weights = np.stack(
                [
                    tz_s.allowed_foreground.astype(np.float32),
                    np.ones((cam_s.height, cam_s.width), dtype=np.float32),
                    tz_s.positive.astype(np.float32),
                ],
                axis=-1,
            )
            contrib = _render_pixel_contributions(gaussians, cam_s, weights)
            evidence[:, column, :] = contrib.detach().cpu().numpy()

    query_path = session.output_dir / "query" / continuous_voting.QUERY_EVIDENCE_FILENAME
    query_binding = continuous_voting.query_binding(source, indices, query)
    query_cache = continuous_voting.load_cache(query_path, query_binding)
    if query_cache is None and require_full_query:
        with _source_model_scope(session.ctx, source_model) as full:
            rows = torch.from_numpy(indices).to(full.model.get_xyz.device)
            if rows.numel() and int(rows.max()) >= len(full.model.get_xyz):
                raise ValueError("Coarse source rows are outside the original scene")
            if not torch.allclose(full.model.get_xyz[rows], gaussians.get_xyz):
                raise ValueError(
                    "Coarse geometry no longer matches the original source rows"
                )
            values = (
                mask_render_evidence(full.model, query.camera_spec, query.mask)[rows]
                .detach()
                .cpu()
                .numpy()
            )
        continuous_voting.save_cache(query_path, query_binding, evidence=values)
        query_cache = {"evidence": values}
    if query_cache is not None:
        values = query_cache["evidence"]
        if values.shape != (len(indices), 2):
            raise ValueError("Full-scene Query evidence does not match coarse rows")
        evidence[:, query_column, :2] = values
        evidence[:, query_column, 2] = values[:, 0]
        full_query = True
    continuous_voting.save_cache(
        path, binding, evidence=evidence, full_query=full_query
    )
    return evidence


def _continuous_selection(
    evidence: np.ndarray,
    observations: list[Observation] | tuple[Observation, ...],
    threshold: float,
    *,
    view_weights_by_id: dict[str, float] | None = None,
) -> continuous_voting.ContinuousSelection:
    negative_views = [
        item.vote_mode != "rendered_positive_only" for item in observations
    ]
    view_weights = (
        [float(view_weights_by_id.get(item.camera_id, 1.0)) for item in observations]
        if view_weights_by_id
        else None
    )
    return continuous_voting.aggregate(
        evidence,
        negative_views,
        threshold=threshold,
        view_weights=view_weights,
    )


def run_query_segmentation(
    session: SegmentationSession,
    *,
    query_rgb: np.ndarray | None = None,
    retain_evidence: bool = False,
    prepared_mask: Any = None,
    source_model: BorrowedGaussianModel | None = None,
) -> dict[str, Any]:
    """Run SAM and Gaussian lifting on the frozen query view."""
    session.query.validate()
    session.config.validate()
    query_camera_spec = session.cameras.get(session.query.query_camera_id)
    if prepared_mask is not None:
        prepared_mask.require_match(
            query_camera_spec, session.query, query_rgb, session.config.api_url
        )

    with _source_model_scope(session.ctx, source_model) as source:
        return _run_query_with_model(
            session, source.model, query_rgb, retain_evidence, prepared_mask
        )


def _run_query_with_model(
    session: SegmentationSession,
    gaussians: GaussianModel,
    query_rgb: np.ndarray | None,
    retain_evidence: bool,
    prepared_mask: Any,
) -> dict[str, Any]:
    """Compute Query evidence without taking ownership of model parameters."""
    query_camera_spec = session.cameras.get(session.query.query_camera_id)
    query_dir = _create_stage_directory(session.output_dir, "query")
    frame_dir = query_dir / "frames"
    frame_dir.mkdir()

    query_camera = query_camera_spec.to_render_camera()
    if query_rgb is None:
        query_rgb, query_alphas, query_render_meta = render_gsplat_camera(
            gaussians,
            query_camera,
            query_camera_spec.width,
            query_camera_spec.height,
            znear=query_camera_spec.znear,
            zfar=query_camera_spec.zfar,
            backgrounds=session.ctx.background,
        )
        del query_alphas, query_render_meta
    if prepared_mask is None:
        _save_rgb(frame_dir / "00000.jpg", query_rgb)
    mapping_path = query_dir / "frame_mapping.json"
    _write_observation_mapping(mapping_path, "query", [query_camera_spec])

    if prepared_mask is None:
        mask_folder, quality = _call_sam(
            frame_dir, session.query, session.config.api_url
        )
        (query_dir / "sam_quality.json").write_text(
            json.dumps(quality, indent=2), encoding="utf-8"
        )
    else:
        mask_folder = prepared_mask.save(query_dir)
    _write_observation_mapping(
        mapping_path, "query", [query_camera_spec], mask_folder
    )
    query_observations, _ = _collect_observations(
        mapping_path=mapping_path,
        mask_folder=mask_folder,
        camera_registry=session.cameras,
        render_cameras_by_id={query_camera_spec.camera_id: query_camera},
        minimum_ratio=session.config.empty_mask_threshold,
    )
    if len(query_observations) != 1:
        del query_camera
        _release_cuda()
        raise ValueError("The query view produced an empty SAM mask")
    query_observation = query_observations[0]

    projection = project_query_centers(
        gaussians.get_xyz, query_camera, query_observation.mask
    )
    coarse_indices = projection.indices.detach().cpu()
    if coarse_indices.numel() == 0:
        del query_camera
        _release_cuda()
        raise ValueError("The query mask selected no Gaussians")

    coarse_path = session.output_dir / COARSE_FILENAME
    save_gs(gaussians, coarse_indices, str(coarse_path))
    coarse_xyz = (
        gaussians.get_xyz[coarse_indices.to(gaussians.get_xyz.device)]
        .detach()
        .cpu()
        .numpy()
    )

    evidence = mask_render_evidence(
        gaussians, query_camera_spec, query_observation.mask
    )
    query_binding = continuous_voting.query_binding(
        _original_ply_path(session.ctx), coarse_indices.numpy(), query_observation
    )
    continuous_voting.save_cache(
        query_dir / continuous_voting.QUERY_EVIDENCE_FILENAME,
        query_binding,
        evidence=evidence[coarse_indices.to(evidence.device)].cpu().numpy(),
    )
    del evidence

    contributions = query_render_contributions(
        gaussians,
        query_camera_spec,
        query_observation.mask,
        session.query.fg_points,
    )
    support_evidence = QuerySupportEvidence.from_scene(
        projection,
        gaussians.get_xyz,
        gaussians.get_opacity,
        contributions,
    )
    del projection, contributions
    ray_profile, support, support_xyz = support_evidence.estimate(
        query_camera_spec,
        query_observation.mask,
        maximum_hypotheses=session.config.depth_hypotheses,
        depth_mask_weight=session.config.depth_mask_weight,
        radius_percentile=session.config.support_radius_percentile,
    )
    if not retain_evidence:
        support_evidence = None
    session.object_support = support
    (query_dir / "object_support.json").write_text(
        json.dumps(support.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (query_dir / "ray_depth_profile.json").write_text(
        json.dumps(ray_profile.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez_compressed(query_dir / "support_points.npz", xyz=support_xyz)

    del query_camera
    _release_cuda()
    return {
        "coarse_path": coarse_path,
        "coarse_indices": coarse_indices,
        "coarse_xyz": coarse_xyz,
        "mask_folder": mask_folder,
        "query_rgb": query_rgb,
        "query_observation": query_observation,
        "support": support,
        "support_xyz": support_xyz,
        "ray_profile": ray_profile,
        "support_seed_count": len(support.gaussian_indices),
        "support_evidence": support_evidence,
    }


def _render_completion_frames(
    session: SegmentationSession,
    gaussians: GaussianModel,
    camera_specs: list[CameraSpec],
    frame_dir: Path,
) -> tuple[list[CameraSpec], dict[str, Any]]:
    keep_empty_frames = session.config.completion_strategy == "full_ring"
    kept_specs: list[CameraSpec] = []
    kept_cameras: dict[str, Any] = {}
    frames_rgb_sink = getattr(session, "_completion_frames_rgb", None)
    target_dims = (
        (camera_specs[1].width, camera_specs[1].height)
        if len(camera_specs) > 1
        else None
    )
    with ThreadPoolExecutor(max_workers=4) as io_pool:
        write_futures = []
        for camera_spec in camera_specs:
            is_query = camera_spec.camera_id == session.query.query_camera_id
            if is_query and kept_specs:
                raise ValueError("Completion must begin with the frozen query frame")
            render_spec = (
                scale_camera_spec(camera_spec, COMPLETION_MAX_DIMENSION)
                if (
                    is_query
                    and target_dims is not None
                    and (camera_spec.width, camera_spec.height) != target_dims
                )
                else camera_spec
            )
            render_camera = render_spec.to_render_camera()
            image, alphas, render_meta = render_gsplat_camera(
                gaussians,
                render_camera,
                render_spec.width,
                render_spec.height,
                znear=render_spec.znear,
                zfar=render_spec.zfar,
                backgrounds=session.ctx.background,
            )
            del alphas, render_meta
            content_ratio = float(np.any(image < 250, axis=2).mean())
            if (
                not keep_empty_frames
                and not is_query
                and content_ratio < session.config.empty_frame_threshold
            ):
                del render_camera
                continue
            frame_index = len(kept_specs)
            write_futures.append(
                io_pool.submit(_save_rgb, frame_dir / f"{frame_index:05d}.jpg", image)
            )
            kept_specs.append(camera_spec)
            if camera_spec.camera_id in kept_cameras:
                raise ValueError(
                    f"Duplicate rendered camera_id: {camera_spec.camera_id}"
                )
            kept_cameras[camera_spec.camera_id] = (
                camera_spec.to_render_camera()
                if render_spec is not camera_spec
                else render_camera
            )
            if not is_query and isinstance(frames_rgb_sink, dict):
                frames_rgb_sink[camera_spec.camera_id] = image
        for fut in write_futures:
            fut.result()

    return kept_specs, kept_cameras


def _run_full_ring_completion(
    session: SegmentationSession,
    initial: dict[str, Any],
    virtual_specs: list[CameraSpec],
    completion_dir: Path,
    gaussians: GaussianModel,
) -> tuple[
    list[CameraSpec],
    dict[str, Any],
    list[Observation],
    list[int],
    dict[int, dict[str, Any]],
]:
    """Propagate each half ring from Query, then merge camera-bound evidence."""
    query_spec = session.cameras.get(session.query.query_camera_id)
    query_render_spec = (
        scale_camera_spec(query_spec, COMPLETION_MAX_DIMENSION)
        if virtual_specs
        and (query_spec.width, query_spec.height)
        != (virtual_specs[0].width, virtual_specs[0].height)
        else query_spec
    )
    sam_query = _scale_query_for_camera(session.query, query_spec, query_render_spec)
    frame_dir = completion_dir / "frames"
    frame_dir.mkdir()
    mask_folder = (
        completion_dir
        / session.query.object_name
        / f"{session.query.object_name}_mask"
    )
    mask_folder.mkdir(parents=True)
    merged_specs: list[CameraSpec] = []
    merged_cameras: dict[str, Any] = {}
    quality: dict[int, dict[str, Any]] = {}
    for name, branch_specs in (
        ("left", virtual_specs[:12]),
        ("right", virtual_specs[12:]),
    ):
        branch = _create_stage_directory(completion_dir, name)
        frames = branch / "frames"
        frames.mkdir()
        specs, cameras = _render_completion_frames(
            session, gaussians, [query_spec, *branch_specs], frames
        )
        mapping = branch / "frame_mapping.json"
        _write_observation_mapping(mapping, f"completion_{name}", specs)
        _release_cuda()
        masks, branch_quality = _call_sam(frames, sam_query, session.config.api_url)
        _freeze_query_anchor(masks, initial, session.query.object_name)
        _write_observation_mapping(mapping, f"completion_{name}", specs, masks)
        branch_obs, _ = _collect_observations(
            mapping,
            masks,
            session.cameras,
            cameras,
            session.config.empty_mask_threshold,
        )
        by_id = {o.camera_id: o for o in branch_obs}
        (branch / "sam_quality.json").write_text(
            json.dumps(branch_quality, indent=2), encoding="utf-8"
        )
        for local_idx, spec in enumerate(specs):
            if spec.camera_id in merged_cameras:
                if spec.camera_id != query_spec.camera_id:
                    raise ValueError(
                        "Full-ring branches contain a duplicate virtual camera"
                    )
                continue
            index = len(merged_specs)
            merged_specs.append(spec)
            merged_cameras[spec.camera_id] = cameras[spec.camera_id]
            shutil.copy2(
                frames / f"{local_idx:05d}.jpg", frame_dir / f"{index:05d}.jpg"
            )
            quality[index] = branch_quality.get(local_idx, {})
            observation = by_id.get(spec.camera_id)
            if observation is not None:
                mask = (observation.mask > 0).astype(np.uint8)
                if not cv2.imwrite(str(mask_folder / f"{index:05d}.png"), mask * 255):
                    raise OSError("Could not save merged full-ring mask")
    mapping = completion_dir / "frame_mapping.json"
    _write_observation_mapping(mapping, "completion", merged_specs, mask_folder)
    observations, skipped = _collect_observations(
        mapping,
        mask_folder,
        session.cameras,
        merged_cameras,
        session.config.empty_mask_threshold,
    )
    return merged_specs, merged_cameras, observations, skipped, quality


def _run_completion(
    session: SegmentationSession,
    initial: dict[str, Any],
    virtual_specs: list[CameraSpec],
    completion_dir: Path,
    full_ring: bool,
    gaussians: GaussianModel,
) -> tuple[
    list[CameraSpec],
    dict[str, Any],
    list[Observation],
    list[int],
    dict[int, dict[str, Any]],
]:
    """Run either sampling path in one explicit Gaussian rendering domain."""
    if full_ring:
        return _run_full_ring_completion(
            session, initial, virtual_specs, completion_dir, gaussians
        )
    frame_dir = completion_dir / "frames"
    frame_dir.mkdir()
    query_spec = session.cameras.get(session.query.query_camera_id)
    query_render_spec = (
        scale_camera_spec(query_spec, COMPLETION_MAX_DIMENSION)
        if virtual_specs
        and (query_spec.width, query_spec.height)
        != (virtual_specs[0].width, virtual_specs[0].height)
        else query_spec
    )
    sam_query = _scale_query_for_camera(session.query, query_spec, query_render_spec)
    specs, cameras = _render_completion_frames(
        session, gaussians, [query_spec, *virtual_specs], frame_dir
    )
    mapping_path = completion_dir / "frame_mapping.json"
    _write_observation_mapping(mapping_path, "completion", specs)
    _release_cuda()
    masks, quality = _call_sam(frame_dir, sam_query, session.config.api_url)
    _freeze_query_anchor(masks, initial, session.query.object_name)
    _write_observation_mapping(mapping_path, "completion", specs, masks)
    observations, skipped = _collect_observations(
        mapping_path,
        masks,
        session.cameras,
        cameras,
        session.config.empty_mask_threshold,
    )
    return specs, cameras, observations, skipped, quality


def _apply_boundary_refinement(
    session: SegmentationSession,
    baseline_path: Path,
    camera_observations: list[Observation],
    *,
    source_model: BorrowedGaussianModel | None = None,
    coarse_path: Path | None = None,
    masks_by_id: dict[str, ThreeZoneMask] | None = None,
    target_dir: Path | None = None,
    active_dir: Path | None = None,
) -> tuple[np.ndarray | None, np.ndarray, dict[str, Any]]:
    """Apply occlusion-aware ABR + joint boundary fine-tuning + speck cleanup."""
    if not camera_observations:
        raise ValueError("Edge refinement requires at least one camera-bound observation")
    eligible = [
        item
        for item in camera_observations
        if getattr(item, "vote_mode", "") != "rendered_positive_only"
    ]
    if not eligible:
        raise ValueError("Edge refinement needs a query anchor or a reliable full mask")

    from seg_utils.result_diagnostics import load_selection, resolve_active_result_dir

    out_dir = Path(target_dir) if target_dir is not None else session.output_dir
    if active_dir is None:
        active_dir = resolve_active_result_dir(session.output_dir)
    coarse_file = coarse_path or (session.output_dir / COARSE_FILENAME)

    if (active_dir / "selection.npz").is_file() and coarse_file.is_file():
        _, sel_data = load_selection(active_dir, resolve_active=False)
        coarse_indices = sel_data["coarse_indices"]
        baseline_indices = sel_data.get(
            "baseline_indices", sel_data["selected_indices"]
        )
        fg_pool_idx = np.searchsorted(coarse_indices, baseline_indices)
        if not np.array_equal(coarse_indices[fg_pool_idx], baseline_indices):
            matches = np.isin(coarse_indices, baseline_indices)
            fg_pool_idx = np.flatnonzero(matches)
            baseline_indices = coarse_indices[fg_pool_idx]

        if masks_by_id is None:
            masks_by_id, _, _ = _saved_three_zone_masks(session, camera_observations)

        support_radius = (
            float(session.object_support.radius)
            if session.object_support is not None
            else 1.0
        )
        with (
            _source_model_scope(session.ctx, source_model) as source_scope,
            GaussianModelScope(session.ctx.sh_degree, coarse_file) as coarse_scope,
        ):
            occlusion_cache: dict[str, np.ndarray] = {}
            abr_asset, abr_info = apply_domain_abr(
                source_scope.model,
                coarse_scope.model,
                fg_pool_idx,
                baseline_indices,
                camera_observations,
                session.query.query_camera_id,
                masks_by_id,
                support_radius,
                min_compression=session.config.abr_min_compression,
                tolerance_ratio=session.config.abr_tolerance_ratio,
                occlusion_cache=occlusion_cache,
            )
            refined_asset, refine_info = refine_foreground_edges(
                source_scope.model,
                coarse_scope.model,
                fg_pool_idx,
                baseline_indices,
                camera_observations,
                session.query.query_camera_id,
                masks_by_id,
                support_radius,
                init_scales=abr_asset.scales,
                steps=session.config.fg_refine_steps,
                speck_governance=session.config.use_speck_governance,
                occlusion_cache=occlusion_cache,
            )
            compression_path = out_dir / COMPRESSION_FILENAME
            save_foreground_asset_ply(
                source_scope.model, refined_asset, compression_path
            )
            segment_path = out_dir / SEGMENT_FILENAME
            shutil.copy2(compression_path, segment_path)

        _release_cuda()
        return (
            refined_asset.kept_ids,
            refined_asset.pruned_ids,
            {
                "applied": True,
                "min_compression": session.config.abr_min_compression,
                "tolerance_ratio": session.config.abr_tolerance_ratio,
                "fg_refine_steps": session.config.fg_refine_steps,
                "use_speck_governance": session.config.use_speck_governance,
                "original_points": int(len(baseline_indices)),
                "compressed_points": int(abr_info["compressed_points"]),
                "trainable_points": int(refine_info["trainable"]),
                "pruned_speck_points": int(refine_info["pruned"]),
                "final_points": int(len(refined_asset.kept_ids)),
                "aligned_views": len(eligible),
                "positive_only_views_excluded": len(camera_observations)
                - len(eligible),
                "seconds": round(
                    float(abr_info.get("seconds", 0.0))
                    + float(refine_info.get("seconds", 0.0)),
                    3,
                ),
                "output": COMPRESSION_FILENAME,
            },
        )

    # Fallback for standalone/query-only baseline_path without selection.npz.
    from seg_utils.boundary_compression import compute_boundary_compression_axes

    cameras = [item.render_camera for item in eligible]
    masks = [item.mask for item in eligible]
    gaussians = _load_gaussians(session.ctx, baseline_path)
    gaussian_count = len(gaussians.get_xyz)
    if gaussian_count == 0:
        del gaussians
        _release_cuda()
        raise ValueError("Edge refinement cannot refine an empty 3DGS model")

    render_metadata = []
    with torch.no_grad():
        for camera in cameras:
            image, alphas, metadata = render_gsplat_camera(
                gaussians,
                camera,
                camera.image_width,
                camera.image_height,
                znear=camera.znear,
                zfar=camera.zfar,
                backgrounds=session.ctx.background,
            )
            render_metadata.append(metadata)
            del image, alphas

    rotations = gaussians.get_rotation.detach()
    scales = gaussians.get_scaling.detach()
    device = rotations.device
    view_matrices = []
    intrinsics = []
    for camera in cameras:
        world_to_camera = torch.eye(4, dtype=torch.float32, device=device)
        world_to_camera[:3, :3] = torch.as_tensor(
            camera.R, dtype=torch.float32, device=device
        ).T
        world_to_camera[:3, 3] = torch.as_tensor(
            camera.T, dtype=torch.float32, device=device
        )
        view_matrices.append(world_to_camera)
        fx = camera.image_width / (2.0 * np.tan(camera.FoVx / 2.0))
        fy = camera.image_height / (2.0 * np.tan(camera.FoVy / 2.0))
        intrinsics.append(
            (fx, fy, camera.image_width / 2.0, camera.image_height / 2.0)
        )

    mask_tensors = [torch.from_numpy(mask) for mask in masks]
    compression_factors = compute_boundary_compression_axes(
        gaussian_count,
        render_metadata,
        mask_tensors,
        rotations=rotations,
        scales_3d=scales,
        view_matrices=view_matrices,
        intrinsics_list=intrinsics,
        min_compression=session.config.abr_min_compression,
        tolerance_ratio=session.config.abr_tolerance_ratio,
        device=device,
    )
    compressed = (compression_factors < 1.0).any(dim=1)
    compressed_count = int(compressed.sum())
    if compressed_count:
        indices = torch.where(compressed)[0].to(gaussians._scaling.device)
        log_factors = torch.log(
            compression_factors[compressed].clamp(min=1e-6)
        ).to(gaussians._scaling.device)
        gaussians._scaling.data[indices] += log_factors

    compression_path = out_dir / COMPRESSION_FILENAME
    all_indices = torch.arange(gaussian_count, device=gaussians.get_xyz.device)
    save_gs(gaussians, all_indices, str(compression_path))
    segment_path = out_dir / SEGMENT_FILENAME
    shutil.copy2(compression_path, segment_path)
    del gaussians
    _release_cuda()
    return (
        None,
        np.empty(0, dtype=np.int64),
        {
            "applied": True,
            "min_compression": session.config.abr_min_compression,
            "tolerance_ratio": session.config.abr_tolerance_ratio,
            "fg_refine_steps": 0,
            "use_speck_governance": session.config.use_speck_governance,
            "original_points": gaussian_count,
            "compressed_points": compressed_count,
            "trainable_points": compressed_count,
            "pruned_speck_points": 0,
            "final_points": gaussian_count,
            "aligned_views": len(cameras),
            "positive_only_views_excluded": len(camera_observations) - len(eligible),
            "output": COMPRESSION_FILENAME,
        },
    )


def _render_final_previews(
    session: SegmentationSession,
    segment_path: Path,
    camera_specs: list[CameraSpec],
    maximum: int = 3,
) -> list[np.ndarray]:
    render_dir = session.output_dir / "render_segment"
    render_dir.mkdir(exist_ok=True)
    gaussians = _load_gaussians(session.ctx, segment_path)
    previews = []
    for camera_spec in camera_specs[:maximum]:
        camera = camera_spec.to_render_camera()
        image, alphas, render_meta = render_gsplat_camera(
            gaussians,
            camera,
            camera_spec.width,
            camera_spec.height,
            znear=camera_spec.znear,
            zfar=camera_spec.zfar,
            backgrounds=session.ctx.background,
        )
        _save_rgb(render_dir / f"{camera_spec.camera_id}.jpg", image)
        previews.append(image)
        del camera, alphas, render_meta
    del gaussians
    _release_cuda()
    return previews


def _allocate_staging_dir(root_dir: Path) -> Path:
    staging_dir = Path(root_dir) / "revisions" / f"rev_{uuid.uuid4().hex[:12]}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    return staging_dir


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".json",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _load_result_params(active_dir: Path) -> dict[str, Any]:
    params_path = active_dir / PARAMS_FILENAME
    try:
        params = json.loads(params_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load segmentation parameters: {error}") from error
    if not isinstance(params, dict) or params.get("mode") != "arbitrary_view":
        raise ValueError("Segmentation parameters are not an arbitrary-view result")
    return params


def _save_result_params(
    state: ArbitraryPostprocessState,
    params: dict[str, Any],
    *,
    target_dir: Path | None = None,
) -> None:
    out_dir = Path(target_dir) if target_dir is not None else state.session.output_dir
    _write_json_atomic(out_dir / PARAMS_FILENAME, params)


def _geometric_peel_selection(
    ctx: Any,
    config: ArbitraryViewConfig,
    coarse: np.ndarray,
    foreground: np.ndarray,
    fit_observations: tuple[Observation, ...] | list[Observation],
    masks_by_id: dict[str, ThreeZoneMask] | None,
    planning_target: np.ndarray,
    source_model: BorrowedGaussianModel | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stage 6a: Peel newly-exposed interior coarse Gaussians on shared fit views."""
    if not config.use_inpaint_contour_prune:
        return np.empty(0, dtype=np.int64), {
            "enabled": False,
            "applied": False,
            "policy": "shared_fit_view_peel",
            "extra_gaussians": 0,
            "reason": "disabled",
        }
    if not masks_by_id or len(fit_observations) < 2 or not len(coarse) or not len(foreground):
        return np.empty(0, dtype=np.int64), {
            "enabled": True,
            "applied": False,
            "policy": "shared_fit_view_peel",
            "extra_gaussians": 0,
            "reason": "insufficient_views",
        }
    with _source_model_scope(ctx, source_model) as source:
        return run_geometric_interior_peel(
            source.model,
            coarse,
            foreground,
            fit_observations,
            masks_by_id,
            planning_target,
        )


def _contour_prune_selection(
    ctx: Any,
    config: ArbitraryViewConfig,
    foreground: np.ndarray,
    ownership_extra: np.ndarray,
    fit_observations: tuple[Observation, ...] | list[Observation],
    planning_target: np.ndarray,
    source_model: BorrowedGaussianModel | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stage 6b: Run 3-layer depth-slab inpaint contour prune on S \\ (foreground U ownership)."""
    info: dict[str, Any] = {
        "enabled": config.use_inpaint_contour_prune,
        "applied": False,
        "pruned_gaussians": 0,
        "steps": config.contour_prune_steps,
        "deep_contour_cleanup": config.use_deep_contour_cleanup,
        "early_stop": config.contour_prune_early_stop,
    }
    if not config.use_inpaint_contour_prune or config.contour_prune_steps <= 0:
        info["reason"] = "disabled"
        return np.empty(0, dtype=np.int64), info
    if not len(foreground) or not len(fit_observations):
        info["reason"] = "no_candidates"
        return np.empty(0, dtype=np.int64), info

    deletion = (
        np.union1d(foreground, ownership_extra)
        if len(ownership_extra)
        else np.asarray(foreground, dtype=np.int64)
    )
    fit_cameras = [obs.camera_spec for obs in fit_observations]
    with _source_model_scope(ctx, source_model) as source:
        pruned, _, prune_info = run_inpaint_contour_prune(
            source.model,
            foreground,
            deletion,
            fit_cameras,
            np.asarray(planning_target, dtype=np.float64),
            steps=config.contour_prune_steps,
            early_stop=config.contour_prune_early_stop,
            contour_cleanup=config.use_deep_contour_cleanup,
        )
    info.update(
        applied=bool(prune_info.get("applied", True)),
        pruned_gaussians=int(len(pruned)),
        candidates=int(prune_info.get("candidates", 0)),
        local_candidates=int(prune_info.get("local_candidates", 0)),
        floor_protected=int(prune_info.get("floor_protected", 0)),
        steps_run=int(prune_info.get("steps_run", 0)),
        safety_fraction=float(prune_info.get("safety_fraction", 0.0)),
        worst_external_change=float(prune_info.get("worst_external_change", 0.0)),
        prep_seconds=float(prune_info.get("prep_seconds", 0.0)),
        prebake_seconds=float(prune_info.get("prebake_seconds", 0.0)),
        train_seconds=float(prune_info.get("train_seconds", 0.0)),
        safety_seconds=float(prune_info.get("safety_seconds", 0.0)),
        total_seconds=float(prune_info.get("total_seconds", 0.0)),
    )
    return pruned, info


def _compute_edge_pruned_audit(
    edge_pruned_indices: np.ndarray,
    ownership_indices: np.ndarray,
    contour_prune_indices: np.ndarray,
) -> dict[str, int]:
    """Audit how ABR/FT-pruned coarse rows map into background cleanup stages."""
    ep = np.unique(np.asarray(edge_pruned_indices, dtype=np.int64))
    if not ep.size:
        return {
            "edge_pruned_total": 0,
            "in_ownership": 0,
            "in_contour_prune": 0,
            "returned_to_background": 0,
        }
    own = np.asarray(ownership_indices, dtype=np.int64)
    cp = np.asarray(contour_prune_indices, dtype=np.int64)
    in_own = np.isin(ep, own)
    in_cp = np.isin(ep, cp)
    return {
        "edge_pruned_total": int(len(ep)),
        "in_ownership": int(in_own.sum()),
        "in_contour_prune": int(in_cp.sum()),
        "returned_to_background": int((~(in_own | in_cp)).sum()),
    }


def _run_background_cleanup_stages(
    session: SegmentationSession,
    coarse_indices: np.ndarray,
    foreground_indices: np.ndarray,
    edge_pruned_indices: np.ndarray,
    fit_observations: tuple[Observation, ...] | list[Observation],
    planning_target: Any,
    source_model: BorrowedGaussianModel | None,
    *,
    masks_by_id: dict[str, ThreeZoneMask] | None = None,
    virtual_specs_present: bool = True,
    target_dir: Path | None = None,
) -> tuple[
    np.ndarray,
    dict[str, Any],
    np.ndarray,
    dict[str, Any],
    dict[str, int],
    str | None,
]:
    """Run unified Exposure Peel + ContourPrune on shared fit views and export background."""
    target_np = np.asarray(planning_target, dtype=np.float64)
    if virtual_specs_present:
        eff_masks = masks_by_id
        if eff_masks is None and len(fit_observations):
            eff_masks, _, _ = _saved_three_zone_masks(session, fit_observations)
        extra, ownership_info = _geometric_peel_selection(
            session.ctx,
            session.config,
            coarse_indices,
            foreground_indices,
            fit_observations,
            eff_masks,
            target_np,
            source_model,
        )
        contour_pruned, contour_info = _contour_prune_selection(
            session.ctx,
            session.config,
            foreground_indices,
            extra,
            fit_observations,
            target_np,
            source_model,
        )
    else:
        extra = np.empty(0, dtype=np.int64)
        ownership_info = {
            "enabled": session.config.use_inpaint_contour_prune,
            "applied": False,
            "policy": "shared_fit_view_peel",
            "extra_gaussians": 0,
            "reason": "query_only",
        }
        contour_pruned = np.empty(0, dtype=np.int64)
        contour_info = {
            "enabled": session.config.use_inpaint_contour_prune,
            "applied": False,
            "pruned_gaussians": 0,
            "reason": "query_only",
        }
    edge_pruned_audit = _compute_edge_pruned_audit(
        edge_pruned_indices, extra, contour_pruned
    )
    background_path = _export_arbitrary_background(
        session, foreground_indices, extra, contour_pruned, target_dir=target_dir
    )
    return (
        extra,
        ownership_info,
        contour_pruned,
        contour_info,
        edge_pruned_audit,
        background_path,
    )


def _export_arbitrary_background(
    session: SegmentationSession,
    foreground: np.ndarray,
    ownership_extra: np.ndarray,
    contour_pruned: np.ndarray = np.empty(0, dtype=np.int64),
    *,
    target_dir: Path | None = None,
) -> str | None:
    if not session.config.save_background:
        return None
    from seg_utils.result_diagnostics import export_subset, removal_indices

    out_dir = Path(target_dir) if target_dir is not None else session.output_dir
    return str(
        export_subset(
            _original_ply_path(session.ctx),
            out_dir / BACKGROUND_FILENAME,
            removal_indices(foreground, ownership_extra, contour_pruned),
            invert=True,
            allow_empty=True,
        )
    )


def update_arbitrary_voting_threshold(
    state: ArbitraryPostprocessState,
    new_threshold: float,
    *,
    use_hidden_bg_filter: bool | None = None,
    source_model: BorrowedGaussianModel | None = None,
) -> dict[str, Any]:
    """Update continuous voting threshold and optional hidden-BG filter; reset edge refinement."""
    from seg_utils.result_diagnostics import (
        load_selection,
        publish_result_version,
        resolve_active_result_dir,
        save_selection,
        stage_decisions,
    )

    if not state.supports_voting_update:
        raise ValueError(
            "Voting threshold updates require multi-view completion evidence"
        )
    next_config = replace(
        state.session.config,
        voting_threshold=float(new_threshold),
        use_hidden_bg_filter=(
            state.session.config.use_hidden_bg_filter
            if use_hidden_bg_filter is None
            else bool(use_hidden_bg_filter)
        ),
    )
    next_config.validate()
    root_dir = state.session.output_dir
    active_dir = resolve_active_result_dir(root_dir)
    params = _load_result_params(active_dir)

    _, identities = load_selection(active_dir, resolve_active=False)
    source_global_indices = np.asarray(identities["coarse_indices"], dtype=np.int64)
    gaussians = _load_gaussians(state.session.ctx, state.vote_source_path)
    if len(gaussians.get_xyz) != len(source_global_indices):
        del gaussians
        _release_cuda()
        raise ValueError(
            "Continuous evidence source identities do not match the coarse 3DGS model"
        )

    try:
        masks_by_id, gated_masks, exempt_masks = _saved_three_zone_masks(
            state.session, state.observations
        )
        evidence = _continuous_evidence(
            state.session,
            state.vote_source_path,
            source_global_indices,
            state.observations,
            gaussians,
            gated_masks,
            masks_by_id=masks_by_id,
            exempt_masks=exempt_masks,
            source_model=source_model,
        )
        continuous = _continuous_selection(
            evidence,
            state.observations,
            next_config.voting_threshold,
            view_weights_by_id=state.view_weights_by_id or None,
        )
        voting_pool_indices = continuous.indices
        if voting_pool_indices.size == 0:
            raise ValueError("Multi-view voting selected no Gaussian candidates")

        fit_obs = list(state.active_fit_observations)
        if next_config.use_hidden_bg_filter and len(fit_obs) > 1:
            support_radius = (
                float(state.session.object_support.radius)
                if state.session.object_support is not None
                else 1.0
            )
            with _source_model_scope(state.session.ctx, source_model) as source_scope:
                baseline_pool_indices, baseline_global_indices, hidden_bg_info = (
                    filter_hidden_background(
                        source_scope.model,
                        gaussians,
                        voting_pool_indices,
                        source_global_indices[voting_pool_indices],
                        fit_obs,
                        state.session.query.query_camera_id,
                        masks_by_id,
                        support_radius,
                    )
                )
        else:
            baseline_pool_indices = voting_pool_indices
            baseline_global_indices = source_global_indices[voting_pool_indices]
            hidden_bg_info = {
                "enabled": False,
                "initial": int(len(voting_pool_indices)),
                "kept": int(len(voting_pool_indices)),
                "removed": 0,
            }

        staging_dir = _allocate_staging_dir(root_dir)
        staged_baseline = staging_dir / FINE_FILENAME
        fine_indices_t = torch.from_numpy(
            baseline_pool_indices.astype(np.int64, copy=False)
        ).to(gaussians.get_xyz.device)
        save_gs(gaussians, fine_indices_t, str(staged_baseline))
    except Exception:
        if "staging_dir" in locals():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    finally:
        del gaussians
        _release_cuda()

    try:
        stages = stage_decisions(
            len(source_global_indices),
            voting_pool_indices,
            continuous.has_evidence,
            hidden_bg_kept_pool_indices=baseline_pool_indices,
            hidden_bg_applied=next_config.use_hidden_bg_filter,
        )
        stages.update(
            continuous_score=continuous.score,
            positive_mass=continuous.positive_mass,
            negative_mass=continuous.negative_mass,
        )

        segment_path = staging_dir / SEGMENT_FILENAME
        shutil.copy2(staged_baseline, segment_path)

        extra, ownership_info = _geometric_peel_selection(
            state.session.ctx,
            next_config,
            source_global_indices,
            baseline_global_indices,
            fit_obs,
            masks_by_id,
            np.asarray(state.planning_target, dtype=np.float64),
            source_model,
        )
        contour_pruned = np.empty(0, dtype=np.int64)

        background_path = _export_arbitrary_background(
            state.session,
            baseline_global_indices,
            extra,
            contour_pruned,
            target_dir=staging_dir,
        )
        save_selection(
            staging_dir,
            _original_ply_path(state.session.ctx),
            source_global_indices,
            baseline_global_indices,
            baseline_indices=baseline_global_indices,
            edge_pruned_indices=np.empty(0, dtype=np.int64),
            stages=stages,
            ownership_indices=extra,
            contour_prune_indices=contour_pruned,
        )

        params["config"] = asdict(next_config)
        params["view_completion"]["voting_threshold"] = next_config.voting_threshold
        params["view_completion"]["voting_candidates"] = int(len(voting_pool_indices))
        params["view_completion"]["hidden_bg_filter"] = hidden_bg_info
        params["post_processing"]["boundary_compression"] = {
            "applied": False,
            "reason": "Reset by update_voting_threshold",
        }
        params["post_processing"]["contour_prune"] = {
            "applied": False,
            "reason": "Reset by update_voting_threshold",
        }
        params["post_processing"]["edge_pruned_audit"] = _compute_edge_pruned_audit(
            np.empty(0, dtype=np.int64), extra, contour_pruned
        )
        params["post_processing"]["last_interactive_action"] = "update_voting_threshold"
        params["post_processing"]["revision_id"] = staging_dir.name
        params["post_processing"]["ownership"] = ownership_info
        params["final_gaussians"] = int(len(baseline_global_indices))
        params["current_stage"] = "fine"
        params["baseline_path"] = (
            staged_baseline.resolve().relative_to(root_dir.resolve()).as_posix()
        )
        _save_result_params(state, params, target_dir=staging_dir)
        publish_result_version(
            root_dir,
            staging_dir,
            metadata={"action": "update_voting_threshold", "revision_id": staging_dir.name},
        )
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    state.session.config = next_config
    return {
        "seg_path": str(segment_path),
        "fine_path": str(staged_baseline),
        "background_path": background_path,
        "active_dir": str(staging_dir),
        "preview_images": [],
        "final_gaussians": int(len(baseline_global_indices)),
        "voting_candidates": int(len(voting_pool_indices)),
        "total_candidates": int(len(source_global_indices)),
        "voting_threshold": next_config.voting_threshold,
        "hidden_bg_filter": hidden_bg_info,
        "params": params,
        "current_stage": "fine",
    }


def update_arbitrary_ownership(
    state: ArbitraryPostprocessState,
    *,
    use_inpaint_contour_prune: bool | None = None,
    contour_prune_steps: int | None = None,
    use_deep_contour_cleanup: bool | None = None,
    contour_prune_early_stop: bool | None = None,
    source_model: BorrowedGaussianModel | None = None,
) -> dict[str, Any]:
    """Update unified background cleanup (shared-fit-view peel + contour prune) atomically."""
    from seg_utils.result_diagnostics import (
        load_selection,
        publish_result_version,
        resolve_active_result_dir,
        update_selection_ownership,
    )

    session = state.session
    previous = session.config
    config = replace(
        previous,
        use_inpaint_contour_prune=(
            previous.use_inpaint_contour_prune
            if use_inpaint_contour_prune is None
            else bool(use_inpaint_contour_prune)
        ),
        contour_prune_steps=(
            previous.contour_prune_steps
            if contour_prune_steps is None
            else int(contour_prune_steps)
        ),
        use_deep_contour_cleanup=(
            previous.use_deep_contour_cleanup
            if use_deep_contour_cleanup is None
            else bool(use_deep_contour_cleanup)
        ),
        contour_prune_early_stop=(
            previous.contour_prune_early_stop
            if contour_prune_early_stop is None
            else bool(contour_prune_early_stop)
        ),
    )
    config.validate()
    active_dir = resolve_active_result_dir(session.output_dir)
    params = _load_result_params(active_dir)
    _, raw_data = load_selection(active_dir, resolve_active=False)
    data = {k: np.array(v, copy=True) for k, v in raw_data.items()}
    coarse = data["coarse_indices"]
    foreground = data["selected_indices"]

    staging_dir = _allocate_staging_dir(session.output_dir)
    try:
        active_seg = active_dir / SEGMENT_FILENAME
        staged_seg = staging_dir / SEGMENT_FILENAME
        shutil.copy2(active_seg, staged_seg)
        active_comp = active_dir / COMPRESSION_FILENAME
        if active_comp.is_file():
            shutil.copy2(active_comp, staging_dir / COMPRESSION_FILENAME)

        fit_obs = state.active_fit_observations
        masks_by_id, _, _ = _saved_three_zone_masks(session, fit_obs)
        target_np = np.asarray(state.planning_target, dtype=np.float64)
        extra, ownership_info = _geometric_peel_selection(
            session.ctx,
            config,
            coarse,
            foreground,
            fit_obs,
            masks_by_id,
            target_np,
            source_model,
        )

        run_stage2 = True
        session.config = config
        contour_pruned, contour_info = _contour_prune_selection(
            session.ctx,
            config,
            foreground,
            extra,
            fit_obs,
            target_np,
            source_model,
        )

        background_path = _export_arbitrary_background(
            session, foreground, extra, contour_pruned, target_dir=staging_dir
        )
        update_selection_ownership(
            staging_dir,
            data,
            extra,
            contour_prune_indices=contour_pruned if run_stage2 else None,
        )
        params["config"] = asdict(config)
        params.setdefault("post_processing", {})["ownership"] = ownership_info
        if contour_info is not None:
            params["post_processing"]["contour_prune"] = contour_info
        params["post_processing"]["edge_pruned_audit"] = _compute_edge_pruned_audit(
            data.get("edge_pruned_indices", np.empty(0, dtype=np.int64)),
            extra,
            contour_pruned,
        )
        params["post_processing"]["last_interactive_action"] = "update_ownership"
        params["post_processing"]["revision_id"] = staging_dir.name
        _save_result_params(state, params, target_dir=staging_dir)
        publish_result_version(
            session.output_dir,
            staging_dir,
            metadata={"action": "update_ownership", "revision_id": staging_dir.name},
        )
    except Exception:
        session.config = previous
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    return {
        "seg_path": str(staged_seg),
        "background_path": background_path,
        "active_dir": str(staging_dir),
        "ownership": ownership_info,
        "contour_prune": contour_info,
        "params": params,
        "current_stage": params.get("current_stage", "fine"),
    }


def apply_arbitrary_boundary_refinement(
    state: ArbitraryPostprocessState,
    min_compression: float,
    tolerance_ratio: float,
    *,
    fg_refine_steps: int | None = None,
    use_speck_governance: bool | None = None,
    source_model: BorrowedGaussianModel | None = None,
) -> dict[str, Any]:
    """Apply or update foreground edge refinement atomically via staged revision publish."""
    from seg_utils.result_diagnostics import (
        load_selection,
        publish_result_version,
        resolve_active_result_dir,
        update_selection_refinement,
    )

    next_config = replace(
        state.session.config,
        abr_min_compression=float(min_compression),
        abr_tolerance_ratio=float(tolerance_ratio),
        fg_refine_steps=(
            state.session.config.fg_refine_steps
            if fg_refine_steps is None
            else int(fg_refine_steps)
        ),
        use_speck_governance=(
            state.session.config.use_speck_governance
            if use_speck_governance is None
            else bool(use_speck_governance)
        ),
    )
    next_config.validate()
    previous_config = state.session.config
    active_dir = resolve_active_result_dir(state.session.output_dir)
    params = _load_result_params(active_dir)
    baseline_path = state.resolve_baseline_path(params)
    staging_dir = _allocate_staging_dir(state.session.output_dir)
    state.session.config = next_config
    try:
        kept_ids, pruned_ids, boundary_info = _apply_boundary_refinement(
            state.session,
            baseline_path,
            list(state.active_fit_observations),
            source_model=source_model,
            coarse_path=state.vote_source_path,
            target_dir=staging_dir,
            active_dir=active_dir,
        )
        segment_path = staging_dir / SEGMENT_FILENAME
        background_path = None
        virtual_specs_present = (
            params.get("view_completion", {}).get("strategy") != "query_only"
        )
        if kept_ids is not None and (active_dir / "selection.npz").is_file():
            _, raw_sel = load_selection(active_dir, resolve_active=False)
            sel_data = {k: np.array(v, copy=True) for k, v in raw_sel.items()}
            (
                extra,
                ownership_info,
                contour_pruned,
                contour_info,
                edge_pruned_audit,
                background_path,
            ) = _run_background_cleanup_stages(
                state.session,
                sel_data["coarse_indices"],
                kept_ids,
                pruned_ids,
                state.active_fit_observations,
                state.planning_target,
                source_model,
                virtual_specs_present=virtual_specs_present,
                target_dir=staging_dir,
            )
            update_selection_refinement(
                staging_dir,
                sel_data,
                kept_ids,
                edge_pruned_indices=pruned_ids,
                ownership_indices=extra,
                contour_prune_indices=contour_pruned,
            )
            params["post_processing"]["ownership"] = ownership_info
            params["post_processing"]["contour_prune"] = contour_info
            params["post_processing"]["edge_pruned_audit"] = edge_pruned_audit

        final_count = int(
            boundary_info.get("final_points", boundary_info["original_points"])
        )
        params["config"] = asdict(next_config)
        params["post_processing"]["boundary_compression"] = boundary_info
        params["post_processing"]["last_interactive_action"] = "apply_abr"
        params["post_processing"]["revision_id"] = staging_dir.name
        params["final_gaussians"] = final_count
        params["current_stage"] = "compression"
        _save_result_params(state, params, target_dir=staging_dir)
        publish_result_version(
            state.session.output_dir,
            staging_dir,
            metadata={"action": "apply_abr", "revision_id": staging_dir.name},
        )
    except Exception:
        state.session.config = previous_config
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    return {
        "seg_path": str(segment_path),
        "compression_path": str(staging_dir / COMPRESSION_FILENAME),
        "background_path": background_path,
        "active_dir": str(staging_dir),
        "preview_images": [],
        "final_gaussians": final_count,
        "boundary_compression": boundary_info,
        "params": params,
        "current_stage": "compression",
    }


def remove_arbitrary_boundary_refinement(
    state: ArbitraryPostprocessState,
    *,
    source_model: BorrowedGaussianModel | None = None,
) -> dict[str, Any]:
    """Restore the unrefined baseline F1 (fine.ply) and recompute background cleanup atomically."""
    from seg_utils.result_diagnostics import (
        load_selection,
        publish_result_version,
        resolve_active_result_dir,
        update_selection_refinement,
    )

    active_dir = resolve_active_result_dir(state.session.output_dir)
    params = _load_result_params(active_dir)
    baseline_path = state.resolve_baseline_path(params)
    if not baseline_path.is_file():
        raise FileNotFoundError(
            f"Uncompressed segmentation baseline is missing: {baseline_path}"
        )
    staging_dir = _allocate_staging_dir(state.session.output_dir)
    try:
        segment_path = staging_dir / SEGMENT_FILENAME
        shutil.copy2(baseline_path, segment_path)

        final_count = int(params["final_gaussians"])
        background_path = None
        virtual_specs_present = (
            params.get("view_completion", {}).get("strategy") != "query_only"
        )
        if (active_dir / "selection.npz").is_file():
            _, raw_sel = load_selection(active_dir, resolve_active=False)
            sel_data = {k: np.array(v, copy=True) for k, v in raw_sel.items()}
            baseline = sel_data.get("baseline_indices", sel_data["selected_indices"])
            empty_pruned = np.empty(0, dtype=np.int64)
            (
                extra,
                ownership_info,
                contour_pruned,
                contour_info,
                edge_pruned_audit,
                background_path,
            ) = _run_background_cleanup_stages(
                state.session,
                sel_data["coarse_indices"],
                baseline,
                empty_pruned,
                state.active_fit_observations,
                state.planning_target,
                source_model,
                virtual_specs_present=virtual_specs_present,
                target_dir=staging_dir,
            )
            update_selection_refinement(
                staging_dir,
                sel_data,
                baseline,
                edge_pruned_indices=empty_pruned,
                ownership_indices=extra,
                contour_prune_indices=contour_pruned,
            )
            params["post_processing"]["ownership"] = ownership_info
            params["post_processing"]["contour_prune"] = contour_info
            params["post_processing"]["edge_pruned_audit"] = edge_pruned_audit
            final_count = int(len(baseline))

        params["config"] = asdict(state.session.config)
        params["post_processing"]["boundary_compression"] = {
            "applied": False,
            "reason": "Removed interactively",
        }
        params["post_processing"]["last_interactive_action"] = "remove_abr"
        params["post_processing"]["revision_id"] = staging_dir.name
        params["final_gaussians"] = final_count
        params["current_stage"] = (
            "fine" if state.supports_voting_update else "coarse"
        )
        _save_result_params(state, params, target_dir=staging_dir)
        publish_result_version(
            state.session.output_dir,
            staging_dir,
            metadata={"action": "remove_abr", "revision_id": staging_dir.name},
        )
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    return {
        "seg_path": str(segment_path),
        "background_path": background_path,
        "active_dir": str(staging_dir),
        "preview_images": [],
        "final_gaussians": final_count,
        "params": params,
        "current_stage": params["current_stage"],
    }


def run_arbitrary_view_pipeline(
    ctx: SegmentationContext,
    query_camera: CameraSpec,
    query: SegmentationQuery,
    config: ArbitraryViewConfig,
    output_dir: str | Path,
    *,
    prepared_preview: Any = None,
    dino_provider: Any = None,
    source_model: BorrowedGaussianModel | None = None,
    render_previews: bool = False,
) -> dict[str, Any]:
    """Run the 6-stage arbitrary-view segmentation pipeline without training cameras."""
    query.validate()
    config.validate()
    if prepared_preview is not None:
        prepared_preview.require_match(ctx, query_camera, query, config)
    if config.use_dino_local_positive_gate:
        from seg_utils.dino_gate import validate_dino_model_path

        model_path = validate_dino_model_path(config.dino_model_path)
        config = replace(config, dino_model_path=str(model_path))
    if query.query_camera_id != query_camera.camera_id:
        raise ValueError("The query camera ID does not match the query")

    output_path = Path(output_dir)
    from seg_utils.experiment_run import validate_execution_directory

    validate_execution_directory(output_path, prepared_preview)
    require_sam_quality = bool(
        config.completion_views
        and config.sam_predicted_iou_threshold > 0.0
        and (query.fg_points or query.bg_points or query.box)
    )
    validate_sam_service(
        config.api_url,
        required_capabilities=(
            ("frame_quality.predicted_iou",) if require_sam_quality else ()
        ),
    )
    output_path.mkdir(parents=True, exist_ok=True)

    registry = CameraRegistry([query_camera])
    session = SegmentationSession(
        ctx=ctx,
        query=query,
        cameras=registry,
        output_dir=output_path,
        config=config,
        dino_provider=dino_provider,
    )

    from seg_utils.planning_preview import build_view_plan, copy_preview_query

    if prepared_preview is None:
        initial = run_query_segmentation(session, source_model=source_model)
        view_plan = build_view_plan(initial, query_camera, config)
    else:
        initial = copy_preview_query(prepared_preview, output_path)
        view_plan = prepared_preview.plan
        session.object_support = initial["support"]

    full_ring = view_plan.model_up_axis is not None
    virtual_specs = [
        scale_camera_spec(camera, COMPLETION_MAX_DIMENSION)
        for camera in view_plan.cameras
    ]
    (output_path / "view_plan.json").write_text(
        json.dumps(view_plan.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for camera in virtual_specs:
        registry.add(camera)
    registry.save(output_path / CAMERAS_FILENAME)

    segment_path = output_path / SEGMENT_FILENAME
    fine_path: Optional[Path] = None
    completion_info: dict[str, Any]
    observed_specs = [query_camera]
    evidence_path: Optional[Path] = None
    stage_selections = None
    view_weights_by_id: dict[str, float] = {}
    kept_observations: list[Observation] = []
    fit_observations: list[Observation] = []
    curated_masks_by_id: dict[str, ThreeZoneMask] = {}
    coarse_np = initial["coarse_indices"].detach().cpu().numpy().astype(np.int64)

    if virtual_specs:
        with GaussianModelScope(ctx.sh_degree, initial["coarse_path"]) as coarse:
            completion_dir = _create_stage_directory(output_path, "completion")
            completion_frames_rgb: dict[str, np.ndarray] = {}
            session._completion_frames_rgb = completion_frames_rgb
            (
                observed_specs,
                observed_cameras,
                observations,
                skipped_masks,
                sam_quality_by_frame,
            ) = _run_completion(
                session,
                initial,
                virtual_specs,
                completion_dir,
                full_ring,
                coarse.model,
            )
            observations, quality_records = _filter_observation_quality(
                observations=observations,
                query_camera_id=query_camera.camera_id,
                planning_target=view_plan.target,
                sam_quality_by_frame=sam_quality_by_frame,
                predicted_iou_threshold=config.sam_predicted_iou_threshold,
                require_predicted_iou=require_sam_quality,
                support_xyz=initial["support_xyz"],
            )

            # Stage 3a: DINO Three-Zone Masks.
            masks_by_id, dino_masks, exempt_masks, dino_info = (
                _prepare_dino_three_zone_masks(
                    session,
                    initial,
                    observations,
                    completion_dir,
                    frames_rgb=completion_frames_rgb,
                )
            )
            completion_frames_rgb.clear()
            delattr(session, '_completion_frames_rgb')
            if config.use_dino_local_positive_gate:
                dino_directory = completion_dir / "dino_local_positive"
                (dino_directory / "quality.json").write_text(
                    json.dumps(dino_info, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                by_camera = {
                    item["camera_id"]: item for item in dino_info.get("views", [])
                }
                for record in quality_records:
                    record["dino_local_foreground"] = by_camera.get(
                        record["camera_id"], {"status": "not_filtered"}
                    )

            # Stage 2b: Artifact & Directional View Curation.
            needs_curation_model = (
                config.use_view_curation and (not full_ring) and len(observations) > 1
            )
            with (
                _source_model_scope(ctx, source_model)
                if needs_curation_model
                else nullcontext(None)
            ) as source_scope:
                (
                    kept_observations,
                    curated_masks_by_id,
                    fit_observations,
                    curation_info,
                ) = curate_completion_views(
                    source_scope.model if source_scope is not None else None,
                    coarse_np,
                    observations,
                    masks_by_id,
                    view_plan.target,
                    initial["support"],
                    enabled=config.use_view_curation,
                    is_six_face=not full_ring,
                )

            decomp = curation_info.pop("decomposition_points", {})
            query_dir = output_path / "query"
            if "core_xyz" in decomp and len(decomp["core_xyz"]):
                np.savez_compressed(
                    query_dir / "core_points.npz", xyz=decomp["core_xyz"]
                )
            if "tail_art_xyz" in decomp and len(decomp["tail_art_xyz"]):
                np.savez_compressed(
                    query_dir / "artifact_points.npz", xyz=decomp["tail_art_xyz"]
                )

            diag_by_cam = curation_info.get("diagnostics_by_camera", {})
            curation_reasons = curation_info.get("rejection_reasons_by_camera", {})
            dropped_set = set(curation_info.get("dropped_views", []))
            fit_set = set(curation_info.get("fit_camera_ids", []))
            observed_ids = {obs.camera_id for obs in observations}
            for record in quality_records:
                cam_id = record["camera_id"]
                if cam_id in diag_by_cam or cam_id in observed_ids:
                    record["view_curation"] = dict(
                        diag_by_cam.get(cam_id, {}),
                        curation_dropped=(cam_id in dropped_set),
                        selected_for_fit=(cam_id in fit_set),
                    )
                if cam_id in dropped_set:
                    record["accepted"] = False
                    record["evidence_state"] = "invalid"
                    for reason in curation_reasons.get(
                        cam_id, ["artifact_or_bottom_view_curated"]
                    ):
                        if reason not in record["rejection_reasons"]:
                            record["rejection_reasons"].append(reason)

            (completion_dir / "mask_quality.json").write_text(
                json.dumps(quality_records, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            rejected_quality_frames = [
                record["sam_frame_idx"]
                for record in quality_records
                if not record["accepted"]
            ]

            view_weights_by_id = dict(
                curation_info.get("view_weights_by_camera", {})
            )

            # Stage 3b: Quality-Weighted Negative-Exempt Continuous Voting (F0).
            evidence = _continuous_evidence(
                session,
                initial["coarse_path"],
                coarse_np,
                kept_observations,
                coarse.model,
                dino_masks,
                masks_by_id=curated_masks_by_id,
                exempt_masks=exempt_masks,
                require_full_query=True,
                source_model=source_model,
            )
            evidence_path = output_path / continuous_voting.EVIDENCE_FILENAME
            continuous = _continuous_selection(
                evidence,
                kept_observations,
                config.voting_threshold,
                view_weights_by_id=view_weights_by_id or None,
            )
            del evidence
            voting_pool_indices = continuous.indices
            if voting_pool_indices.size == 0:
                raise ValueError("Multi-view voting selected no Gaussian candidates")

            # Stage 4: Upstream Hidden-BG & Multi-View Visual-Hull Filter (F0 -> F1).
            if config.use_hidden_bg_filter and len(fit_observations) > 1:
                with _source_model_scope(ctx, source_model) as source_scope:
                    (
                        baseline_pool_indices,
                        baseline_global_indices,
                        hidden_bg_info,
                    ) = filter_hidden_background(
                        source_scope.model,
                        coarse.model,
                        voting_pool_indices,
                        coarse_np[voting_pool_indices],
                        fit_observations,
                        query_camera.camera_id,
                        curated_masks_by_id,
                        float(initial["support"].radius),
                    )
            else:
                baseline_pool_indices = voting_pool_indices
                baseline_global_indices = coarse_np[voting_pool_indices]
                hidden_bg_info = {
                    "enabled": False,
                    "initial": int(len(voting_pool_indices)),
                    "kept": int(len(voting_pool_indices)),
                    "removed": 0,
                }

            fine_path = output_path / FINE_FILENAME
            fine_indices_t = torch.from_numpy(
                baseline_pool_indices.astype(np.int64, copy=False)
            ).to(coarse.model.get_xyz.device)
            save_gs(coarse.model, fine_indices_t, str(fine_path))
            shutil.copy2(fine_path, segment_path)
            final_global_indices = baseline_global_indices.copy()
            final_count = int(len(final_global_indices))

            from seg_utils.result_diagnostics import stage_decisions

            stage_selections = stage_decisions(
                len(coarse_np),
                voting_pool_indices,
                continuous.has_evidence,
                hidden_bg_kept_pool_indices=baseline_pool_indices,
                hidden_bg_applied=config.use_hidden_bg_filter,
            )
            stage_selections.update(
                continuous_score=continuous.score,
                positive_mass=continuous.positive_mass,
                negative_mass=continuous.negative_mass,
            )

        completion_info = {
            "strategy": view_plan.strategy,
            "requested_strategy": config.completion_strategy,
            "fallback_reason": view_plan.fallback_reason,
            "render_domain": "coarse",
            "sam_branches": 2 if full_ring else 1,
            "requested_virtual_views": len(virtual_specs),
            "rendered_views": len(observed_specs),
            "valid_masks": len(kept_observations),
            "positive_only_masks": sum(
                item.vote_mode == "rendered_positive_only"
                for item in kept_observations
            ),
            "view_curation": curation_info,
            "continuous_evidence_cache": continuous_voting.EVIDENCE_FILENAME,
            "query_vote_mode": "rendered_full_scene",
            "dino_local_positive_gate": dino_info,
            "skipped_mask_indices": skipped_masks,
            "quality_rejected_mask_indices": rejected_quality_frames,
            "voting_threshold": config.voting_threshold,
            "voting_candidates": int(len(voting_pool_indices)),
            "hidden_bg_filter": hidden_bg_info,
            "view_plan": view_plan.to_dict(),
            "output": FINE_FILENAME,
        }
        current_stage = "fine"
    else:
        shutil.copy2(initial["coarse_path"], segment_path)
        baseline_global_indices = coarse_np.copy()
        final_global_indices = coarse_np.copy()
        final_count = int(len(final_global_indices))
        kept_observations = [initial["query_observation"]]
        fit_observations = [initial["query_observation"]]
        curated_masks_by_id = {
            query_camera.camera_id: build_three_zone_mask(
                initial["query_observation"].mask, allows_negative=True
            )
        }
        completion_info = {
            "strategy": "query_only",
            "requested_virtual_views": 0,
            "rendered_views": 1,
            "valid_masks": 1,
            "skipped_mask_indices": [],
            "quality_rejected_mask_indices": [],
            "voting_threshold": None,
            "hidden_bg_filter": {"strategy": "disabled_for_query_only"},
            "view_plan": view_plan.to_dict(),
            "output": None,
        }
        current_stage = "coarse"

    # Persist initial selection.npz before Stage 5 so _apply_boundary_refinement can read it.
    from seg_utils.result_diagnostics import save_selection

    save_selection(
        output_path,
        _original_ply_path(ctx),
        coarse_np,
        final_global_indices,
        baseline_indices=baseline_global_indices,
        edge_pruned_indices=np.empty(0, dtype=np.int64),
        stages=stage_selections,
    )

    boundary_info: dict[str, Any] = {
        "applied": False,
        "reason": "Available through the interactive Apply / update refinement action",
    }
    edge_pruned_indices = np.empty(0, dtype=np.int64)

    if config.auto_boundary_refinement:
        kept_after_edge, pruned_after_edge, boundary_info = (
            _apply_boundary_refinement(
                session,
                fine_path or initial["coarse_path"],
                fit_observations,
                source_model=source_model,
                coarse_path=initial["coarse_path"],
                masks_by_id=curated_masks_by_id,
            )
        )
        if kept_after_edge is not None:
            final_global_indices = kept_after_edge
            edge_pruned_indices = pruned_after_edge
            final_count = int(len(final_global_indices))
        current_stage = "compression"

    postprocess_state = ArbitraryPostprocessState(
        session=session,
        observations=tuple(kept_observations),
        fit_observations=tuple(fit_observations),
        vote_source_path=initial["coarse_path"],
        baseline_path=fine_path or initial["coarse_path"],
        planning_target=tuple(float(value) for value in view_plan.target),
        evidence_path=evidence_path,
        votes_path=evidence_path,
        view_weights_by_id=view_weights_by_id,
    )
    if virtual_specs:
        observed_cameras.clear()
    _release_cuda()

    # Stage 6: Exposure Cleanup (Ownership) -> Inpaint Contour Prune -> background export.
    (
        extra,
        ownership_info,
        contour_pruned,
        contour_info,
        edge_pruned_audit,
        background_path,
    ) = _run_background_cleanup_stages(
        session,
        coarse_np,
        final_global_indices,
        edge_pruned_indices,
        fit_observations,
        view_plan.target,
        source_model,
        masks_by_id=curated_masks_by_id,
        virtual_specs_present=bool(virtual_specs),
    )
    previews = (
        _render_final_previews(session, segment_path, observed_specs)
        if render_previews
        else []
    )

    save_selection(
        output_path,
        _original_ply_path(ctx),
        coarse_np,
        final_global_indices,
        baseline_indices=baseline_global_indices,
        edge_pruned_indices=edge_pruned_indices,
        stages=stage_selections,
        ownership_indices=extra,
        contour_prune_indices=contour_pruned,
    )

    params = {
        "mode": "arbitrary_view",
        "model_path": ctx.model_path,
        "ply_path": ctx.ply_path,
        "source_path": ctx.source_path,
        "object_name": query.object_name,
        "query": {
            "camera_id": query.query_camera_id,
            "text": query.text,
            "foreground_points": query.fg_points,
            "background_points": query.bg_points,
            "box": query.box,
        },
        "config": asdict(config),
        "render_background_rgb": ctx.background.detach().cpu().tolist(),
        "planning_preview": (
            prepared_preview.snapshot() if prepared_preview is not None else None
        ),
        "object_support": initial["support"].to_dict(),
        "query_ray_profile": initial["ray_profile"].to_dict(),
        "initial_segmentation": {
            "foreground_gaussians": int(len(coarse_np)),
            "support_seed_gaussians": initial["support_seed_count"],
            "output": COARSE_FILENAME,
        },
        "view_completion": completion_info,
        "post_processing": {
            "boundary_compression": boundary_info,
            "ownership": ownership_info,
            "contour_prune": contour_info,
            "edge_pruned_audit": edge_pruned_audit,
        },
        "final_gaussians": final_count,
        "current_stage": current_stage,
    }
    (output_path / PARAMS_FILENAME).write_text(
        json.dumps(params, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "seg_path": str(segment_path),
        "coarse_path": str(initial["coarse_path"]),
        "fine_path": str(fine_path) if fine_path else None,
        "compression_path": (
            str(output_path / COMPRESSION_FILENAME)
            if boundary_info["applied"]
            else None
        ),
        "background_path": background_path,
        "preview_images": previews,
        "object_support": initial["support"],
        "camera_registry": registry,
        "postprocess_state": postprocess_state,
        "params": params,
        "current_stage": current_stage,
    }

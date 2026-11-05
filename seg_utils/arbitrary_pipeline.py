"""Arbitrary-query segmentation with coarse-model six-face or ring completion.

The pipeline does not require training cameras. The query mask creates an
initial Gaussian candidate set and an explicitly ambiguous ray-depth profile.
Support and spatial previews derive from that same center projection; raster
contributions are still computed in the full source scene before slicing.
The general path visits six query-relative faces in the coarse model. The
large-building preset adds original-scene Query evidence and visible-background
vetoes from a separate full-scene SAM pass. Elevated queries fall
back to six-face sampling when the ring cannot form an angular voting core.
Each SAM pass votes only in its own rendering domain. ABR is independent and
off by default; interactive refinement uses the coarse-domain observations.
Viewer runs borrow its original model under the renderer lock, including Query
planning and background evidence. Offline runs own stage-scoped models instead.
Borrowed models never enter saved/session state and are never released here.
Helpers borrow models across rendering, SAM and voting. SAM should have enough
separate or shared GPU capacity for this overlap.
Optional DINO checks only supplemental positives; original masks and negative
votes remain available. Changing its settings requires a new segmentation.
Continuous voting optionally aggregates raw contributions over the entire
coarse pool. Query contributions use the full scene; DINO withdrawals abstain.
The original three-state votes remain the connectivity core evidence. Sidecar
caches reuse renders and explicitly distinguish a missing full-scene Query.
"""

from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from itertools import product
import json
from pathlib import Path
import shutil
from typing import Any, Optional

import cv2
import numpy as np
import torch

from gaussiansplatting.scene.gaussian_model import GaussianModel

from seg_utils.boundary_compression import compute_boundary_compression_axes
from seg_utils.camera_registry import CameraRegistry
from seg_utils.camera_types import CameraSpec
from seg_utils import continuous_voting
from seg_utils.ensemble_utils import ensemble, mask_inverse, project_query_centers
from seg_utils.gaussian_model_scope import BorrowedGaussianModel, GaussianModelScope
from seg_utils.general_utils import (
    call_sam_video_segment,
    load_masks_from_folder,
    save_background_gs,
    save_gs,
    validate_sam_service,
)
from seg_utils.observations import (
    Observation,
    bind_observations,
    load_observation_manifest,
    save_observation_manifest,
)
from seg_utils.object_support import (
    ObjectSupport,
    SceneBounds,
    estimate_scene_bounds,
)
from seg_utils.pipeline import SegmentationContext
from seg_utils.query_support import QuerySupportEvidence
from seg_utils.render_utils import mask_render_evidence, query_render_contributions, render_gsplat_camera
from seg_utils.session import (
    ArbitraryViewConfig,
    SegmentationQuery,
    SegmentationSession,
)


CAMERAS_FILENAME = "cameras.json"
PARAMS_FILENAME = "segmentation_params.json"
SEGMENT_FILENAME = "segment.ply"
COARSE_FILENAME = "coarse.ply"
FINE_FILENAME = "fine.ply"
COMPRESSION_FILENAME = "compression.ply"
BACKGROUND_FILENAME = "background.ply"
VOTES_FILENAME = "multiview_votes.npz"
VOTE_CACHE_VERSION = 5
COARSE_EVIDENCE_PROFILE = "coarse_visibility_v1"
BUILDING_EVIDENCE_PROFILE = "rendered_query_full_scene_veto_v2"
BACKGROUND_VETO_SEPARATION_DEGREES = 30.0
CONNECTIVITY_SCALE_PERCENTILE = 75.0
_NEIGHBOR_CELL_OFFSETS = tuple(product((-1, 0, 1), repeat=3))


@dataclass(frozen=True)
class ArbitraryPostprocessState:
    """In-memory bindings needed to tune one completed Viser result."""

    session: SegmentationSession
    observations: tuple[Observation, ...]
    vote_source_path: Path
    baseline_path: Path
    planning_target: tuple[float, float, float]
    votes_path: Optional[Path] = None

    @property
    def supports_voting_update(self) -> bool:
        return self.votes_path is not None


def _original_ply_path(ctx: SegmentationContext) -> Path:
    return Path(ctx.ply_path)


def _load_gaussians(
    ctx: SegmentationContext,
    ply_path: Optional[str | Path] = None,
) -> GaussianModel:
    gaussians = GaussianModel(ctx.sh_degree)
    gaussians.load_ply(str(ply_path or _original_ply_path(ctx)))
    return gaussians


def _source_model_scope(ctx, borrowed: BorrowedGaussianModel | None = None):
    """Borrow the validated Viewer source or own an offline stage's model."""
    path = _original_ply_path(ctx)
    if borrowed is None:
        return GaussianModelScope(ctx.sh_degree, path)
    borrowed.require_match(path, ctx.sh_degree, ctx.background.device)
    return nullcontext(borrowed)


def _release_cuda() -> None:
    torch.cuda.empty_cache()


def inspect_scene_bounds(ctx: SegmentationContext) -> SceneBounds:
    """Load only the trained PLY and estimate navigation bounds."""
    gaussians = _load_gaussians(ctx)
    bounds = estimate_scene_bounds(gaussians.get_xyz)
    del gaussians
    torch.cuda.empty_cache()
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
    torch.cuda.empty_cache()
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
    points.extend(
        [[point[0], point[1], 0] for point in query.bg_points]
    )
    boxes = [query.box] if query.box else None
    return points, boxes


def _call_sam(
    frame_folder: Path,
    query: SegmentationQuery,
    api_url: str,
) -> tuple[Path, dict[int, dict[str, float | None]]]:
    points, boxes = _sam_prompt(query)
    result = call_sam_video_segment(
        frame_folder=str(frame_folder),
        first_frame_idx=0,
        points=points,
        boxes=boxes,
        text=(
            query.text.strip()
            if query.text and query.text.strip()
            else None
        ),
        object_name=query.object_name,
        api_url=f"{api_url.rstrip('/')}/segment",
    )
    if not result.get("success"):
        raise RuntimeError(
            f"SAM segmentation failed: {result.get('message', result)}"
        )
    try:
        mask_folder = result["result_paths"][query.object_name]["mask_folder"]
    except KeyError as error:
        raise RuntimeError("SAM response did not contain the requested object") from error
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
        for field in (
            "predicted_iou",
            "effective_iou",
            "object_probability",
        ):
            value = raw_record.get(field)
            if value is None:
                metrics[field] = None
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RuntimeError(
                    f"SAM frame_quality frame {frame_idx} has invalid {field}"
                )
            numeric = float(value)
            if not np.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
                raise RuntimeError(
                    f"SAM frame_quality frame {frame_idx} has out-of-range {field}"
                )
            metrics[field] = numeric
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


def _freeze_query_anchor(mask_folder: Path, initial: dict[str, Any], object_name: str) -> None:
    """Restore the accepted query mask in both persisted and voting evidence."""
    if mask_folder.resolve() == Path(initial["mask_folder"]).resolve():
        raise ValueError("Completion SAM must not overwrite the original query output")
    mask = (initial["query_observation"].mask > 0).astype(np.uint8)
    zero_files = [path for path in mask_folder.iterdir()
                  if path.suffix.lower() in {".jpg", ".png"} and path.stem.isdigit() and int(path.stem) == 0]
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
        query_area_ratio
        * (query_distance / max(observation_distance, 1e-6)) ** 2,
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
        if (
            predicted_iou is not None
            and predicted_iou < predicted_iou_threshold
        ):
            rejection_reasons.append("sam_predicted_iou_below_threshold")
        if support_xyz is not None:
            identity_metrics = _target_identity_metrics(observation, support_xyz)
            if identity_metrics["anchor_in_frame_ratio"] < 0.5:
                partial_reasons.append("trusted_target_severely_cropped")
            if identity_metrics["anchor_mask_coverage"] < 0.5:
                partial_reasons.append("mask_partially_covers_trusted_target")
            if identity_metrics["mask_inside_target_region_ratio"] < 0.5:
                partial_reasons.append("mask_extends_beyond_trusted_target")
            # Partial support cannot prescribe the full silhouette. However,
            # a mask disjoint from both its points AND its expanded region
            # supplies no target identity when the support is in frame.
            if (identity_metrics["anchor_in_frame_ratio"] >= 0.5
                    and identity_metrics["anchor_mask_coverage"] == 0.0
                    and identity_metrics["mask_inside_target_region_ratio"] == 0.0):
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
            "query_anchor" if is_query else
            "rendered_positive_only" if partial_reasons else "rendered_full"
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


def _target_identity_metrics(observation: Observation, support_xyz: np.ndarray) -> dict[str, Any]:
    """Check identity against trusted 3D support, independently of SAM's score.

    Use a generous projected region instead of treating a partial query surface
    as a complete silhouette. Occluded/cropped support cannot certify a mask.
    """
    camera = observation.camera_spec
    xyz = np.asarray(support_xyz, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Trusted support must contain finite 3D points")
    points = xyz @ camera.world_to_camera[:3, :3].T + camera.world_to_camera[:3, 3]
    front = points[:, 2] > camera.znear
    projected = points @ camera.intrinsics.T
    uv = projected[:, :2] / np.maximum(points[:, 2:3], 1e-8)
    inside = (front & (uv[:, 0] >= 0) & (uv[:, 0] < camera.width)
              & (uv[:, 1] >= 0) & (uv[:, 1] < camera.height))
    coverage = 0.0
    region_ratio = 0.0
    if inside.any():
        # Repeated Gaussian centers must not multiply one pixel's influence.
        pixels = np.unique(np.floor(uv[inside]).astype(np.int64), axis=0)
        coverage = float((observation.mask[pixels[:, 1], pixels[:, 0]] > 0).mean())
        lo, hi = np.quantile(uv[inside], [0.01, 0.99], axis=0)
        margin = np.maximum((hi - lo) * 0.35, 4.0)
        lo = np.maximum(np.floor(lo - margin), 0).astype(int)
        hi = np.minimum(np.ceil(hi + margin) + 1, [camera.width, camera.height]).astype(int)
        mask = observation.mask > 0
        region_ratio = float(mask[lo[1]:hi[1], lo[0]:hi[0]].sum() / max(int(mask.sum()), 1))
    return {
        "target_identity_check_applied": True,
        "anchor_in_frame_ratio": float(inside.mean()),
        "anchor_mask_coverage": coverage,
        "mask_inside_target_region_ratio": region_ratio,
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


def _vote_gaussians(
    xyz: torch.Tensor,
    camera_observations: list[Observation],
    threshold: float,
) -> torch.Tensor:
    votes = _project_gaussian_votes(xyz, camera_observations)
    return _select_vote_indices(votes, threshold)


def _project_gaussian_votes(
    xyz: torch.Tensor,
    camera_observations: list[Observation],
    gaussians: Any = None,
    candidate_indices: Optional[torch.Tensor] = None,
    evidence_collector: Optional[dict] = None,
) -> torch.Tensor:
    """Return one explicit {-1,0,1} vote column per Observation."""
    if not camera_observations:
        raise ValueError("Gaussian voting requires camera-bound observations")
    if gaussians is not None and len(gaussians.get_xyz) != len(xyz):
        raise ValueError("Rendered voting model does not match candidate rows")
    if candidate_indices is not None:
        candidate_indices = candidate_indices.to(device=xyz.device, dtype=torch.long)
        if candidate_indices.ndim != 1 or (candidate_indices.numel() and (
            int(candidate_indices.min()) < 0 or int(candidate_indices.max()) >= len(xyz)
        )):
            raise ValueError("Candidate indices are outside the rendering model")
    candidate_xyz = xyz if candidate_indices is None else xyz[candidate_indices]
    votes = []
    for observation in camera_observations:
        mode = getattr(observation, "vote_mode", "legacy_center")
        if mode.startswith("rendered_"):
            if gaussians is None:
                raise ValueError("Rendered votes require the matching Gaussian model")
            evidence = mask_render_evidence(gaussians, observation.camera_spec, observation.mask)
            if candidate_indices is not None:
                evidence = evidence[candidate_indices]
            if evidence_collector is not None:
                evidence_collector[observation.camera_id] = evidence.detach().cpu().numpy()
            point_mask = _render_evidence_votes(
                evidence, allow_negative=mode == "rendered_full"
            )
            votes.append(point_mask)
            continue
        mask_tensor = torch.from_numpy(observation.mask).to(xyz.device)
        point_mask, _ = mask_inverse(
            candidate_xyz,
            observation.render_camera,
            mask_tensor,
        )
        votes.append(point_mask.to(torch.int8))
    return torch.stack(votes, dim=1)


def _render_evidence_votes(evidence: torch.Tensor, *, allow_negative: bool) -> torch.Tensor:
    """Only visible, predominantly inside/outside splats cast signed votes.

    Mass is measured at the bounded evidence-render resolution. A quarter
    alpha-pixel is the minimum usable signal. Mixed footprints stay unknown;
    absence from a partial mask never becomes background evidence.
    """
    if evidence.ndim != 2 or evidence.shape[1] != 2:
        raise ValueError("Rendered evidence must have shape [Gaussians, 2]")
    if not torch.isfinite(evidence).all() or (evidence < 0).any():
        raise ValueError("Rendered evidence must be finite and non-negative")
    foreground, total = evidence.unbind(dim=1)
    fraction = (foreground / total.clamp_min(1e-8)).clamp(0, 1)
    visible = total >= 0.25
    votes = torch.full((len(evidence),), -1, dtype=torch.int8, device=evidence.device)
    votes[visible & (fraction >= 0.5)] = 1
    if allow_negative:
        votes[visible & (fraction <= 0.1)] = 0
    return votes


def _select_vote_indices(votes: torch.Tensor, threshold: float) -> torch.Tensor:
    if votes.ndim != 2 or votes.shape[1] == 0:
        raise ValueError("Gaussian votes must have shape [points, views]")
    _, indices = ensemble([votes], threshold=threshold)
    return indices


def _camera_separation_matrix(
    observations: list[Observation] | tuple[Observation, ...],
    planning_target: np.ndarray,
) -> np.ndarray:
    """Return pairwise target-relative camera separation in degrees."""
    target = np.asarray(planning_target, dtype=np.float64)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("planning_target must contain three finite coordinates")
    directions = []
    for observation in observations:
        direction = (
            np.asarray(observation.camera_spec.position, dtype=np.float64)
            - target
        )
        norm = float(np.linalg.norm(direction))
        if not np.isfinite(norm) or norm <= 1e-8:
            raise ValueError(
                f"Camera {observation.camera_id} is too close to the planning target"
            )
        directions.append(direction / norm)
    unit_directions = np.stack(directions, axis=0)
    cosine = np.clip(unit_directions @ unit_directions.T, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def _full_scene_background_veto(
    votes: torch.Tensor,
    observations: list[Observation],
    planning_target: np.ndarray,
    query_camera_id: str,
) -> torch.Tensor:
    """Require visible background in two separated, non-Query directions.

    Occlusion and partial masks supply unknown votes, never negative evidence.
    Coincident endpoints of the two ring branches cannot corroborate each other.
    Auxiliary foreground votes never create new candidates or positive votes.
    """
    if votes.ndim != 2 or votes.shape[1] != len(observations):
        raise ValueError("Full-scene votes must match their camera-bound observations")
    veto = torch.zeros(votes.shape[0], dtype=torch.bool, device=votes.device)
    angles = _camera_separation_matrix(observations, planning_target)
    for first, observation in enumerate(observations):
        if observation.camera_id == query_camera_id:
            continue
        for second in range(first + 1, len(observations)):
            if observations[second].camera_id == query_camera_id:
                continue
            if angles[first, second] + 1e-5 >= BACKGROUND_VETO_SEPARATION_DEGREES:
                veto |= (votes[:, first] == 0) & (votes[:, second] == 0)
    return veto


def _uncorroborated_background_veto(
    votes: torch.Tensor,
    observations: list[Observation],
    query_camera_id: str,
) -> torch.Tensor:
    """Reject visible background without any original-scene target positive.

    An occluded candidate stays unknown. Query and partial-mask positives
    protect candidates, while only non-Query full masks can supply negatives.
    These original-scene votes must not be changed by the DINO classifier.
    """
    if votes.ndim != 2 or votes.shape[1] != len(observations):
        raise ValueError("Full-scene votes must match their camera-bound observations")
    columns = [
        index for index, item in enumerate(observations)
        if item.camera_id != query_camera_id and item.vote_mode == "rendered_full"
    ]
    if not columns:
        return torch.zeros(len(votes), dtype=torch.bool, device=votes.device)
    target_positive = (votes == 1).any(dim=1)
    visible_background = (votes[:, columns] == 0).any(dim=1)
    return ~target_positive & visible_background


def _prepare_dino_positive_masks(
    session: SegmentationSession,
    initial: dict[str, Any],
    observations: list[Observation],
    completion_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit a fresh Query head and assess saved RGB; optionally borrow cached weights."""
    info: dict[str, Any] = {
        "enabled": session.config.use_dino_local_positive_gate,
        "status": "disabled", "downgraded_positive_votes": 0,
    }
    if not session.config.use_dino_local_positive_gate:
        return {}, info
    from seg_utils.dino_gate import DinoLocalPositiveGate

    directory = completion_dir / "dino_local_positive"
    directory.mkdir()
    mask_dir = directory / "masks"
    mask_dir.mkdir()
    if session.dino_provider is None:
        gate = DinoLocalPositiveGate(session.config.dino_model_path, device="cuda")
    else:
        gate = session.dino_provider.new_gate(session.config.dino_model_path, device="cuda")
    query = initial["query_observation"]
    query_frame = session.output_dir / "query/frames/00000.jpg"
    rgb = cv2.imread(str(query_frame))
    if rgb is None:
        raise OSError(f"Cannot read DINO Query RGB: {query_frame}")
    training = gate.fit(
        cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), query.mask,
        query.camera_spec, initial["support"],
    )
    gate.save_patch_diagnostics(directory / "query_patches.npz", training=True)
    patch_dir = directory / "patches"
    patch_dir.mkdir()
    info.update(
        status=training["status"], reason=training.get("reason"),
        threshold=session.config.dino_local_positive_threshold,
        query_training=training, masks="completion/dino_local_positive/masks",
        views=[],
    )
    masks = {}
    if training["status"] == "ready":
        for item in observations:
            if item.camera_id == session.query.query_camera_id:
                continue
            frame = completion_dir / "frames" / f"{item.sam_frame_idx:05d}.jpg"
            rgb = cv2.imread(str(frame))
            if rgb is None:
                raise OSError(f"Cannot read DINO supplemental RGB: {frame}")
            mask, metrics = gate.filter_mask(
                cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), item.mask,
                item.camera_spec, session.config.dino_local_positive_threshold,
            )
            destination = mask_dir / f"{item.sam_frame_idx:05d}.png"
            if not cv2.imwrite(str(destination), mask):
                raise OSError(f"Cannot save DINO foreground mask: {destination}")
            masks[item.camera_id] = mask
            gate.save_patch_diagnostics(patch_dir / f"{item.sam_frame_idx:05d}.npz")
            info["views"].append(dict(
                metrics, camera_id=item.camera_id, sam_frame_idx=item.sam_frame_idx,
                downgraded_positive_votes=0,
            ))
    if session.dino_provider is not None:
        info['backbone_preparation'] = session.dino_provider.diagnostics()
    del gate
    _release_cuda()
    return masks, info


def _limit_dino_positive_votes(
    votes: torch.Tensor,
    observations: list[Observation],
    gaussians: GaussianModel,
    masks: dict[str, np.ndarray],
    info: dict[str, Any],
    evidence_collector: Optional[dict] = None,
) -> dict[str, np.ndarray]:
    """Downgrade only original positives using the same coarse rendering domain."""
    removed_rows, removed_columns = [], []
    metrics = {item["camera_id"]: item for item in info.get("views", [])}
    for column, item in enumerate(observations):
        if item.camera_spec.source == "query" or item.camera_id not in masks:
            continue
        evidence = mask_render_evidence(gaussians, item.camera_spec, masks[item.camera_id])
        if evidence_collector is not None:
            evidence_collector[item.camera_id] = evidence[:, 0].detach().cpu().numpy()
        confirmed = _render_evidence_votes(evidence, allow_negative=False) == 1
        removed = (votes[:, column] == 1) & ~confirmed
        rows = torch.nonzero(removed, as_tuple=True)[0].cpu().numpy()
        removed_rows.append(rows)
        removed_columns.append(np.full(len(rows), column, dtype=np.int32))
        count = int(removed.sum())
        votes[removed, column] = -1
        metrics[item.camera_id]["downgraded_positive_votes"] = count
        info["downgraded_positive_votes"] += count
    return dict(rows=np.concatenate(removed_rows) if removed_rows else np.empty(0, np.int64),
                columns=np.concatenate(removed_columns) if removed_columns else np.empty(0, np.int32))


def _dino_gate_cache_signature(config: ArbitraryViewConfig) -> dict[str, Any]:
    """Bind baked local checks without requiring model weights during retuning."""
    if not getattr(config, "use_dino_local_positive_gate", False):
        return {"enabled": False}
    from seg_utils.dino_gate import DINO_GATE_VERSION
    return {
        "enabled": True, "version": DINO_GATE_VERSION,
        "model_path": getattr(config, "dino_model_path", ""),
        "threshold": float(getattr(config, "dino_local_positive_threshold", 0.2)),
    }


def _grow_candidates_from_core(
    xyz: np.ndarray,
    candidate_mask: np.ndarray,
    core_mask: np.ndarray,
    connection_radius: float,
) -> np.ndarray:
    """Keep candidate centers reachable from a strong core in a radius graph."""
    points = np.asarray(xyz, dtype=np.float32)
    candidates = np.asarray(candidate_mask, dtype=bool)
    core = np.asarray(core_mask, dtype=bool)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Gaussian xyz must have shape [points, 3]")
    if candidates.shape != (len(points),) or core.shape != (len(points),):
        raise ValueError("Candidate and core masks must match Gaussian xyz")
    if not np.isfinite(points).all():
        raise ValueError("Gaussian xyz contains non-finite coordinates")
    if not np.isfinite(connection_radius) or connection_radius <= 0.0:
        raise ValueError("connection_radius must be positive and finite")
    if np.any(core & ~candidates):
        raise ValueError("Strong core must be a subset of voting candidates")

    candidate_indices = np.flatnonzero(candidates)
    local_points = points[candidate_indices]
    local_core = core[candidate_indices]
    if not local_core.any():
        return np.zeros(len(points), dtype=bool)
    if local_core.all():
        return candidates.copy()

    origin = local_points.min(axis=0)
    cells = np.floor(
        (local_points - origin) / float(connection_radius)
    ).astype(np.int64)
    mutable_buckets: dict[tuple[int, int, int], list[int]] = {}
    for local_index, cell in enumerate(cells):
        key = (int(cell[0]), int(cell[1]), int(cell[2]))
        mutable_buckets.setdefault(key, []).append(local_index)
    buckets = {
        key: np.asarray(indices, dtype=np.int64)
        for key, indices in mutable_buckets.items()
    }

    reached = local_core.copy()
    frontier = deque(int(index) for index in np.flatnonzero(local_core))
    radius_squared = float(connection_radius) ** 2
    while frontier:
        current = frontier.popleft()
        cell = cells[current]
        for offset in _NEIGHBOR_CELL_OFFSETS:
            key = (
                int(cell[0]) + offset[0],
                int(cell[1]) + offset[1],
                int(cell[2]) + offset[2],
            )
            nearby = buckets.get(key)
            if nearby is None:
                continue
            unseen = nearby[~reached[nearby]]
            if unseen.size == 0:
                continue
            delta = local_points[unseen] - local_points[current]
            connected = unseen[
                np.einsum("ij,ij->i", delta, delta) <= radius_squared
            ]
            if connected.size:
                reached[connected] = True
                frontier.extend(int(index) for index in connected)

    retained = np.zeros(len(points), dtype=bool)
    retained[candidate_indices[reached]] = True
    return retained


def _select_connected_vote_indices(
    votes: torch.Tensor,
    xyz: torch.Tensor,
    scales: torch.Tensor,
    observations: list[Observation] | tuple[Observation, ...],
    planning_target: np.ndarray,
    config: ArbitraryViewConfig,
    trusted_support: ObjectSupport | None = None,
    voting_indices: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Select loose vote candidates connected to angularly strong evidence."""
    if votes.ndim != 2 or votes.shape[1] == 0:
        raise ValueError("Gaussian votes must have shape [points, views]")
    if votes.shape[1] != len(observations):
        raise ValueError("Vote columns do not match retained Observations")
    if xyz.ndim != 2 or xyz.shape != (votes.shape[0], 3):
        raise ValueError("Gaussian xyz does not match the vote matrix")
    if scales.ndim != 2 or scales.shape != (votes.shape[0], 3):
        raise ValueError("Gaussian scales do not match the vote matrix")
    if len(observations) < config.core_min_positive_views:
        raise ValueError(
            "Strong-evidence filtering needs at least "
            f"{config.core_min_positive_views} accepted masks, but only "
            f"{len(observations)} are available. Lower the SAM quality "
            "threshold or provide a query that yields more valid views."
        )

    loose_indices = voting_indices
    if loose_indices is None:
        loose_indices = _select_vote_indices(votes, config.voting_threshold)
    if loose_indices.numel() == 0:
        raise ValueError("Multi-view voting selected no Gaussian candidates")
    loose = torch.zeros(votes.shape[0], dtype=torch.bool, device=votes.device)
    loose[loose_indices.to(votes.device)] = True
    positive = votes == 1
    positive_count = positive.sum(dim=1)

    separations = _camera_separation_matrix(observations, planning_target)
    angular_requirement_applied = config.core_min_positive_views >= 2
    angular_support = (
        torch.zeros_like(loose)
        if angular_requirement_applied
        else positive_count >= 1
    )
    qualifying_pairs = 0
    for first in range(len(observations)):
        for second in range(first + 1, len(observations)):
            if (
                separations[first, second] + 1e-6
                < config.core_min_view_separation_degrees
            ):
                continue
            qualifying_pairs += 1
            angular_support |= positive[:, first] & positive[:, second]
    if angular_requirement_applied and qualifying_pairs == 0:
        maximum_separation = float(separations.max(initial=0.0))
        raise ValueError(
            "No accepted camera pair reaches the configured core view "
            f"separation ({config.core_min_view_separation_degrees:.1f} deg; "
            f"available maximum {maximum_separation:.1f} deg)."
        )

    core = (
        loose
        & (positive_count >= config.core_min_positive_views)
        & angular_support
    )
    unanchored_core_count = 0
    if trusted_support is not None:
        center = torch.as_tensor(trusted_support.center, device=xyz.device, dtype=xyz.dtype)
        # Visibility alone cannot establish object identity: detached background
        # can receive several high-confidence rendered votes. Start cores near
        # the query support; remote candidates must connect to those cores.
        anchored = torch.linalg.norm(xyz - center, dim=1) <= (
            trusted_support.radius * 2.0 + scales.amax(dim=1) * 3.0
        )
        unanchored_core_count = int((core & ~anchored).sum())
        core &= anchored
    core_count = int(core.sum().item())
    if core_count == 0:
        maximum_positive = int(positive_count.max().item())
        requirement = f"is {config.core_min_positive_views}"
        if angular_requirement_applied:
            requirement += (
                " with "
                f"{config.core_min_view_separation_degrees:.1f} deg separation"
            )
        raise ValueError(
            "No strong-evidence Gaussian core was found. The best candidate "
            f"has {maximum_positive} positive views; the configured minimum "
            f"{requirement}."
        )

    scale_values = scales.detach().amax(dim=1).to(device="cpu").numpy()
    core_numpy = core.detach().to(device="cpu").numpy()
    if not np.isfinite(scale_values).all() or np.any(scale_values <= 0.0):
        raise ValueError("Activated Gaussian scales must be positive and finite")
    scale_reference = float(
        np.percentile(
            scale_values[core_numpy],
            CONNECTIVITY_SCALE_PERCENTILE,
        )
    )
    connection_radius = (
        scale_reference * config.connectivity_scale_multiplier
    )
    xyz_numpy = xyz.detach().to(device="cpu", dtype=torch.float32).numpy()
    extent = np.ptp(xyz_numpy[core_numpy], axis=0)
    numeric_floor = max(float(np.linalg.norm(extent)) * 1e-7, 1e-8)
    connection_radius = max(connection_radius, numeric_floor)

    loose_numpy = loose.detach().to(device="cpu").numpy()
    retained = _grow_candidates_from_core(
        xyz_numpy,
        loose_numpy,
        core_numpy,
        connection_radius,
    )
    retained_indices = torch.from_numpy(
        np.flatnonzero(retained).astype(np.int64, copy=False)
    )
    loose_count = int(loose_numpy.sum())
    retained_count = int(retained.sum())
    diagnostics = {
        "strategy": "strong_evidence_core_connected_growth",
        "accepted_views": len(observations),
        "voting_candidates": loose_count,
        "strong_core_gaussians": core_count,
        "query_support_anchor_applied": trusted_support is not None,
        "unanchored_core_gaussians": unanchored_core_count,
        "positive_only_views": sum(getattr(o, "vote_mode", "") == "rendered_positive_only" for o in observations),
        "single_view_evidence": len(observations) == 1,
        "connected_growth_gaussians": retained_count - core_count,
        "retained_gaussians": retained_count,
        "disconnected_gaussians_removed": loose_count - retained_count,
        "core_min_positive_views": config.core_min_positive_views,
        "core_min_view_separation_degrees": (
            config.core_min_view_separation_degrees
        ),
        "angular_requirement_applied": angular_requirement_applied,
        "qualifying_camera_pairs": qualifying_pairs,
        "maximum_camera_separation_degrees": float(
            separations.max(initial=0.0)
        ),
        "connectivity_scale_percentile": CONNECTIVITY_SCALE_PERCENTILE,
        "connectivity_scale_reference": scale_reference,
        "connectivity_scale_multiplier": config.connectivity_scale_multiplier,
        "connection_radius": connection_radius,
    }
    return retained_indices, diagnostics


def _save_vote_cache(
    path: Path,
    votes: torch.Tensor,
    source_global_indices: torch.Tensor,
    observations: list[Observation],
    render_domain: str = "coarse",
    evidence_profile: str = COARSE_EVIDENCE_PROFILE,
    dino_gate_signature: Optional[dict[str, Any]] = None,
    use_rendered_query_votes: Optional[bool] = None,
) -> None:
    """Persist compact votes so threshold tuning never reruns SAM/projection."""
    vote_array = votes.detach().to(device="cpu", dtype=torch.int8).numpy()
    global_indices = (
        source_global_indices.detach().to(device="cpu", dtype=torch.int64).numpy()
    )
    if vote_array.shape[0] != global_indices.shape[0]:
        raise ValueError("Vote rows do not match coarse-to-original indices")
    if use_rendered_query_votes is None:
        use_rendered_query_votes = evidence_profile == BUILDING_EVIDENCE_PROFILE
    np.savez(
        path,
        version=np.asarray(VOTE_CACHE_VERSION, dtype=np.int64),
        votes=vote_array,
        source_global_indices=global_indices,
        camera_ids=np.asarray(
            [item.camera_id for item in observations],
            dtype=np.str_,
        ),
        evidence_modes=np.asarray([getattr(item, "vote_mode", "legacy_center") for item in observations]),
        render_domain=np.asarray(render_domain),
        evidence_profile=np.asarray(evidence_profile),
        use_rendered_query_votes=np.asarray(use_rendered_query_votes),
        dino_gate_signature=np.asarray(json.dumps(
            dino_gate_signature or {"enabled": False}, sort_keys=True,
        )),
    )


def _load_vote_cache(
    state: ArbitraryPostprocessState,
) -> tuple[np.ndarray, np.ndarray]:
    if state.votes_path is None:
        raise ValueError(
            "Voting threshold updates require multi-view completion evidence"
        )
    try:
        with np.load(state.votes_path, allow_pickle=False) as data:
            required = {
                "version",
                "votes",
                "source_global_indices",
                "camera_ids",
            }
            missing = required - set(data.files)
            if missing:
                raise ValueError(
                    f"Vote cache is missing fields: {sorted(missing)}"
                )
            version = int(np.asarray(data["version"]).item())
            votes = np.asarray(data["votes"]).copy()
            source_global_indices = np.asarray(
                data["source_global_indices"]
            ).copy()
            raw_camera_ids = np.asarray(data["camera_ids"])
            if raw_camera_ids.ndim != 1:
                raise ValueError("Vote cache camera_ids must be one-dimensional")
            camera_ids = [str(item) for item in raw_camera_ids.tolist()]
            modes = np.asarray(data["evidence_modes"]).tolist() if "evidence_modes" in data else None
            render_domain = str(data["render_domain"].item()) if "render_domain" in data else "coarse"
            evidence_profile = str(data["evidence_profile"].item()) if "evidence_profile" in data else COARSE_EVIDENCE_PROFILE
            rendered_query = (
                bool(data["use_rendered_query_votes"].item())
                if "use_rendered_query_votes" in data else evidence_profile == BUILDING_EVIDENCE_PROFILE
            )
            if version == VOTE_CACHE_VERSION and "use_rendered_query_votes" not in data:
                raise ValueError("Vote cache is missing its Query vote mode; rerun segmentation")
            if version == VOTE_CACHE_VERSION and "dino_gate_signature" not in data:
                raise ValueError("Vote cache is missing its DINO signature; rerun segmentation")
            dino_signature = (
                json.loads(str(data["dino_gate_signature"].item()))
                if "dino_gate_signature" in data else {"enabled": False}
            )
    except (OSError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid arbitrary-view vote cache: {error}") from error

    if version not in {1, 2, 3, 4, VOTE_CACHE_VERSION}:
        raise ValueError(f"Unsupported vote cache version: {version}")
    if render_domain != "coarse":
        raise ValueError("Vote cache rendering domain must be coarse; rerun segmentation to replace full-scene evidence")
    expected_profile = (
        BUILDING_EVIDENCE_PROFILE
        if state.session.config.use_full_scene_background_veto
        else COARSE_EVIDENCE_PROFILE
    )
    if evidence_profile != expected_profile or (
        expected_profile == BUILDING_EVIDENCE_PROFILE and version < 4
    ):
        raise ValueError("Vote cache evidence profile has changed; rerun segmentation")
    if rendered_query != state.session.config.use_rendered_query_votes:
        raise ValueError("Vote cache Query vote mode has changed; rerun segmentation")
    if dino_signature != _dino_gate_cache_signature(state.session.config):
        raise ValueError("Vote cache DINO settings have changed; rerun segmentation")
    expected_modes = [getattr(item, "vote_mode", "legacy_center") for item in state.observations]
    if version == 1:
        if any(mode != "legacy_center" for mode in expected_modes):
            raise ValueError("Legacy center votes cannot be used as rendered evidence; rerun segmentation")
    elif modes != expected_modes:
        raise ValueError("Vote cache evidence modes do not match retained Observations")
    if votes.ndim != 2 or votes.shape[1] == 0:
        raise ValueError("Vote cache votes must have shape [points, views]")
    if not np.issubdtype(votes.dtype, np.integer):
        raise ValueError("Vote cache values must be integers")
    if votes.size and (int(votes.min()) < -1 or int(votes.max()) > 1):
        raise ValueError("Vote cache values must be in {-1, 0, 1}")
    if source_global_indices.ndim != 1:
        raise ValueError("Vote cache source_global_indices must be one-dimensional")
    if votes.shape[0] != source_global_indices.shape[0]:
        raise ValueError("Vote cache row and source-index counts do not match")
    expected_camera_ids = [item.camera_id for item in state.observations]
    if camera_ids != expected_camera_ids or votes.shape[1] != len(camera_ids):
        raise ValueError("Vote cache camera IDs do not match retained Observations")
    return votes.astype(np.int8, copy=False), source_global_indices.astype(
        np.int64,
        copy=False,
    )


def run_query_segmentation(
    session: SegmentationSession,
    *,
    query_rgb: np.ndarray | None = None,
    retain_evidence: bool = False,
    prepared_mask=None,
    source_model: BorrowedGaussianModel | None = None,
) -> dict[str, Any]:
    """Run SAM and Gaussian lifting on the frozen query view."""
    session.query.validate()
    session.config.validate()
    query_camera_spec = session.cameras.get(
        session.query.query_camera_id
    )
    if prepared_mask is not None:
        prepared_mask.require_match(query_camera_spec, session.query, query_rgb, session.config.api_url)

    with _source_model_scope(session.ctx, source_model) as source:
        return _run_query_with_model(session, source.model, query_rgb, retain_evidence, prepared_mask)


def _run_query_with_model(session, gaussians, query_rgb, retain_evidence, prepared_mask):
    """Compute Query evidence without taking ownership of model parameters."""
    query_camera_spec = session.cameras.get(session.query.query_camera_id)
    query_dir = _create_stage_directory(session.output_dir, "query")
    frame_dir = query_dir / "frames"
    frame_dir.mkdir()

    query_camera = query_camera_spec.to_render_camera()
    if query_rgb is None:
        query_rgb, query_alphas, query_render_meta = render_gsplat_camera(
            gaussians, query_camera, query_camera_spec.width, query_camera_spec.height,
            znear=query_camera_spec.znear, zfar=query_camera_spec.zfar,
            backgrounds=session.ctx.background,
        )
        del query_alphas, query_render_meta
    if prepared_mask is None:
        _save_rgb(frame_dir / "00000.jpg", query_rgb)
    mapping_path = query_dir / "frame_mapping.json"
    _write_observation_mapping(
        mapping_path,
        "query",
        [query_camera_spec],
    )

    if prepared_mask is None:
        mask_folder, quality = _call_sam(frame_dir, session.query, session.config.api_url)
        (query_dir / 'sam_quality.json').write_text(json.dumps(quality, indent=2))
    else:
        mask_folder = prepared_mask.save(query_dir)
    _write_observation_mapping(
        mapping_path,
        "query",
        [query_camera_spec],
        mask_folder,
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
        torch.cuda.empty_cache()
        raise ValueError("The query view produced an empty SAM mask")
    query_observation = query_observations[0]

    projection = project_query_centers(gaussians.get_xyz, query_camera, query_observation.mask)
    coarse_indices = projection.indices.detach().cpu()
    if coarse_indices.numel() == 0:
        del query_camera
        torch.cuda.empty_cache()
        raise ValueError("The query mask selected no Gaussians")

    coarse_path = session.output_dir / COARSE_FILENAME
    save_gs(gaussians, coarse_indices, str(coarse_path))
    coarse_xyz = (
        gaussians.get_xyz[
            coarse_indices.to(gaussians.get_xyz.device)
        ]
        .detach()
        .cpu()
        .numpy()
    )
    query_votes = None
    if session.config.use_rendered_query_votes or session.config.voting_method == "continuous":
        # Keep lifting unchanged. Only the subsequent Query vote uses actual
        # full-scene visibility, including occlusion by points outside the pool.
        evidence = mask_render_evidence(gaussians, query_camera_spec, query_observation.mask)
        query_votes = _render_evidence_votes(
            evidence[coarse_indices.to(evidence.device)], allow_negative=True
        ).cpu()
        query_binding = continuous_voting.query_binding(
            _original_ply_path(session.ctx), coarse_indices.numpy(), query_observation)
        continuous_voting.save_cache(query_dir / continuous_voting.QUERY_EVIDENCE_FILENAME,
                                     query_binding, evidence=evidence[coarse_indices.to(evidence.device)].cpu().numpy())
        del evidence
    contributions = query_render_contributions(
        gaussians, query_camera_spec, query_observation.mask, session.query.fg_points
    )
    support_evidence = QuerySupportEvidence.from_scene(
        projection, gaussians.get_xyz, gaussians.get_opacity, contributions,
    )
    del projection, contributions
    ray_profile, support, support_xyz = support_evidence.estimate(
        query_camera_spec, query_observation.mask,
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
    # 保存实际参与质量检查的支持点，分析页无需重新计算支持估计。
    np.savez_compressed(query_dir / "support_points.npz", xyz=support_xyz)

    del query_camera
    torch.cuda.empty_cache()
    return {
        "coarse_path": coarse_path,
        "coarse_indices": coarse_indices,
        "coarse_xyz": coarse_xyz,
        "query_votes": query_votes,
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
    # Preserve the fixed ring sequence independently of its rendering domain.
    keep_empty_frames = session.config.completion_strategy == "full_ring"
    kept_specs = []
    kept_cameras = {}
    for camera_spec in camera_specs:
        camera = camera_spec.to_render_camera()
        is_query = camera_spec.camera_id == session.query.query_camera_id
        if is_query:
            if kept_specs:
                raise ValueError("Completion must begin with the frozen query frame")
            # Keep every video frame in the same selected rendering domain.
            # The accepted full-scene query MASK is restored after propagation.
        image, alphas, render_meta = render_gsplat_camera(
            gaussians,
            camera,
            camera_spec.width,
            camera_spec.height,
            znear=camera_spec.znear,
            zfar=camera_spec.zfar,
            backgrounds=session.ctx.background,
        )
        del alphas, render_meta
        content_ratio = float(np.any(image < 250, axis=2).mean())
        if not keep_empty_frames and not is_query and content_ratio < session.config.empty_frame_threshold:
            del camera
            continue
        frame_index = len(kept_specs)
        _save_rgb(frame_dir / f"{frame_index:05d}.jpg", image)
        kept_specs.append(camera_spec)
        if camera_spec.camera_id in kept_cameras:
            raise ValueError(
                f"Duplicate rendered camera_id: {camera_spec.camera_id}"
            )
        kept_cameras[camera_spec.camera_id] = camera

    return kept_specs, kept_cameras


def _run_full_ring_completion(
    session: SegmentationSession, initial: dict[str, Any], virtual_specs: list[CameraSpec],
    completion_dir: Path,
    gaussians: GaussianModel,
) -> tuple[list[CameraSpec], dict[str, Any], list[Observation], list[int], dict[int, dict]]:
    """Propagate each half ring from Query, then merge camera-bound evidence.

    Each branch retains its original SAM manifest. The canonical completion
    directory has lossless masks and contiguous indices, with exactly one Query.
    """
    query_spec = session.cameras.get(session.query.query_camera_id)
    frame_dir = completion_dir / "frames"
    frame_dir.mkdir()
    mask_folder = completion_dir / session.query.object_name / f"{session.query.object_name}_mask"
    mask_folder.mkdir(parents=True)
    segframes = mask_folder.parent / f"{session.query.object_name}_segframe"
    segframes.mkdir()
    merged_specs, merged_cameras, quality = [], {}, {}
    for name, branch_specs in (("left", virtual_specs[:12]), ("right", virtual_specs[12:])):
        branch = _create_stage_directory(completion_dir, name)
        frames = branch / "frames"
        frames.mkdir()
        specs, cameras = _render_completion_frames(
            session, gaussians, [query_spec, *branch_specs], frames
        )
        mapping = branch / "frame_mapping.json"
        _write_observation_mapping(mapping, f"completion_{name}", specs)
        # Return unused rasterization buffers to other GPU processes while
        # keeping the borrowed model resident across SAM and the next branch.
        _release_cuda()
        masks, branch_quality = _call_sam(frames, session.query, session.config.api_url)
        _freeze_query_anchor(masks, initial, session.query.object_name)
        _write_observation_mapping(mapping, f"completion_{name}", specs, masks)
        branch_obs, _ = _collect_observations(
            mapping, masks, session.cameras, cameras, session.config.empty_mask_threshold
        )
        by_id = {o.camera_id: o for o in branch_obs}
        (branch / "sam_quality.json").write_text(json.dumps(branch_quality, indent=2), encoding="utf-8")
        for local_idx, spec in enumerate(specs):
            if spec.camera_id in merged_cameras:
                if spec.camera_id != query_spec.camera_id:
                    raise ValueError("Full-ring branches contain a duplicate virtual camera")
                continue
            index = len(merged_specs)
            merged_specs.append(spec)
            merged_cameras[spec.camera_id] = cameras[spec.camera_id]
            shutil.copy2(frames / f"{local_idx:05d}.jpg", frame_dir / f"{index:05d}.jpg")
            quality[index] = branch_quality.get(local_idx, {})
            observation = by_id.get(spec.camera_id)
            if observation is not None:
                mask = (observation.mask > 0).astype(np.uint8)
                if not cv2.imwrite(str(mask_folder / f"{index:05d}.png"), mask * 255):
                    raise OSError("Could not save merged full-ring mask")
                rgb = cv2.cvtColor(cv2.imread(str(frame_dir / f"{index:05d}.jpg")), cv2.COLOR_BGR2RGB)
                _save_rgb(segframes / f"{index:05d}.jpg", np.where(mask[..., None], rgb, 255).astype(np.uint8))
    mapping = completion_dir / "frame_mapping.json"
    _write_observation_mapping(mapping, "completion", merged_specs, mask_folder)
    observations, skipped = _collect_observations(
        mapping, mask_folder, session.cameras, merged_cameras, session.config.empty_mask_threshold
    )
    return merged_specs, merged_cameras, observations, skipped, quality


def _run_completion(
    session: SegmentationSession,
    initial: dict[str, Any],
    virtual_specs: list[CameraSpec],
    completion_dir: Path,
    full_ring: bool,
    gaussians: GaussianModel,
) -> tuple[list[CameraSpec], dict[str, Any], list[Observation], list[int], dict[int, dict]]:
    """Run either sampling path in one explicit Gaussian rendering domain."""
    if full_ring:
        return _run_full_ring_completion(
            session, initial, virtual_specs, completion_dir, gaussians
        )
    frame_dir = completion_dir / "frames"
    frame_dir.mkdir()
    query_spec = session.cameras.get(session.query.query_camera_id)
    specs, cameras = _render_completion_frames(
        session, gaussians, [query_spec, *virtual_specs], frame_dir
    )
    mapping_path = completion_dir / "frame_mapping.json"
    _write_observation_mapping(mapping_path, "completion", specs)
    # Release temporary rendering cache, not the live model needed for votes.
    _release_cuda()
    masks, quality = _call_sam(frame_dir, session.query, session.config.api_url)
    _freeze_query_anchor(masks, initial, session.query.object_name)
    _write_observation_mapping(mapping_path, "completion", specs, masks)
    observations, skipped = _collect_observations(
        mapping_path, masks, session.cameras, cameras, session.config.empty_mask_threshold
    )
    return specs, cameras, observations, skipped, quality


def _run_building_background_evidence(
    session: SegmentationSession,
    initial: dict[str, Any],
    virtual_specs: list[CameraSpec],
    planning_target: np.ndarray,
    full_ring: bool,
    require_sam_quality: bool,
    source_model: BorrowedGaussianModel | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Render, segment and vote in the original scene before selecting pool rows.

    The full-scene SAM masks are never projected against the coarse model.
    Only the resulting background veto crosses into the main vote matrix.
    """
    directory = _create_stage_directory(session.output_dir, "background_evidence")
    with _source_model_scope(session.ctx, source_model) as source:
        specs, cameras, observations, skipped, quality = _run_completion(
            session, initial, virtual_specs, directory, full_ring, source.model
        )
        observations, quality_records = _filter_observation_quality(
            observations, session.query.query_camera_id, planning_target, quality,
            session.config.sam_predicted_iou_threshold, require_sam_quality,
            initial["support_xyz"],
        )
        (directory / "mask_quality.json").write_text(
            json.dumps(quality_records, indent=2), encoding="utf-8"
        )
        indices = initial["coarse_indices"].to(source.model.get_xyz.device)
        if not np.array_equal(
            source.model.get_xyz[indices].detach().cpu().numpy(), initial["coarse_xyz"]
        ):
            raise ValueError("Full-scene evidence no longer matches the initial candidate pool")
        observations = [
            replace(item, vote_mode="rendered_full")
            if item.camera_id == session.query.query_camera_id else item
            for item in observations
        ]
        votes = _project_gaussian_votes(
            source.model.get_xyz, observations, source.model, candidate_indices=indices
        )
        separated_veto = _full_scene_background_veto(
            votes, observations, planning_target, session.query.query_camera_id
        )
        uncorroborated_veto = _uncorroborated_background_veto(
            votes, observations, session.query.query_camera_id,
        )
        veto = (separated_veto | uncorroborated_veto).cpu()
        np.savez_compressed(
            directory / 'votes.npz', votes=votes.detach().cpu().numpy().astype(np.int8),
            source_global_indices=indices.detach().cpu().numpy(),
            camera_ids=np.asarray([item.camera_id for item in observations]),
            vote_modes=np.asarray([item.vote_mode for item in observations]),
            two_direction_veto=separated_veto.cpu().numpy(),
            uncorroborated_veto=uncorroborated_veto.cpu().numpy(),
        )
        info = {
            "render_domain": "full_scene",
            "rendered_views": len(specs),
            "valid_masks": len(observations),
            "negative_capable_masks": sum(
                item.vote_mode == "rendered_full" and item.camera_id != session.query.query_camera_id
                for item in observations
            ),
            "skipped_mask_indices": skipped,
            "minimum_separation_degrees": BACKGROUND_VETO_SEPARATION_DEGREES,
            "vetoed_gaussians": int(veto.sum()),
            "two_direction_vetoed_gaussians": int(separated_veto.sum()),
            "uncorroborated_background_vetoed_gaussians": int(uncorroborated_veto.sum()),
            "additional_uncorroborated_vetoed_gaussians": int(
                (uncorroborated_veto & ~separated_veto).sum()
            ),
            "camera_ids": [item.camera_id for item in observations],
            "used_for_positive_votes": False,
        }
        (directory / "summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        del votes, observations
        cameras.clear()
        return veto, info


def _apply_boundary_refinement(
    session: SegmentationSession,
    baseline_path: Path,
    camera_observations: list[Observation],
) -> dict[str, Any]:
    """Apply ABR from an uncompressed baseline using aligned observations."""
    if not camera_observations:
        raise ValueError("ABR requires at least one camera-bound observation")
    eligible = [item for item in camera_observations
                if getattr(item, "vote_mode", "") != "rendered_positive_only"]
    if not eligible:
        raise ValueError("ABR needs a query anchor or a reliable full mask")
    cameras = [item.render_camera for item in eligible]
    masks = [item.mask for item in eligible]

    gaussians = _load_gaussians(session.ctx, baseline_path)
    gaussian_count = len(gaussians.get_xyz)
    if gaussian_count == 0:
        del gaussians
        _release_cuda()
        raise ValueError("ABR cannot refine an empty 3DGS model")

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
            camera.R,
            dtype=torch.float32,
            device=device,
        ).T
        world_to_camera[:3, 3] = torch.as_tensor(
            camera.T,
            dtype=torch.float32,
            device=device,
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

    compression_path = session.output_dir / COMPRESSION_FILENAME
    all_indices = torch.arange(
        gaussian_count,
        device=gaussians.get_xyz.device,
    )
    save_gs(gaussians, all_indices, str(compression_path))
    segment_path = session.output_dir / SEGMENT_FILENAME
    shutil.copy2(compression_path, segment_path)

    if compressed_count:
        del indices, log_factors
    del gaussians
    del metadata, world_to_camera
    del render_metadata, rotations, scales
    del view_matrices, intrinsics, mask_tensors
    del compression_factors, compressed, all_indices
    _release_cuda()
    return {
        "applied": True,
        "min_compression": session.config.abr_min_compression,
        "tolerance_ratio": session.config.abr_tolerance_ratio,
        "original_points": gaussian_count,
        "compressed_points": compressed_count,
        "aligned_views": len(cameras),
        "positive_only_views_excluded": len(camera_observations) - len(eligible),
        "output": COMPRESSION_FILENAME,
    }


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
    torch.cuda.empty_cache()
    return previews


def _load_result_params(state: ArbitraryPostprocessState) -> dict[str, Any]:
    params_path = state.session.output_dir / PARAMS_FILENAME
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
) -> None:
    (state.session.output_dir / PARAMS_FILENAME).write_text(
        json.dumps(params, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def update_arbitrary_voting_threshold(
    state: ArbitraryPostprocessState,
    new_threshold: float,
    voting_method: Optional[str] = None,
) -> dict[str, Any]:
    """只更新投票，撤销旧连通和 ABR；不消费未提交的连通参数。"""
    config = replace(state.session.config, voting_threshold=float(new_threshold),
                     voting_method=voting_method or state.session.config.voting_method)
    return _update_cached_selection(state, config, apply_connectivity=False,
                                    action="update_voting_threshold")


def update_arbitrary_connectivity(
    state: ArbitraryPostprocessState,
    *,
    enabled: bool,
    core_min_positive_views: int,
    core_min_view_separation_degrees: float,
    connectivity_scale_multiplier: float,
) -> dict[str, Any]:
    """对最近确认的投票结果应用或移除连通；投票阈值来自已保存配置。"""
    config = replace(
        state.session.config,
        use_3d_connectivity=enabled,
        core_min_positive_views=int(core_min_positive_views),
        core_min_view_separation_degrees=float(core_min_view_separation_degrees),
        connectivity_scale_multiplier=float(connectivity_scale_multiplier),
    )
    return _update_cached_selection(state, config, apply_connectivity=enabled,
                                    action="update_connectivity")


def _saved_dino_masks(session, observations):
    """Restore baked masks, never refit a Query head while changing voting."""
    if not session.config.use_dino_local_positive_gate:
        return {}
    directory = session.output_dir / "completion/dino_local_positive"
    quality = json.loads((directory / "quality.json").read_text())
    if quality.get("enabled") is not True or "status" not in quality:
        raise ValueError("Missing DINO provenance; rerun segmentation")
    if quality["status"] != "ready":
        if not quality.get("reason"):
            raise ValueError("Unverifiable skipped DINO stage; rerun segmentation")
        return {}
    masks = {}
    records = {record["camera_id"]: record for record in quality.get("views", [])}
    for item in observations:
        if item.camera_spec.source == "query":
            continue
        record = records.get(item.camera_id)
        if record is None or record.get("sam_frame_idx") != item.sam_frame_idx:
            raise ValueError("Saved DINO camera/frame mapping is incomplete; rerun segmentation")
        path = directory / "masks" / f"{item.sam_frame_idx:05d}.png"
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != item.mask.shape:
            raise ValueError(f"Missing or mismatched saved DINO mask: {path}")
        if np.any((mask > 0) & (item.mask == 0)):
            raise ValueError(f"Saved DINO mask expands the original SAM mask: {path}")
        masks[item.camera_id] = mask
    return masks


def _continuous_evidence(session, coarse_path, indices, observations, gaussians, masks,
                         *, raw=None, gated=None, require_full_query=True, source_model=None):
    """Reuse rendered masses; old results need one explicit migration, without SAM/DINO.

    A legacy run can save supplemental masses before full-scene Query evidence is
    available. The full_query flag prevents consuming that partial cache as votes.
    """
    indices = np.asarray(indices, dtype=np.int64)
    source = _original_ply_path(session.ctx)
    binding = continuous_voting.completion_binding(
        source, coarse_path, indices, observations, masks, _dino_gate_cache_signature(session.config))
    path = session.output_dir / continuous_voting.EVIDENCE_FILENAME
    cached = continuous_voting.load_cache(path, binding)
    queries = [i for i, item in enumerate(observations) if item.camera_spec.source == "query"]
    if len(queries) != 1:
        raise ValueError("Continuous voting requires exactly one full-scene Query")
    query_column = queries[0]
    query = observations[query_column]
    full_query = False
    if cached is not None:
        evidence = cached["evidence"]
        full_query = bool(cached["full_query"].item())
        if evidence.shape != (len(indices), len(observations), 3):
            raise ValueError("Continuous cache shape does not match coarse rows and views")
        if full_query or not require_full_query:
            return evidence
    else:
        raw, gated = raw or {}, gated or {}
        evidence = np.zeros((len(indices), len(observations), 3), dtype=np.float32)
        for column, item in enumerate(observations):
            if column == query_column:
                continue
            if item.vote_mode not in {"rendered_full", "rendered_positive_only"}:
                raise ValueError("Continuous voting requires saved rendered completion modes")
            values = raw.get(item.camera_id)
            if values is None:
                values = mask_render_evidence(gaussians, item.camera_spec, item.mask).detach().cpu().numpy()
            evidence[:, column, :2] = values
            foreground = gated.get(item.camera_id)
            if foreground is None and item.camera_id in masks:
                foreground = mask_render_evidence(
                    gaussians, item.camera_spec, masks[item.camera_id])[:, 0].detach().cpu().numpy()
            evidence[:, column, 2] = values[:, 0] if foreground is None else foreground
    query_path = session.output_dir / "query" / continuous_voting.QUERY_EVIDENCE_FILENAME
    query_binding = continuous_voting.query_binding(source, indices, query)
    query_cache = continuous_voting.load_cache(query_path, query_binding)
    if query_cache is None and require_full_query:
        with _source_model_scope(session.ctx, source_model) as full:
            rows = torch.from_numpy(indices).to(full.model.get_xyz.device)
            if rows.numel() and int(rows.max()) >= len(full.model.get_xyz):
                raise ValueError("Coarse source rows are outside the original scene")
            if not torch.allclose(full.model.get_xyz[rows], gaussians.get_xyz):
                raise ValueError("Coarse geometry no longer matches the original source rows")
            values = mask_render_evidence(full.model, query.camera_spec, query.mask)[rows].detach().cpu().numpy()
        continuous_voting.save_cache(query_path, query_binding, evidence=values)
        query_cache = {"evidence": values}
    if query_cache is not None:
        values = query_cache["evidence"]
        if values.shape != (len(indices), 2):
            raise ValueError("Full-scene Query evidence does not match coarse rows")
        evidence[:, query_column, :2] = values
        evidence[:, query_column, 2] = values[:, 0]
        full_query = True
    continuous_voting.save_cache(path, binding, evidence=evidence, full_query=full_query)
    return evidence


def _continuous_selection(evidence, observations, veto, threshold):
    return continuous_voting.aggregate(
        evidence, [item.vote_mode != "rendered_positive_only" for item in observations],
        veto, threshold,
    )


def _select_result_indices(votes, gaussians, observations, planning_target, config, *,
                           apply_connectivity, trusted_support=None, voting_indices=None):
    """选择两个独立阶段之一；关闭连通时不检查核心票数或方向条件。"""
    if apply_connectivity:
        indices, diagnostics = _select_connected_vote_indices(
            votes, gaussians.get_xyz, gaussians.get_scaling, observations,
            planning_target, config, trusted_support, voting_indices=voting_indices,
        )
        diagnostics['applied'] = True
        return indices, diagnostics
    indices = voting_indices
    if indices is None:
        indices = _select_vote_indices(votes, config.voting_threshold)
    if indices.numel() == 0:
        raise ValueError("Multi-view voting selected no Gaussian candidates")
    return indices, dict(strategy='connectivity_not_applied', applied=False,
                         accepted_views=len(observations), voting_candidates=int(indices.numel()),
                         retained_gaussians=int(indices.numel()))


def _update_cached_selection(state, next_config, *, apply_connectivity, action):
    """共用缓存读取和结果持久化，两个按钮分别决定本次执行的阶段。"""
    next_config.validate()
    params = _load_result_params(state)
    votes, source_global_indices = _load_vote_cache(state)
    gaussians = _load_gaussians(state.session.ctx, state.vote_source_path)
    if len(gaussians.get_xyz) != votes.shape[0]:
        del gaussians
        _release_cuda()
        raise ValueError("Vote cache no longer matches the coarse 3DGS model")
    continuous = None
    voting_indices = _select_vote_indices(torch.from_numpy(votes), next_config.voting_threshold)
    try:
        if next_config.voting_method == "continuous":
            from seg_utils.result_diagnostics import saved_filter_removed, load_selection
            # Validate persisted source identity before migrating an old evidence cache.
            _, identities = load_selection(state.session.output_dir)
            if not np.array_equal(identities["coarse_indices"], source_global_indices):
                raise ValueError("Continuous evidence source identities do not match the coarse pool")
            masks = _saved_dino_masks(state.session, state.observations)
            evidence = _continuous_evidence(
                state.session, state.vote_source_path, source_global_indices,
                state.observations, gaussians, masks,
            )
            removed = saved_filter_removed(state.session.output_dir, source_global_indices,
                                           next_config.use_full_scene_background_veto)
            continuous = _continuous_selection(evidence, state.observations, removed, next_config.voting_threshold)
            voting_indices = torch.from_numpy(continuous.indices)
            del evidence
        fine_indices, geometric_filter = _select_result_indices(
            torch.from_numpy(votes).to(gaussians.get_xyz.device), gaussians,
            state.observations, np.asarray(state.planning_target, dtype=np.float32), next_config,
            apply_connectivity=apply_connectivity, trusted_support=state.session.object_support,
            voting_indices=voting_indices.to(gaussians.get_xyz.device),
        )
    except Exception:
        del gaussians
        _release_cuda()
        raise
    from seg_utils.result_diagnostics import save_selection, stage_decisions, saved_filter_removed
    stages = None
    # Older caches may lack explicit veto identities; do not label their unknown
    # rows as either vetoed or merely unseen.
    if (not next_config.use_full_scene_background_veto
            or (state.session.output_dir / 'background_evidence/votes.npz').exists()):
        removed = saved_filter_removed(state.session.output_dir, source_global_indices,
                                       next_config.use_full_scene_background_veto)
        stages = stage_decisions(
            votes, voting_indices, removed,
            connectivity_applied=apply_connectivity,
            has_evidence=None if continuous is None else continuous.has_evidence,
        )
        if continuous is not None:
            stages.update(continuous_score=continuous.score,
                          positive_mass=continuous.positive_mass, negative_mass=continuous.negative_mass)
    save_selection(state.session.output_dir, _original_ply_path(state.session.ctx),
                   source_global_indices, source_global_indices[fine_indices.detach().cpu().numpy()], stages=stages)
    save_gs(gaussians, fine_indices, str(state.baseline_path))
    del gaussians
    _release_cuda()

    segment_path = state.session.output_dir / SEGMENT_FILENAME
    shutil.copy2(state.baseline_path, segment_path)

    background_path = None
    if next_config.save_background:
        original_gaussians = _load_gaussians(state.session.ctx)
        selected_rows = fine_indices.detach().cpu().numpy()
        global_indices = torch.from_numpy(source_global_indices[selected_rows])
        if global_indices.numel() and (
            int(global_indices.min()) < 0
            or int(global_indices.max()) >= len(original_gaussians.get_xyz)
        ):
            del original_gaussians
            _release_cuda()
            raise ValueError("Vote cache contains out-of-range original indices")
        background_path = state.session.output_dir / BACKGROUND_FILENAME
        save_background_gs(
            original_gaussians,
            global_indices,
            str(background_path),
        )
        del original_gaussians, global_indices
        _release_cuda()

    params["config"] = asdict(next_config)
    params["view_completion"]["voting_threshold"] = (
        next_config.voting_threshold
    )
    params["view_completion"]["voting_method"] = next_config.voting_method
    params["view_completion"]["query_vote_mode"] = (
        "rendered_full_scene" if next_config.use_rendered_query_votes or next_config.voting_method == "continuous"
        else "query_anchor")
    params["view_completion"]["geometric_filter"] = geometric_filter
    params["post_processing"]["boundary_compression"] = {
        "applied": False,
        "reason": "Reset by " + action,
    }
    params["post_processing"]["last_interactive_action"] = action
    params["final_gaussians"] = int(fine_indices.numel())
    params["current_stage"] = "fine"
    _save_result_params(state, params)
    state.session.config = next_config
    return {
        "seg_path": str(segment_path),
        "fine_path": str(state.baseline_path),
        "background_path": str(background_path) if background_path else None,
        "preview_images": [],
        "final_gaussians": int(fine_indices.numel()),
        "total_candidates": int(votes.shape[0]),
        "voting_threshold": next_config.voting_threshold,
        "voting_method": next_config.voting_method,
        "geometric_filter": geometric_filter,
        "params": params,
        "current_stage": "fine",
    }


def apply_arbitrary_boundary_refinement(
    state: ArbitraryPostprocessState,
    min_compression: float,
    tolerance_ratio: float,
) -> dict[str, Any]:
    """Apply or update ABR idempotently from the current vote baseline."""
    next_config = replace(
        state.session.config,
        abr_min_compression=float(min_compression),
        abr_tolerance_ratio=float(tolerance_ratio),
    )
    next_config.validate()
    previous_config = state.session.config
    state.session.config = next_config
    try:
        boundary_info = _apply_boundary_refinement(
            state.session,
            state.baseline_path,
            list(state.observations),
        )
        segment_path = state.session.output_dir / SEGMENT_FILENAME
    except Exception:
        state.session.config = previous_config
        raise

    params = _load_result_params(state)
    params["config"] = asdict(next_config)
    params["post_processing"]["boundary_compression"] = boundary_info
    params["post_processing"]["last_interactive_action"] = "apply_abr"
    params["final_gaussians"] = boundary_info["original_points"]
    params["current_stage"] = "compression"
    _save_result_params(state, params)
    return {
        "seg_path": str(segment_path),
        "compression_path": str(
            state.session.output_dir / COMPRESSION_FILENAME
        ),
        "preview_images": [],
        "final_gaussians": boundary_info["original_points"],
        "boundary_compression": boundary_info,
        "params": params,
        "current_stage": "compression",
    }


def remove_arbitrary_boundary_refinement(
    state: ArbitraryPostprocessState,
) -> dict[str, Any]:
    """Restore the latest uncompressed voting baseline as segment.ply."""
    if not state.baseline_path.is_file():
        raise FileNotFoundError(
            f"Uncompressed segmentation baseline is missing: {state.baseline_path}"
        )
    segment_path = state.session.output_dir / SEGMENT_FILENAME
    shutil.copy2(state.baseline_path, segment_path)
    params = _load_result_params(state)
    params["config"] = asdict(state.session.config)
    params["post_processing"]["boundary_compression"] = {
        "applied": False,
        "reason": "Removed interactively",
    }
    params["post_processing"]["last_interactive_action"] = "remove_abr"
    params["current_stage"] = (
        "fine" if state.supports_voting_update else "coarse"
    )
    _save_result_params(state, params)
    return {
        "seg_path": str(segment_path),
        "preview_images": [],
        "final_gaussians": int(params["final_gaussians"]),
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
    prepared_preview=None,
    dino_provider=None,
    source_model: BorrowedGaussianModel | None = None,
) -> dict[str, Any]:
    """Run query lifting and adaptive completion without training cameras."""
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
            ("frame_quality.predicted_iou",)
            if require_sam_quality
            else ()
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
    virtual_specs = list(view_plan.cameras)
    (output_path / "view_plan.json").write_text(
        json.dumps(view_plan.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for camera in virtual_specs:
        registry.add(camera)
    registry.save(output_path / CAMERAS_FILENAME)

    segment_path = output_path / SEGMENT_FILENAME
    fine_path = None
    completion_info: dict[str, Any]
    observed_specs = [query_camera]
    votes_path: Optional[Path] = None
    stage_selections = None

    if virtual_specs:
        with GaussianModelScope(ctx.sh_degree, initial["coarse_path"]) as coarse:
            completion_dir = _create_stage_directory(output_path, "completion")
            observed_specs, observed_cameras, observations, skipped_masks, sam_quality_by_frame = _run_completion(
                session, initial, virtual_specs, completion_dir, full_ring, coarse.model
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
            (completion_dir / "mask_quality.json").write_text(
                json.dumps(quality_records, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            rejected_quality_frames = [
                record["sam_frame_idx"]
                for record in quality_records
                if not record["accepted"]
            ]

            background_info = None
            background_veto = None
            evidence_profile = COARSE_EVIDENCE_PROFILE
            if config.use_full_scene_background_veto:
                background_veto, background_info = _run_building_background_evidence(
                    session, initial, virtual_specs, view_plan.target, full_ring, require_sam_quality,
                    source_model=source_model,
                )
                evidence_profile = BUILDING_EVIDENCE_PROFILE

            dino_masks, dino_info = _prepare_dino_positive_masks(
                session, initial, observations, completion_dir,
            )
            raw_evidence, gated_evidence = {}, {}
            # Supplementary masks and visibility votes describe the same coarse model.
            vote_matrix = _project_gaussian_votes(
                coarse.model.get_xyz, observations, gaussians=coarse.model,
                evidence_collector=raw_evidence,
            )
            if config.use_rendered_query_votes:
                query_column = next(
                    index for index, item in enumerate(observations)
                    if item.camera_id == query_camera.camera_id
                )
                vote_matrix[:, query_column] = initial["query_votes"].to(vote_matrix.device)
            if config.use_full_scene_background_veto:
                # Unknown rows stay excluded at every cached voting threshold.
                vote_matrix[background_veto.to(vote_matrix.device)] = -1
            dino_downgrades = _limit_dino_positive_votes(
                vote_matrix, observations, coarse.model, dino_masks, dino_info,
                evidence_collector=gated_evidence,
            )
            if config.use_dino_local_positive_gate:
                dino_directory = completion_dir / "dino_local_positive"
                np.savez_compressed(dino_directory / 'downgraded_votes.npz', **dino_downgrades,
                                    camera_ids=np.asarray([item.camera_id for item in observations]),
                                    source_global_indices=initial['coarse_indices'].cpu().numpy())
                (dino_directory / "quality.json").write_text(
                    json.dumps(dino_info, indent=2, ensure_ascii=False), encoding="utf-8",
                )
                by_camera = {item["camera_id"]: item for item in dino_info["views"]}
                for record in quality_records:
                    record["dino_local_foreground"] = by_camera.get(
                        record["camera_id"], {"status": "not_filtered"},
                    )
                (completion_dir / "mask_quality.json").write_text(
                    json.dumps(quality_records, indent=2, ensure_ascii=False), encoding="utf-8",
                )
            evidence = _continuous_evidence(
                session, initial["coarse_path"], initial["coarse_indices"].cpu().numpy(),
                observations, coarse.model, dino_masks, raw=raw_evidence, gated=gated_evidence,
                require_full_query=config.voting_method == "continuous",
                source_model=source_model,
            )
            del raw_evidence, gated_evidence
            filter_removed = (background_veto.cpu().numpy() if background_veto is not None
                              else np.zeros(len(initial["coarse_indices"]), dtype=bool))
            continuous = None
            voting_indices = _select_vote_indices(vote_matrix, config.voting_threshold)
            if config.voting_method == "continuous":
                continuous = _continuous_selection(evidence, observations, filter_removed, config.voting_threshold)
                voting_indices = torch.from_numpy(continuous.indices).to(vote_matrix.device)
            del evidence
            fine_indices, geometric_filter = _select_result_indices(
                vote_matrix, coarse.model, observations, view_plan.target, config,
                apply_connectivity=config.use_3d_connectivity, trusted_support=initial["support"],
                voting_indices=voting_indices,
            )
            votes_path = output_path / VOTES_FILENAME
            _save_vote_cache(
                votes_path,
                vote_matrix,
                initial["coarse_indices"],
                observations,
                render_domain="coarse",
                evidence_profile=evidence_profile,
                dino_gate_signature=_dino_gate_cache_signature(config),
                use_rendered_query_votes=config.use_rendered_query_votes,
            )
            fine_path = output_path / FINE_FILENAME
            save_gs(coarse.model, fine_indices, str(fine_path))
            shutil.copy2(fine_path, segment_path)
            global_indices = initial["coarse_indices"][fine_indices]
            final_count = int(fine_indices.numel())
            from seg_utils.result_diagnostics import stage_decisions
            stage_selections = stage_decisions(
                vote_matrix, voting_indices,
                filter_removed, connectivity_applied=config.use_3d_connectivity,
                has_evidence=None if continuous is None else continuous.has_evidence,
            )
            if continuous is not None:
                stage_selections.update(continuous_score=continuous.score,
                                        positive_mass=continuous.positive_mass,
                                        negative_mass=continuous.negative_mass)
            del vote_matrix
        completion_info = {
            "strategy": view_plan.strategy,
            "requested_strategy": config.completion_strategy,
            "fallback_reason": view_plan.fallback_reason,
            "render_domain": "coarse",
            "sam_branches": 2 if full_ring else 1,
            "requested_virtual_views": len(virtual_specs),
            "rendered_views": len(observed_specs),
            "valid_masks": len(observations),
            "positive_only_masks": sum(item.vote_mode == "rendered_positive_only" for item in observations),
            "vote_model": evidence_profile,
            "voting_method": config.voting_method,
            "continuous_evidence_cache": continuous_voting.EVIDENCE_FILENAME,
            "query_vote_mode": "rendered_full_scene" if (config.use_rendered_query_votes or config.voting_method == "continuous") else "query_anchor",
            "background_evidence": background_info,
            "dino_local_positive_gate": dino_info,
            "skipped_mask_indices": skipped_masks,
            "quality_rejected_mask_indices": rejected_quality_frames,
            "voting_threshold": config.voting_threshold,
            "geometric_filter": geometric_filter,
            "vote_cache": VOTES_FILENAME,
            "view_plan": view_plan.to_dict(),
            "output": FINE_FILENAME,
        }
        current_stage = "fine"
    else:
        shutil.copy2(initial["coarse_path"], segment_path)
        global_indices = initial["coarse_indices"]
        final_count = int(global_indices.numel())
        completion_info = {
            "strategy": "query_only",
            "requested_virtual_views": 0,
            "rendered_views": 1,
            "valid_masks": 1,
            "skipped_mask_indices": [],
            "quality_rejected_mask_indices": [],
            "voting_threshold": None,
            "geometric_filter": {
                "strategy": "disabled_for_query_only",
            },
            "vote_cache": None,
            "view_plan": view_plan.to_dict(),
            "output": None,
        }
        current_stage = "coarse"

    boundary_info: dict[str, Any] = {
        "applied": False,
        "reason": "Available through the interactive Apply / update ABR action",
    }

    if config.auto_boundary_refinement:
        boundary_info = _apply_boundary_refinement(
            session, fine_path or initial["coarse_path"],
            observations if virtual_specs else [initial["query_observation"]],
        )
        current_stage = "compression"

    postprocess_state = ArbitraryPostprocessState(
        session=session,
        observations=tuple(
            observations
            if virtual_specs
            else [initial["query_observation"]]
        ),
        vote_source_path=initial["coarse_path"],
        baseline_path=fine_path or initial["coarse_path"],
        planning_target=tuple(float(value) for value in view_plan.target),
        votes_path=votes_path,
    )
    if virtual_specs:
        observed_cameras.clear()
        observations.clear()
    _release_cuda()

    background_path = None
    if config.save_background:
        background_path = output_path / BACKGROUND_FILENAME
        with _source_model_scope(ctx, source_model) as source:
            save_background_gs(source.model, global_indices, str(background_path))

    previews = _render_final_previews(
        session, segment_path, observed_specs
    )
    from seg_utils.result_diagnostics import save_selection
    save_selection(output_path, _original_ply_path(ctx), initial['coarse_indices'], global_indices,
                   stages=stage_selections)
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
        "planning_preview": prepared_preview.snapshot() if prepared_preview is not None else None,
        "object_support": initial["support"].to_dict(),
        "query_ray_profile": initial["ray_profile"].to_dict(),
        "initial_segmentation": {
            "foreground_gaussians": int(
                initial["coarse_indices"].numel()
            ),
            "support_seed_gaussians": initial["support_seed_count"],
            "output": COARSE_FILENAME,
        },
        "view_completion": completion_info,
        "post_processing": {
            "boundary_compression": boundary_info,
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
        "background_path": (
            str(background_path) if background_path else None
        ),
        "preview_images": previews,
        "object_support": initial["support"],
        "camera_registry": registry,
        "postprocess_state": postprocess_state,
        "params": params,
        "current_stage": current_stage,
    }

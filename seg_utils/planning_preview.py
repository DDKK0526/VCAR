"""Frozen-Query planning snapshots for explicit, reproducible spatial ablations.

Call prepare_planning_preview only on an explicit UI action. Spatial edits reuse
CPU contribution evidence; execution consumes the validated plan verbatim. No
Viser geometry or browser screenshot is accepted as segmentation evidence.
"""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from seg_utils.camera_registry import CameraRegistry
from seg_utils.query_support import QUERY_SUPPORT_EVIDENCE_VERSION, QuerySupportEvidence
from seg_utils.session import SegmentationSession
from seg_utils.view_planner import (
    generate_adaptive_completion_views,
    generate_building_completion_views,
)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def query_evidence_identity(ctx: Any, camera: Any, query: Any, config: Any) -> dict[str, Any]:
    """Bind only inputs that change SAM, lifting, or rendered Query evidence."""
    path = Path(ctx.ply_path).resolve()
    stat = path.stat()
    return {
        "support_evidence_version": QUERY_SUPPORT_EVIDENCE_VERSION,
        "ply_path": str(path),
        "ply_size": stat.st_size,
        "ply_mtime_ns": stat.st_mtime_ns,
        "camera": camera.to_dict(),
        "query": asdict(query),
        "background_rgb": ctx.background.detach().cpu().tolist(),
        "api_url": config.api_url,
        "empty_mask_threshold": config.empty_mask_threshold,
        "full_scene_query_evidence": True,
    }


def build_view_plan(initial: dict[str, Any], camera: Any, config: Any) -> Any:
    args = dict(
        support=initial["support"],
        ray_profile=initial["ray_profile"],
        query_camera=camera,
        coarse_xyz=initial["coarse_xyz"],
        planning_config=config,
    )
    if config.completion_strategy == "full_ring":
        return generate_building_completion_views(
            **args,
            model_up_axis=config.model_up_axis,
        )
    return generate_adaptive_completion_views(
        **args, total_sam_frames=config.completion_views
    )


def recompute_support(initial: dict[str, Any], camera: Any, config: Any) -> dict[str, Any]:
    """Recompute support from the same coarse rows and saved center projection."""
    evidence = initial["support_evidence"]
    if (
        not isinstance(evidence, QuerySupportEvidence)
        or evidence.version != QUERY_SUPPORT_EVIDENCE_VERSION
    ):
        raise ValueError("Unsupported Query evidence; rebuild the preview")
    evidence.require_alignment(initial["coarse_indices"], initial["coarse_xyz"])
    profile, support, support_xyz = evidence.estimate(
        camera,
        initial["query_observation"].mask,
        maximum_hypotheses=config.depth_hypotheses,
        depth_mask_weight=config.depth_mask_weight,
        radius_percentile=config.support_radius_percentile,
    )
    return dict(
        initial,
        support=support,
        ray_profile=profile,
        support_xyz=support_xyz,
        support_seed_count=len(support.gaussian_indices),
    )


@dataclass(frozen=True)
class PlanningPreview:
    evidence_identity: dict
    config: Any
    camera: Any
    query: Any
    initial: dict
    plan: Any
    directory: Path
    snapshot_path: Path
    plan_digest: str

    def require_match(self, ctx: Any, camera: Any, query: Any, config: Any) -> None:
        if self.config != config or self.evidence_identity != query_evidence_identity(
            ctx, camera, query, config
        ):
            raise ValueError(
                "Planning preview is stale. Retry segmentation or refresh the spatial preview."
            )
        if self.plan_digest != _digest(self.plan_record()):
            raise ValueError(
                "Planning preview geometry changed. Retry segmentation or refresh the spatial preview."
            )

    def plan_record(self) -> dict[str, Any]:
        return {
            "view_plan": self.plan.to_dict(),
            "cameras": [
                self.camera.to_dict(),
                *[c.to_dict() for c in self.plan.cameras],
            ],
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "version": 2,
            "evidence": self.evidence_identity,
            "config": asdict(self.config),
            "support": self.initial["support"].to_dict(),
            "ray_profile": self.initial["ray_profile"].to_dict(),
            "plan_digest": self.plan_digest,
            **self.plan_record(),
        }


def can_reuse_query_evidence(
    previous: PlanningPreview | None,
    identity: dict[str, Any],
    prepared_mask: Any = None,
) -> bool:
    if previous is None or previous.evidence_identity != identity:
        return False
    if "support_evidence" in previous.initial:
        evidence = previous.initial.get("support_evidence")
        if (
            not isinstance(evidence, QuerySupportEvidence)
            or evidence.version != QUERY_SUPPORT_EVIDENCE_VERSION
        ):
            return False
    if prepared_mask is not None:
        return np.array_equal(
            previous.initial["query_observation"].mask > 0,
            prepared_mask.mask > 0,
        )
    return True


def prepare_planning_preview(
    ctx: Any,
    camera: Any,
    query: Any,
    config: Any,
    directory: str | Path,
    *,
    query_rgb: np.ndarray | None = None,
    previous: PlanningPreview | None = None,
    prepared_mask: Any = None,
    source_model: Any = None,
) -> PlanningPreview:
    from seg_utils.arbitrary_pipeline import run_query_segmentation
    from seg_utils.general_utils import validate_sam_service

    query.validate()
    config.validate()
    identity = query_evidence_identity(ctx, camera, query, config)
    directory = Path(directory)
    if prepared_mask is not None:
        prepared_mask.require_match(camera, query, query_rgb, config.api_url)
    if can_reuse_query_evidence(previous, identity, prepared_mask):
        directory.mkdir(parents=True, exist_ok=False)
        initial = recompute_support(previous.initial, camera, config)
        evidence_directory = previous.directory
    else:
        validate_sam_service(config.api_url)
        directory.mkdir(parents=True, exist_ok=False)
        session = SegmentationSession(
            ctx, query, CameraRegistry([camera]), directory, config
        )
        arguments: dict[str, Any] = dict(query_rgb=query_rgb, retain_evidence=True)
        if prepared_mask is not None:
            arguments["prepared_mask"] = prepared_mask
        if source_model is not None:
            arguments["source_model"] = source_model
        initial = run_query_segmentation(session, **arguments)
        evidence_directory = directory
        evidence = initial["support_evidence"]
        np.savez(
            directory / "query_evidence.npz",
            **evidence.to_arrays(),
            mask=initial["query_observation"].mask,
            coarse_indices=initial["coarse_indices"].numpy(),
        )
    plan = build_view_plan(initial, camera, config)
    snapshot_path = directory / f"{directory.name}-plan.json"
    np.savez_compressed(directory / "support_points.npz", xyz=initial["support_xyz"])
    (directory / "evidence.json").write_text(
        json.dumps({"directory": os.path.relpath(evidence_directory, directory)}),
        encoding="utf-8",
    )
    record = {
        "view_plan": plan.to_dict(),
        "cameras": [camera.to_dict(), *[c.to_dict() for c in plan.cameras]],
    }
    preview = PlanningPreview(
        identity,
        config,
        camera,
        query,
        initial,
        plan,
        evidence_directory,
        snapshot_path,
        _digest(record),
    )
    snapshot_path.write_text(
        json.dumps(preview.snapshot(), indent=2), encoding="utf-8"
    )
    return preview


def archive_preview(preview: PlanningPreview, directory: str | Path) -> PlanningPreview:
    """Copy a confirmed preview into a new experiment directory without rerunning SAM."""
    directory = Path(directory)
    shutil.copytree(
        preview.directory,
        directory,
        ignore=shutil.ignore_patterns(
            "*-plan.json", "baseline.json", "evidence.json"
        ),
    )
    initial = dict(preview.initial)
    initial["coarse_path"] = directory / Path(initial["coarse_path"]).relative_to(
        preview.directory
    )
    initial["mask_folder"] = directory / Path(initial["mask_folder"]).relative_to(
        preview.directory
    )
    mapping_path = directory / "query/frame_mapping.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    mapping["mask_folder"] = str(initial["mask_folder"])
    mapping_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    snapshot_path = directory / "confirmed-plan.json"
    archived = replace(
        preview,
        directory=directory,
        snapshot_path=snapshot_path,
        initial=initial,
    )
    snapshot_path.write_text(
        json.dumps(archived.snapshot(), indent=2), encoding="utf-8"
    )
    np.savez_compressed(directory / "support_points.npz", xyz=initial["support_xyz"])
    (directory / "evidence.json").write_text(
        json.dumps({"directory": "."}), encoding="utf-8"
    )
    return archived


def copy_preview_query(preview: PlanningPreview, output_path: str | Path) -> dict[str, Any]:
    """Make execution output self-contained without rerunning Query SAM or planning."""
    output_path = Path(output_path)
    initial = dict(preview.initial)
    query_dir = output_path / "query"
    shutil.copytree(preview.directory / "query", query_dir)
    mask_folder = query_dir / "cached_masks"
    source_masks = Path(initial["mask_folder"])
    if source_masks.resolve() != (preview.directory / "query/cached_masks").resolve():
        shutil.copytree(source_masks, mask_folder)
    initial["mask_folder"] = mask_folder
    coarse_path = output_path / "coarse.ply"
    shutil.copy2(initial["coarse_path"], coarse_path)
    initial["coarse_path"] = coarse_path
    if "support_xyz" in initial:
        np.savez_compressed(query_dir / "support_points.npz", xyz=initial["support_xyz"])
    for name, value in (
        ("object_support.json", initial["support"].to_dict()),
        ("ray_depth_profile.json", initial["ray_profile"].to_dict()),
    ):
        (query_dir / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    mapping_path = query_dir / "frame_mapping.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    mapping["mask_folder"] = str(mask_folder)
    mapping_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    (output_path / "planning_preview.json").write_text(
        json.dumps(preview.snapshot(), indent=2), encoding="utf-8"
    )
    return initial

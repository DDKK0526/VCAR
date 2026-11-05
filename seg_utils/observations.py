"""Explicit camera-bound observations for arbitrary-view segmentation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Optional


OBSERVATION_MANIFEST_VERSION = 1


@dataclass(frozen=True)
class ObservationRecord:
    """Persisted identity binding between one SAM frame and one camera."""

    sam_frame_idx: int
    camera_id: str
    camera_source: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.sam_frame_idx, bool)
            or not isinstance(self.sam_frame_idx, int)
            or self.sam_frame_idx < 0
        ):
            raise ValueError("sam_frame_idx must be a non-negative integer")
        if not self.camera_id:
            raise ValueError("camera_id cannot be empty")
        if not self.camera_source:
            raise ValueError("camera_source cannot be empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sam_frame_idx": self.sam_frame_idx,
            "camera_id": self.camera_id,
            "camera_source": self.camera_source,
        }


@dataclass(frozen=True)
class ObservationManifest:
    """Versioned observation identities for one segmentation stage."""

    stage: str
    records: tuple[ObservationRecord, ...]
    mask_folder: Optional[str] = None
    version: int = OBSERVATION_MANIFEST_VERSION

    def __post_init__(self) -> None:
        if self.version != OBSERVATION_MANIFEST_VERSION:
            raise ValueError(
                f"Unsupported observation manifest version: {self.version}"
            )
        if not self.stage:
            raise ValueError("observation manifest stage cannot be empty")
        frame_indices = [record.sam_frame_idx for record in self.records]
        camera_ids = [record.camera_id for record in self.records]
        if len(frame_indices) != len(set(frame_indices)):
            raise ValueError("observation manifest contains duplicate SAM frames")
        if len(camera_ids) != len(set(camera_ids)):
            raise ValueError("observation manifest contains duplicate camera_id values")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "stage": self.stage,
            "mask_folder": self.mask_folder,
            "frames": [record.to_dict() for record in self.records],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ObservationManifest":
        if not isinstance(value, Mapping):
            raise ValueError("observation manifest must be a JSON object")
        raw_records = value.get("frames")
        if not isinstance(raw_records, list):
            raise ValueError("observation manifest frames must be a list")
        records = []
        for index, raw_record in enumerate(raw_records):
            if not isinstance(raw_record, Mapping):
                raise ValueError(
                    f"observation manifest frame {index} must be an object"
                )
            sam_frame_idx = raw_record.get("sam_frame_idx")
            if isinstance(sam_frame_idx, bool) or not isinstance(sam_frame_idx, int):
                raise ValueError(
                    f"observation manifest frame {index} has invalid sam_frame_idx"
                )
            camera_id = raw_record.get("camera_id")
            camera_source = raw_record.get("camera_source")
            if not isinstance(camera_id, str) or not isinstance(camera_source, str):
                raise ValueError(
                    f"observation manifest frame {index} has invalid camera identity"
                )
            records.append(
                ObservationRecord(
                    sam_frame_idx=sam_frame_idx,
                    camera_id=camera_id,
                    camera_source=camera_source,
                )
            )
        mask_folder = value.get("mask_folder")
        if mask_folder is not None and not isinstance(mask_folder, str):
            raise ValueError("observation manifest mask_folder must be a string")
        version = value.get("version")
        stage = value.get("stage")
        if isinstance(version, bool) or not isinstance(version, int):
            raise ValueError("observation manifest version must be an integer")
        if not isinstance(stage, str):
            raise ValueError("observation manifest stage must be a string")
        return cls(
            stage=stage,
            records=tuple(records),
            mask_folder=mask_folder,
            version=version,
        )


@dataclass(frozen=True)
class Observation:
    """A mask bound to its camera by stable identity, never list position."""

    record: ObservationRecord
    camera_spec: Any
    render_camera: Any
    mask: Any
    # Legacy center votes must never be promoted to rendered visibility evidence.
    vote_mode: str = "legacy_center"

    def __post_init__(self) -> None:
        if self.vote_mode not in {"legacy_center", "query_anchor", "rendered_full", "rendered_positive_only"}:
            raise ValueError(f"Unknown observation vote mode: {self.vote_mode}")
        if getattr(self.camera_spec, "camera_id", None) != self.record.camera_id:
            raise ValueError("Observation CameraSpec does not match camera_id")
        if getattr(self.camera_spec, "source", None) != self.record.camera_source:
            raise ValueError("Observation CameraSpec source does not match mapping")
        if getattr(self.render_camera, "camera_id", None) != self.record.camera_id:
            raise ValueError("Observation render camera does not match camera_id")
        if getattr(self.mask, "ndim", None) != 2:
            raise ValueError("Observation mask must be a two-dimensional array")

    @property
    def camera_id(self) -> str:
        return self.record.camera_id

    @property
    def sam_frame_idx(self) -> int:
        return self.record.sam_frame_idx


def save_observation_manifest(
    path: str | Path,
    stage: str,
    camera_specs: list[Any],
    mask_folder: Optional[str | Path] = None,
) -> ObservationManifest:
    """Write the authoritative SAM-frame-to-camera identity mapping."""
    manifest = ObservationManifest(
        stage=stage,
        records=tuple(
            ObservationRecord(
                sam_frame_idx=index,
                camera_id=camera.camera_id,
                camera_source=camera.source,
            )
            for index, camera in enumerate(camera_specs)
        ),
        mask_folder=str(mask_folder) if mask_folder is not None else None,
    )
    output_path = Path(path)
    output_path.write_text(
        json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def load_observation_manifest(path: str | Path) -> ObservationManifest:
    """Load and validate a persisted observation identity mapping."""
    input_path = Path(path)
    try:
        value = json.loads(input_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid observation manifest JSON: {input_path}: {error}"
        ) from error
    return ObservationManifest.from_dict(value)


def bind_observations(
    manifest: ObservationManifest,
    masks_by_frame: Mapping[int, Any],
    camera_registry: Any,
    render_cameras_by_id: Mapping[str, Any],
    mask_is_usable: Callable[[Any], bool],
) -> tuple[list[Observation], list[int]]:
    """Bind masks through manifest camera IDs and return skipped SAM frames."""
    manifest_frame_indices = {record.sam_frame_idx for record in manifest.records}
    unexpected_mask_indices = set(masks_by_frame) - manifest_frame_indices
    if unexpected_mask_indices:
        raise ValueError(
            "SAM masks contain frames absent from the observation manifest: "
            f"{sorted(unexpected_mask_indices)}"
        )

    observations = []
    skipped_frame_indices = []
    for record in sorted(manifest.records, key=lambda item: item.sam_frame_idx):
        camera_spec = camera_registry.get(record.camera_id)
        try:
            render_camera = render_cameras_by_id[record.camera_id]
        except KeyError as error:
            raise ValueError(
                "Observation mapping refers to a camera that was not rendered: "
                f"{record.camera_id}"
            ) from error
        mask = masks_by_frame.get(record.sam_frame_idx)
        if mask is None or not mask_is_usable(mask):
            skipped_frame_indices.append(record.sam_frame_idx)
            continue
        observations.append(
            Observation(
                record=record,
                camera_spec=camera_spec,
                render_camera=render_camera,
                mask=mask,
            )
        )
    return observations, skipped_frame_indices

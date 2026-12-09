"""Three-zone continuous contribution voting and verifiable evidence caches.

Usage:
    selection = aggregate(evidence, negative_views, threshold=0.70)
    save_cache(path, binding, evidence=evidence, full_query=True)

Evidence is arranged as [candidates, views, 3] where the last axis stores:
  - channel 0: allowed foreground contribution (raw SAM | DINO negative-exempt)
  - channel 1: total visible contribution
  - channel 2: confirmed positive contribution (DINO-retained SAM foreground)

Query contributions are always integrated in the full original scene before
slicing coarse candidate rows. DINO positive withdrawals and high-confidence
negative exemptions both abstain from casting negative votes.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np


EVIDENCE_FILENAME = "continuous_evidence.npz"
QUERY_EVIDENCE_FILENAME = "rendered_evidence.npz"
EPSILON = 1e-8


@dataclass(frozen=True)
class ContinuousSelection:
    """Per-candidate continuous contribution totals and thresholded row indices."""

    indices: np.ndarray
    has_evidence: np.ndarray
    positive_mass: np.ndarray
    negative_mass: np.ndarray
    score: np.ndarray


def aggregate(
    evidence: np.ndarray,
    negative_views: np.ndarray | list[bool],
    veto_or_threshold: np.ndarray | float | None = None,
    threshold: float | None = None,
    *,
    view_weights: np.ndarray | list[float] | None = None,
) -> ContinuousSelection:
    """Accumulate per-view float32 masses in float64 without visibility gating."""
    evidence = np.asarray(evidence)
    negative_views = np.asarray(negative_views, dtype=bool)
    if evidence.ndim != 3 or evidence.shape[2] != 3:
        raise ValueError("Continuous evidence must have shape [candidates, views, 3]")

    if threshold is None:
        if isinstance(veto_or_threshold, (int, float)) and not isinstance(
            veto_or_threshold, bool
        ):
            eff_threshold = float(veto_or_threshold)
            veto = np.zeros(len(evidence), dtype=bool)
        elif veto_or_threshold is None:
            eff_threshold = 0.7
            veto = np.zeros(len(evidence), dtype=bool)
        else:
            raise ValueError("Continuous threshold must be specified")
    else:
        eff_threshold = float(threshold)
        veto = (
            np.zeros(len(evidence), dtype=bool)
            if veto_or_threshold is None
            else np.asarray(veto_or_threshold, dtype=bool)
        )

    if negative_views.shape != (evidence.shape[1],) or veto.shape != (len(evidence),):
        raise ValueError("Continuous evidence metadata is not row/column aligned")
    if not np.isfinite(eff_threshold) or not 0.0 <= eff_threshold <= 1.0:
        raise ValueError("Continuous threshold must be finite and in [0, 1]")
    if not np.isfinite(evidence).all() or (evidence < 0).any():
        raise ValueError("Continuous contributions must be finite and non-negative")

    if view_weights is None:
        weights = np.ones(evidence.shape[1], dtype=np.float64)
    else:
        weights = np.asarray(view_weights, dtype=np.float64)
        if weights.shape != (evidence.shape[1],):
            raise ValueError("Continuous view_weights must match evidence view count")
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Continuous view_weights must be finite and non-negative")

    positive = np.zeros(len(evidence), dtype=np.float64)
    negative = np.zeros(len(evidence), dtype=np.float64)
    for column in range(evidence.shape[1]):
        weight = float(weights[column])
        if weight <= 0.0:
            continue
        allowed_fg, visible, gated_pos = evidence[:, column, :].T
        positive += weight * np.minimum(gated_pos, visible)
        if negative_views[column]:
            negative += weight * np.maximum(visible - allowed_fg, 0.0)

    mass = positive + negative
    valid = mass > EPSILON
    score = np.divide(
        positive, mass, out=np.zeros_like(mass), where=valid
    ).astype(np.float32)
    indices = np.flatnonzero(valid & (score >= eff_threshold) & ~veto)
    return ContinuousSelection(indices, valid, positive, negative, score)


def array_digest(value: Any) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str((array.shape, array.dtype.str)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def file_identity(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return dict(path=str(resolved), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def query_binding(
    source_path: str | Path,
    indices: np.ndarray,
    observation: Any,
) -> dict[str, Any]:
    return dict(
        source=file_identity(source_path),
        indices=array_digest(indices),
        camera=observation.camera_spec.to_dict(),
        mask=array_digest(observation.mask),
        domain="full_scene",
        render_max_size=1024,
    )


def completion_binding(
    source_path: str | Path,
    coarse_path: str | Path,
    indices: np.ndarray,
    observations: list[Any] | tuple[Any, ...],
    masks: dict[str, np.ndarray],
    dino_signature: dict[str, Any],
    exempt_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    exempt_masks = exempt_masks or {}
    obs_records = []
    for item in observations:
        entry = dict(
            camera=item.camera_spec.to_dict(),
            mode=item.vote_mode,
            mask=array_digest(item.mask),
            gated_mask=array_digest(masks.get(item.camera_id, item.mask)),
        )
        if item.camera_id in exempt_masks:
            entry["exempt_mask"] = array_digest(exempt_masks[item.camera_id])
        obs_records.append(entry)
    return dict(
        source=file_identity(source_path),
        coarse=file_identity(coarse_path),
        indices=array_digest(indices),
        dino=dino_signature,
        query_domain="full_scene",
        completion_domain="coarse",
        render_max_size=1024,
        observations=obs_records,
    )


def save_cache(path: str | Path, binding: dict[str, Any], **arrays: Any) -> None:
    """Atomic replacement; the binding travels with the numeric evidence."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".npz", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(
                stream,
                version=1,
                binding=json.dumps(binding, sort_keys=True),
                **arrays,
            )
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_cache(path: str | Path, binding: dict[str, Any]) -> dict[str, np.ndarray] | None:
    """Absent caches can be built; stale or malformed caches fail explicitly."""
    if not Path(path).exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        if (
            data["version"].item() != 1
            or json.loads(data["binding"].item()) != binding
        ):
            raise ValueError(
                "Continuous evidence no longer matches its source, cameras or masks; "
                "rerun segmentation"
            )
        return {
            name: data[name]
            for name in data.files
            if name not in {"version", "binding"}
        }

"""Find additional removal rows after selecting the foreground.

Build views from the Query and accepted completion masks. Pass the original
model, foreground source rows, and eligible coarse source rows to
render_exposure_evidence. Reuse that evidence to select candidate-local rows at
different thresholds. Use those rows only for scene removal. The original
model and the extracted foreground are read-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from seg_utils.camera_types import CameraSpec


MAX_VIEWS = 8
MAX_DIMENSION = 768
MIN_CONTRIBUTION = 1e-4
DEFAULT_FOREGROUND_SHARE = 0.90
DEFAULT_POSITIVE_VIEW_SEPARATION_DEGREES = 30.0
BACKGROUND_VIEW_SEPARATION_DEGREES = 30.0


@dataclass(frozen=True, eq=False)
class OwnershipView:
    camera: CameraSpec
    direction: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True, eq=False)
class ExposureEvidence:
    """Row-aligned statistics for selecting extra removals without rendering."""

    foreground_share: np.ndarray
    gain: np.ndarray
    positive_pair_cosine: np.ndarray
    background_protected: np.ndarray

    def select(
        self,
        min_foreground_share=DEFAULT_FOREGROUND_SHARE,
        min_positive_view_separation_degrees=DEFAULT_POSITIVE_VIEW_SEPARATION_DEGREES,
        *,
        eligible=True,
    ):
        """Return local row indices whose foreground evidence passes the thresholds."""
        max_cosine = np.cos(np.deg2rad(min_positive_view_separation_degrees))
        selected = (eligible & (self.foreground_share >= min_foreground_share)
                    & (self.gain > MIN_CONTRIBUTION) & (self.positive_pair_cosine <= max_cosine)
                    & ~self.background_protected)
        return np.flatnonzero(selected)


class OpacityMaskedModel:
    """Share scene geometry with an independent copy of the activated opacity."""

    def __init__(self, model, hidden_rows):
        self.model = model
        self.opacity = model.get_opacity.detach().clone()
        self.opacity[hidden_rows] = 0

    @property
    def get_opacity(self):
        return self.opacity

    def __getattr__(self, name):
        return getattr(self.model, name)


def _minimum_pair_cosine(active, directions):
    """Measure the widest active view pair per row; infinity marks no pair."""
    minimum_cosine = np.full(len(active), np.inf)
    for first, direction in enumerate(directions):
        for second in range(first):
            cosine = direction @ directions[second]
            both_active = active[:, first] & active[:, second]
            np.fmin(minimum_cosine, cosine, out=minimum_cosine, where=both_active)
    return minimum_cosine


def separated_views(active, directions, min_separation_degrees=DEFAULT_POSITIVE_VIEW_SEPARATION_DEGREES):
    """Check for an active view pair with at least the requested separation."""
    max_cosine = np.cos(np.deg2rad(min_separation_degrees))
    return _minimum_pair_cosine(active, directions) <= max_cosine


def _exposure_evidence(before, after, directions):
    positive = after[..., 0].sum(axis=1, dtype=np.float64)
    negative = after[..., 1].sum(axis=1, dtype=np.float64)
    ratio = positive / np.maximum(positive + negative, 1e-12)
    gain = np.maximum(after[..., 0] - before[..., 0], 0).sum(axis=1, dtype=np.float64)
    positive_pair_cosine = _minimum_pair_cosine(after[..., 0] >= MIN_CONTRIBUTION, directions)
    background_protected = separated_views(
        before[..., 1] >= MIN_CONTRIBUTION, directions, BACKGROUND_VIEW_SEPARATION_DEGREES,
    )
    return ExposureEvidence(ratio, gain, positive_pair_cosine, background_protected)


def exposure_candidates(
    before,
    after,
    directions,
    eligible,
    *,
    min_foreground_share=DEFAULT_FOREGROUND_SHARE,
    min_positive_view_separation_degrees=DEFAULT_POSITIVE_VIEW_SEPARATION_DEGREES,
):
    """Apply the Scheme E rule to aligned per-row contributions."""
    evidence = _exposure_evidence(before, after, directions)
    selected = evidence.select(min_foreground_share, min_positive_view_separation_degrees, eligible=eligible)
    return selected, evidence.gain


def _resize_mask(mask, size):
    return cv2.resize(np.asarray(mask, dtype=np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0


def build_ownership_views(anchor, observations, gated_masks, full_records, target):
    """Keep Query and diverse accepted cameras, preferring full-scene evidence."""
    candidates = []
    full = {
        row["camera_id"]: row for row in full_records
        if row.get("accepted") and row.get("mask_path") is not None
    }
    for observation in (anchor, *observations):
        if observation is not anchor and observation.camera_id == anchor.camera_id:
            continue
        direction = observation.camera_spec.position - target
        length = np.linalg.norm(direction)
        if np.isfinite(length) and length > 0:
            candidates.append((observation, direction / length))

    views = []
    while candidates and len(views) < MAX_VIEWS:
        if views:
            # Prefer signed full-scene views; within that group maximize the
            # angle to the nearest chosen direction. Skip duplicate poses.
            distances = [max(direction @ view.direction for view in views)
                         for _, direction in candidates]
            index = min(range(len(candidates)), key=lambda i: (
                distances[i] >= 1 - 1e-6,
                full.get(candidates[i][0].camera_id, {}).get("vote_mode") != "rendered_full",
                distances[i],
            ))
            if distances[index] >= 1 - 1e-6:
                break
        else:
            index = 0
        observation, direction = candidates.pop(index)
        camera = observation.camera_spec
        scale = min(1.0, MAX_DIMENSION / max(camera.width, camera.height))
        size = (max(1, round(camera.width * scale)), max(1, round(camera.height * scale)))
        positive = _resize_mask(gated_masks.get(camera.camera_id, observation.mask), size)
        negative = np.zeros_like(positive)
        if observation is anchor:
            negative = ~positive
        elif record := full.get(camera.camera_id):
            image = cv2.imread(str(record["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Cannot read ownership mask {record['mask_path']}")
            raw = _resize_mask(image > 128, size)
            positive &= raw
            if record["vote_mode"] == "rendered_full":
                negative = ~raw
        views.append(OwnershipView(camera, direction, np.stack((positive, negative), axis=-1)))
    return tuple(views)


def has_separated_positives(views, min_positive_view_separation_degrees=DEFAULT_POSITIVE_VIEW_SEPARATION_DEGREES):
    directions = np.asarray([view.direction for view in views])
    active = np.asarray([[view.weights[..., 0].any() for view in views]], dtype=bool)
    return bool(separated_views(active, directions, min_positive_view_separation_degrees)[0])


def render_exposure_evidence(model, foreground, candidates, views) -> ExposureEvidence:
    """Compare full-scene contributions before and after hiding the foreground."""
    import torch
    from seg_utils.render_utils import _render_pixel_contributions

    device = model.get_xyz.device
    count = len(model.get_xyz)
    if min(foreground.min(), candidates.min()) < 0 or max(foreground.max(), candidates.max()) >= count:
        raise ValueError("Ownership rows are outside the original model")
    hidden = OpacityMaskedModel(model, torch.as_tensor(foreground, device=device))
    rows = torch.as_tensor(candidates, device=device)
    before = np.empty((len(candidates), len(views), 2), dtype=np.float32)
    after = np.empty_like(before)
    for column, view in enumerate(views):
        # Contributions must include full-scene occlusion before indexing rows.
        before[:, column] = _render_pixel_contributions(model, view.camera, view.weights)[rows].cpu().numpy()
        after[:, column] = _render_pixel_contributions(hidden, view.camera, view.weights)[rows].cpu().numpy()
    return _exposure_evidence(before, after, [view.direction for view in views])

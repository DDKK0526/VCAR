"""Compact, coarse-aligned evidence for frozen Query support and previews.

Capture only after rendering contributions in the full source scene. Estimate
on CPU for both the initial Query and later parameter edits, then map support
indices back to the source model. No model, SAM call, or projection is needed
to update a preview. The version also invalidates older full-scene caches.
"""

from dataclasses import dataclass, replace

import numpy as np
import torch

from seg_utils.ensemble_utils import QueryCenterProjection
from seg_utils.object_support import analyze_query_mask_depth, estimate_object_support


QUERY_SUPPORT_EVIDENCE_VERSION = 2


@dataclass(frozen=True)
class QuerySupportEvidence:
    source_indices: torch.Tensor
    xyz: torch.Tensor
    opacity: torch.Tensor
    contributions: torch.Tensor
    camera_depths: torch.Tensor
    pixel_xy: torch.Tensor
    scene_gaussian_count: int
    version: int = QUERY_SUPPORT_EVIDENCE_VERSION

    def __post_init__(self):
        count = len(self.source_indices)
        shapes = {
            "source_indices": (count,), "xyz": (count, 3), "opacity": (count, 1),
            "contributions": (count, 2), "camera_depths": (count,), "pixel_xy": (count, 2),
        }
        if self.version != QUERY_SUPPORT_EVIDENCE_VERSION:
            raise ValueError("Unsupported Query evidence version; rebuild the preview")
        for name, shape in shapes.items():
            value = getattr(self, name)
            if value.device.type != "cpu" or value.shape != shape:
                raise ValueError(f"Query evidence {name} must be a CPU tensor of shape {shape}")
        if self.source_indices.dtype != torch.int64 or self.pixel_xy.dtype not in (torch.int32, torch.int64):
            raise ValueError("Query source indices and pixels must be integers")
        if count == 0 or self.source_indices[0] < 0 or self.source_indices[-1] >= self.scene_gaussian_count:
            raise ValueError("Query source indices must belong to the source scene")
        if (self.source_indices[1:] <= self.source_indices[:-1]).any():
            raise ValueError("Query source indices must be unique and in source-model order")

    @classmethod
    def from_scene(cls, projection: QueryCenterProjection, xyz, opacity, contributions):
        """Slice full-scene raster evidence, never render the coarse pool here."""
        if contributions.shape != (len(xyz), 2):
            raise ValueError("Query contributions must cover the full source scene")
        indices = projection.indices

        def select(value):
            return value.detach()[indices.to(value.device)].cpu()

        return cls(
            source_indices=indices.detach().cpu().clone(),
            xyz=select(xyz), opacity=select(opacity).reshape(-1, 1),
            contributions=select(contributions),
            camera_depths=projection.camera_depths.detach().cpu().clone(),
            pixel_xy=projection.pixel_xy.detach().cpu().clone(),
            scene_gaussian_count=len(xyz),
        )

    def require_alignment(self, coarse_indices, coarse_xyz):
        if not torch.equal(self.source_indices, coarse_indices.detach().cpu()):
            raise ValueError("Query evidence source indices do not match the coarse pool")
        if not np.array_equal(self.xyz.numpy(), coarse_xyz, equal_nan=True):
            raise ValueError("Query evidence xyz does not match the coarse pool")

    def estimate(self, camera, mask, *, maximum_hypotheses=3,
                 depth_mask_weight=0.75, radius_percentile=90.0):
        profile, local_indices = analyze_query_mask_depth(
            self.xyz, camera, mask, opacity=self.opacity,
            maximum_hypotheses=maximum_hypotheses,
            render_contributions=self.contributions, depth_mask_weight=depth_mask_weight,
            projected_depths=self.camera_depths, projected_pixels=self.pixel_xy,
        )
        support = estimate_object_support(
            self.xyz, local_indices, radius_percentile, weights=self.contributions[:, 0],
        )
        support = replace(support, gaussian_indices=self.source_indices[local_indices].numpy().copy())
        support_xyz = self.xyz[local_indices].numpy()
        if len(support_xyz) > 4096:
            support_xyz = support_xyz[np.linspace(0, len(support_xyz) - 1, 4096, dtype=np.int64)]
        return profile, support, support_xyz

    def to_arrays(self):
        """Persist row alignment and source identity with the numerical evidence."""
        return {
            "evidence_version": np.asarray(self.version),
            "scene_gaussian_count": np.asarray(self.scene_gaussian_count),
            "source_indices": self.source_indices.numpy(), "xyz": self.xyz.numpy(),
            "opacity": self.opacity.numpy(), "contributions": self.contributions.numpy(),
            "camera_depths": self.camera_depths.numpy(), "pixel_xy": self.pixel_xy.numpy(),
        }

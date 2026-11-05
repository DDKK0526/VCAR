"""Robust spatial support and query-ray depth estimation."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from seg_utils.camera_types import CameraSpec
from seg_utils.post_filter import compute_robust_sphere_center


# Older PyTorch releases compute quantile ranks in float32 and reject a
# reduction dimension larger than 2**24. Scene-scale statistics do not need an
# exact sort of every Gaussian, so use a deterministic, uniformly spaced
# sample that also bounds temporary memory and startup latency.
_MAX_ORDER_STATISTIC_SAMPLES = 1_000_000


def _sample_for_order_statistics(
    values: torch.Tensor,
    maximum_samples: int = _MAX_ORDER_STATISTIC_SAMPLES,
) -> torch.Tensor:
    """Return a deterministic bounded sample spanning a 1-D tensor."""
    flat_values = values.reshape(-1)
    value_count = int(flat_values.numel())
    if value_count == 0:
        raise ValueError("Cannot estimate an order statistic from no values")
    if maximum_samples < 1:
        raise ValueError("maximum_samples must be positive")
    if value_count <= maximum_samples:
        return flat_values

    # Integer arithmetic avoids float32 index collapse above 2**24 and avoids
    # allocating randperm(value_count) for very large Gaussian models.
    indices = torch.arange(
        maximum_samples,
        dtype=torch.int64,
        device=flat_values.device,
    )
    indices = torch.div(
        indices * value_count,
        maximum_samples,
        rounding_mode="floor",
    )
    return flat_values[indices]


def _bounded_quantile(
    values: torch.Tensor,
    q: float | torch.Tensor,
) -> torch.Tensor:
    """Compute a quantile without exceeding PyTorch's reduction-size limit."""
    sampled_values = _sample_for_order_statistics(values)
    return torch.quantile(sampled_values.float(), q)


@dataclass(frozen=True)
class ObjectSupport:
    """Compact spatial region used to place supplemental cameras."""

    center: np.ndarray
    radius: float
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    gaussian_indices: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "center": self.center.tolist(),
            "radius": self.radius,
            "bbox_min": self.bbox_min.tolist(),
            "bbox_max": self.bbox_max.tolist(),
            "gaussian_count": int(len(self.gaussian_indices)),
        }


@dataclass(frozen=True)
class SceneBounds:
    """Robust center and radius used by the orbit-view controls."""

    center: np.ndarray
    radius: float

    def to_dict(self) -> dict[str, Any]:
        return {"center": self.center.tolist(), "radius": self.radius}


@dataclass(frozen=True)
class DepthHypothesis:
    """One possible occupied depth along the query-mask viewing cone."""

    depth: float
    relative_weight: float
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "depth": self.depth,
            "relative_weight": self.relative_weight,
            "source": self.source,
        }


@dataclass(frozen=True)
class QueryRayProfile:
    """Mask-derived viewing ray and deliberately ambiguous depth evidence.

    A query silhouette cannot determine object thickness.  The profile keeps
    the visible front surface separate from deeper density peaks so the view
    planner can use those peaks as hypotheses without declaring them object
    geometry.
    """

    camera_position: np.ndarray
    ray_direction: np.ndarray
    mask_centroid: np.ndarray
    mask_bbox: tuple[int, int, int, int]
    mask_area_ratio: float
    front_depth: float
    candidate_near_depth: float
    candidate_far_depth: float
    candidate_gaussian_count: int
    front_gaussian_count: int
    hypotheses: tuple[DepthHypothesis, ...]
    support_method: str = "projected_center_front"
    support_depth_interval: tuple[float, float] | None = None
    effective_depth_mask_weight: float | None = None
    coarse_gaussian_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_position": self.camera_position.tolist(),
            "ray_direction": self.ray_direction.tolist(),
            "mask_centroid": self.mask_centroid.tolist(),
            "mask_bbox": list(self.mask_bbox),
            "mask_area_ratio": self.mask_area_ratio,
            "front_depth": self.front_depth,
            "candidate_near_depth": self.candidate_near_depth,
            "candidate_far_depth": self.candidate_far_depth,
            "candidate_gaussian_count": self.candidate_gaussian_count,
            "front_gaussian_count": self.front_gaussian_count,
            "hypotheses": [item.to_dict() for item in self.hypotheses],
            "support_method": self.support_method,
            "support_depth_interval": self.support_depth_interval,
            "effective_depth_mask_weight": self.effective_depth_mask_weight,
            "coarse_gaussian_count": self.coarse_gaussian_count,
        }


def _weighted_quantile(
    values: torch.Tensor, weights: torch.Tensor, fraction: float,
) -> torch.Tensor:
    """Weighted order statistic without a Gaussian-count density bias."""
    order = torch.argsort(values)
    cumulative = weights[order].cumsum(0)
    rank = torch.searchsorted(
        cumulative, cumulative[-1] * fraction
    ).clamp_max(len(order) - 1)
    return values[order[rank]]


def _visible_depth_support(depths: torch.Tensor, contributions: torch.Tensor, mask_weight: float = 0.75):
    """Select a scale-invariant robust depth band, never prune the candidate pool."""
    if contributions.shape != (len(depths), 2):
        raise ValueError("Render contributions must have shape [Gaussians, 2]")
    if not torch.isfinite(contributions).all() or (contributions < 0).any():
        raise ValueError("Render contributions must be finite and non-negative")
    weights = contributions[:, 0]
    total = weights.sum()
    if total <= 0:
        raise ValueError("The query mask has no visible Gaussian contribution")
    weights = weights / total
    prompts = contributions[:, 1]
    if prompts.sum() > 0:
        weights = mask_weight * weights + (1.0 - mask_weight) * prompts / prompts.sum()
    log_depth = depths.log()
    median = _weighted_quantile(log_depth, weights, 0.5)
    mad = _weighted_quantile((log_depth - median).abs(), weights, 0.5)
    # The floor handles planar targets; MAD rejects a secondary background
    # layer without introducing a scene-unit distance threshold.
    half_band = torch.clamp(3.0 * 1.4826 * mad, min=0.05)
    lower, upper = (median - half_band).exp(), (median + half_band).exp()
    keep = (weights > 0) & (depths >= lower) & (depths <= upper)
    return keep, median.exp(), (float(lower), float(upper))


def _smooth_histogram(values: np.ndarray) -> np.ndarray:
    """Apply a small deterministic kernel before density-peak selection."""
    if values.size < 3:
        return values.astype(np.float64, copy=True)
    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64)
    kernel /= kernel.sum()
    return np.convolve(values.astype(np.float64), kernel, mode="same")


def _depth_hypotheses_from_histogram(
    histogram: np.ndarray,
    near_depth: float,
    far_depth: float,
    front_depth: float,
    maximum: int,
) -> tuple[DepthHypothesis, ...]:
    """Return front evidence followed by separated deeper density peaks."""
    if maximum <= 0:
        return ()

    smoothed = _smooth_histogram(histogram)
    maximum_weight = float(smoothed.max(initial=0.0))
    hypotheses = [
        DepthHypothesis(
            depth=float(front_depth),
            relative_weight=1.0,
            source="visible_front",
        )
    ]
    if maximum == 1 or maximum_weight <= 0.0 or far_depth <= near_depth:
        return tuple(hypotheses)

    bin_width = (far_depth - near_depth) / len(smoothed)
    minimum_separation = max(bin_width * 2.0, (far_depth - near_depth) * 0.04)
    peak_indices = []
    for index, value in enumerate(smoothed):
        left = smoothed[index - 1] if index > 0 else -np.inf
        right = smoothed[index + 1] if index + 1 < len(smoothed) else -np.inf
        if value >= left and value > right:
            peak_indices.append(index)
    peak_indices.sort(key=lambda index: float(smoothed[index]), reverse=True)
    selected_depths = [float(front_depth)]
    for index in peak_indices:
        depth = near_depth + (index + 0.5) * bin_width
        if depth <= front_depth + minimum_separation:
            continue
        if any(abs(depth - existing) < minimum_separation for existing in selected_depths):
            continue
        hypotheses.append(
            DepthHypothesis(
                depth=float(depth),
                relative_weight=float(smoothed[index] / maximum_weight),
                source="density_peak",
            )
        )
        selected_depths.append(float(depth))
        if len(hypotheses) >= maximum:
            break

    return tuple(hypotheses)


def analyze_query_mask_depth(
    xyz: torch.Tensor,
    camera: CameraSpec,
    mask: np.ndarray,
    opacity: torch.Tensor | None = None,
    maximum_hypotheses: int = 3,
    histogram_bins: int = 48,
    front_depth_band_ratio: float = 0.01,
    render_contributions: torch.Tensor | None = None,
    depth_mask_weight: float = 0.75,
    *,
    projected_depths: torch.Tensor | None = None,
    projected_pixels: torch.Tensor | None = None,
) -> tuple[QueryRayProfile, torch.Tensor]:
    """Analyze depth under a query mask and return visible-front seed indices.

    With cached projection, xyz and all evidence rows must already follow the
    coarse pool. Returned indices address these input rows, not the full scene.
    Otherwise projection uses the explicit CameraSpec for geometry callers.
    Deeper histogram peaks are intentionally
    retained as ambiguous hypotheses: they may be the object back, another
    object, or background geometry. When render contributions are provided,
    visible support uses a contribution-weighted log-depth median/MAD band;
    center-pixel fronts remain available for geometry-only callers.
    """
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] == 0:
        raise ValueError("xyz must be a non-empty tensor with shape [N, 3]")
    if maximum_hypotheses <= 0:
        raise ValueError("maximum_hypotheses must be positive")
    if not 0.0 <= depth_mask_weight <= 1.0:
        raise ValueError("depth_mask_weight must be finite and between 0 and 1")
    if histogram_bins < 8:
        raise ValueError("histogram_bins must be at least 8")
    if not 0.0 <= front_depth_band_ratio <= 0.1:
        raise ValueError("front_depth_band_ratio must be between 0 and 0.1")

    xyz = xyz.detach()
    if isinstance(opacity, torch.Tensor):
        opacity = opacity.detach()
    device = xyz.device
    mask_tensor = torch.as_tensor(mask, device=device)
    if mask_tensor.ndim != 2:
        raise ValueError("query mask must be two-dimensional")
    if tuple(mask_tensor.shape) != (camera.height, camera.width):
        mask_tensor = F.interpolate(
            mask_tensor[None, None].float(),
            size=(camera.height, camera.width),
            mode="nearest",
        )[0, 0]
    mask_tensor = mask_tensor > 0
    mask_y, mask_x = torch.where(mask_tensor)
    if mask_x.numel() == 0:
        raise ValueError("Cannot analyze an empty query mask")

    dtype = xyz.dtype if xyz.is_floating_point() else torch.float32
    if (projected_depths is None) != (projected_pixels is None):
        raise ValueError("Cached projection requires both depths and pixels")
    if projected_depths is None:
        rotation = torch.as_tensor(camera.world_to_camera[:3, :3], dtype=dtype, device=device)
        translation = torch.as_tensor(camera.world_to_camera[:3, 3], dtype=dtype, device=device)
        intrinsics = torch.as_tensor(camera.intrinsics, dtype=dtype, device=device)
        camera_xyz = xyz.to(dtype=dtype) @ rotation.T + translation
        depth = camera_xyz[:, 2]
        positive_depth = torch.isfinite(camera_xyz).all(dim=1) & (
            depth > max(float(camera.znear), 1e-6)
        )
        safe_depth = torch.where(positive_depth, depth, torch.ones_like(depth))
        pixel_x = torch.round(
            intrinsics[0, 0] * camera_xyz[:, 0] / safe_depth + intrinsics[0, 2]
        ).long()
        pixel_y = torch.round(
            intrinsics[1, 1] * camera_xyz[:, 1] / safe_depth + intrinsics[1, 2]
        ).long()
    else:
        if projected_depths.shape != (len(xyz),) or projected_pixels.shape != (len(xyz), 2):
            raise ValueError("Cached projection rows must match xyz")
        if projected_pixels.dtype not in (torch.int32, torch.int64):
            raise ValueError("Cached pixels must be integer coordinates")
        depth = projected_depths.detach().to(device)
        pixel_x, pixel_y = projected_pixels.detach().to(device=device, dtype=torch.long).unbind(1)
        # Coarse lifting uses z > 0; support retains the stricter near-plane guard.
        positive_depth = torch.isfinite(xyz).all(dim=1) & torch.isfinite(depth) & (
            depth > max(float(camera.znear), 1e-6)
        )
    in_frame = (
        positive_depth
        & (pixel_x >= 0)
        & (pixel_x < camera.width)
        & (pixel_y >= 0)
        & (pixel_y < camera.height)
    )
    in_frame_indices = torch.where(in_frame)[0]
    if in_frame_indices.numel() == 0:
        raise ValueError("No Gaussian center projects into the query camera")

    inside_mask = mask_tensor[
        pixel_y[in_frame_indices], pixel_x[in_frame_indices]
    ]
    candidate_indices = in_frame_indices[inside_mask]
    if candidate_indices.numel() == 0:
        raise ValueError("The query mask contains no projected Gaussian center")

    flat_pixels = (
        pixel_y[candidate_indices] * camera.width + pixel_x[candidate_indices]
    )
    candidate_depth = depth[candidate_indices]
    minimum_depth = torch.full(
        (camera.height * camera.width,),
        torch.inf,
        dtype=candidate_depth.dtype,
        device=device,
    )
    minimum_depth.scatter_reduce_(
        0,
        flat_pixels,
        candidate_depth,
        reduce="amin",
        include_self=True,
    )
    visible_depths = minimum_depth[torch.isfinite(minimum_depth)]
    front_depth = torch.median(visible_depths)
    depth_band = torch.clamp(
        front_depth.abs() * float(front_depth_band_ratio), min=1e-5
    )
    front_keep = candidate_depth <= minimum_depth[flat_pixels] + depth_band
    support_interval = None
    effective_depth_mask_weight = None
    if render_contributions is not None:
        if render_contributions.shape != (len(xyz), 2):
            raise ValueError("Render contribution rows do not match the scene")
        candidate_contributions = render_contributions.detach().to(device)[candidate_indices]
        effective_depth_mask_weight = (
            depth_mask_weight if candidate_contributions[:, 1].sum() > 0 else 1.0
        )
        front_keep, front_depth, support_interval = _visible_depth_support(
            candidate_depth, candidate_contributions, effective_depth_mask_weight
        )
    front_indices = candidate_indices[front_keep]

    quantiles = _bounded_quantile(
        candidate_depth.float(),
        torch.tensor([0.01, 0.99], device=device),
    )
    near_depth = float(quantiles[0].detach().cpu())
    far_depth = float(quantiles[1].detach().cpu())
    if far_depth <= near_depth:
        histogram = np.ones(histogram_bins, dtype=np.float64)
    else:
        in_histogram = (
            (candidate_depth >= near_depth) & (candidate_depth <= far_depth)
        )
        histogram_depths = candidate_depth[in_histogram]
        bucket = torch.floor(
            (histogram_depths - near_depth)
            / (far_depth - near_depth)
            * histogram_bins
        ).long().clamp_(0, histogram_bins - 1)
        if opacity is None:
            weights = torch.ones_like(histogram_depths, dtype=torch.float32)
        else:
            opacity_values = torch.as_tensor(opacity, device=device).reshape(-1)
            if opacity_values.numel() != xyz.shape[0]:
                raise ValueError("opacity must contain one value per Gaussian")
            weights = opacity_values[candidate_indices][in_histogram].float()
            weights = torch.nan_to_num(
                weights, nan=0.0, posinf=1.0, neginf=0.0
            ).clamp(min=0.0, max=1.0)
        histogram_tensor = torch.zeros(
            histogram_bins, dtype=torch.float32, device=device
        )
        histogram_tensor.scatter_add_(0, bucket, weights)
        histogram = histogram_tensor.detach().cpu().numpy()

    centroid_x = float(mask_x.float().mean().detach().cpu())
    centroid_y = float(mask_y.float().mean().detach().cpu())
    ray_camera = np.array(
        [
            (centroid_x - float(camera.intrinsics[0, 2]))
            / float(camera.intrinsics[0, 0]),
            (centroid_y - float(camera.intrinsics[1, 2]))
            / float(camera.intrinsics[1, 1]),
            1.0,
        ],
        dtype=np.float32,
    )
    ray_camera /= np.linalg.norm(ray_camera)
    ray_world = camera.world_to_camera[:3, :3].T @ ray_camera
    ray_world = ray_world.astype(np.float32)
    ray_world /= np.linalg.norm(ray_world)

    front_depth_value = float(front_depth.detach().cpu())
    profile = QueryRayProfile(
        camera_position=camera.position,
        ray_direction=ray_world,
        mask_centroid=np.array([centroid_x, centroid_y], dtype=np.float32),
        mask_bbox=(
            int(mask_x.min().detach().cpu()),
            int(mask_y.min().detach().cpu()),
            int(mask_x.max().detach().cpu()),
            int(mask_y.max().detach().cpu()),
        ),
        mask_area_ratio=float(mask_tensor.float().mean().detach().cpu()),
        front_depth=front_depth_value,
        candidate_near_depth=near_depth,
        candidate_far_depth=far_depth,
        candidate_gaussian_count=int(candidate_indices.numel()),
        front_gaussian_count=int(front_indices.numel()),
        hypotheses=_depth_hypotheses_from_histogram(
            histogram=histogram,
            near_depth=near_depth,
            far_depth=far_depth,
            front_depth=front_depth_value,
            maximum=maximum_hypotheses,
        ),
        support_method=(
            "rendered_contribution_depth_band"
            if render_contributions is not None else "projected_center_front"
        ),
        support_depth_interval=support_interval,
        effective_depth_mask_weight=effective_depth_mask_weight,
        coarse_gaussian_count=len(xyz) if projected_depths is not None else None,
    )
    return profile, front_indices.detach().cpu()


def estimate_object_support(
    xyz: torch.Tensor,
    gaussian_indices: torch.Tensor,
    radius_percentile: float = 90.0,
    weights: torch.Tensor | None = None,
) -> ObjectSupport:
    """Estimate object center and scale from foreground seed Gaussians.

    Optional rendered weights use per-axis weighted medians and a weighted
    radius percentile. Geometry-only callers keep robust distance filtering.
    A small amount of background leakage must not determine the orbit bounds.
    """
    if not 0.0 < radius_percentile <= 100.0:
        raise ValueError("radius_percentile must be in the interval (0, 100]")

    indices = torch.as_tensor(
        gaussian_indices, dtype=torch.long, device=xyz.device
    )
    if indices.numel() == 0:
        raise ValueError("Cannot estimate object support from an empty seed")

    seed_xyz = xyz[indices]
    seed_weights = None
    if weights is not None:
        weights = torch.as_tensor(weights, device=xyz.device).reshape(-1)
        if len(weights) != len(xyz) or not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Support weights must be finite non-negative values for each Gaussian")
        seed_weights = weights[indices]
        if seed_weights.sum() <= 0:
            raise ValueError("Target support has no visible contribution")
        center = torch.stack([
            _weighted_quantile(seed_xyz[:, axis], seed_weights, 0.5)
            for axis in range(3)
        ])
    else:
        center = compute_robust_sphere_center(seed_xyz)
    distances = torch.linalg.norm(seed_xyz - center.unsqueeze(0), dim=1)
    quantile = (
        _bounded_quantile(distances.float(), float(radius_percentile) / 100.0)
        if seed_weights is None else
        _weighted_quantile(distances.float(), seed_weights, float(radius_percentile) / 100.0)
    )

    # A tiny positive radius keeps later camera placement numerically stable
    # for degenerate or very small selections.
    radius = max(float(quantile.detach().cpu()), 1e-4)
    seed_xyz_cpu = seed_xyz.detach().cpu().numpy().astype(np.float32)
    return ObjectSupport(
        center=center.detach().cpu().numpy().astype(np.float32),
        radius=radius,
        bbox_min=seed_xyz_cpu.min(axis=0),
        bbox_max=seed_xyz_cpu.max(axis=0),
        gaussian_indices=indices.detach().cpu().numpy(),
    )


def estimate_scene_bounds(
    xyz: torch.Tensor,
    radius_percentile: float = 90.0,
) -> SceneBounds:
    """Estimate stable scene bounds from a deterministic bounded sample."""
    if not 0.0 < radius_percentile <= 100.0:
        raise ValueError("radius_percentile must be in the interval (0, 100]")
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must have shape (N, 3)")
    if len(xyz) == 0:
        raise ValueError("Cannot estimate bounds for an empty Gaussian model")

    sample_count = min(len(xyz), _MAX_ORDER_STATISTIC_SAMPLES)
    if len(xyz) == sample_count:
        sampled_xyz = xyz
    else:
        sample_indices = torch.arange(
            sample_count,
            dtype=torch.int64,
            device=xyz.device,
        )
        sample_indices = torch.div(
            sample_indices * len(xyz),
            sample_count,
            rounding_mode="floor",
        )
        sampled_xyz = xyz[sample_indices]
    sampled_xyz = sampled_xyz[torch.isfinite(sampled_xyz).all(dim=1)]
    if len(sampled_xyz) == 0:
        raise ValueError("Cannot estimate bounds without finite Gaussian positions")

    center = compute_robust_sphere_center(sampled_xyz)
    distances = torch.linalg.norm(sampled_xyz - center.unsqueeze(0), dim=1)
    radius = _bounded_quantile(
        distances.float(), float(radius_percentile) / 100.0
    )
    return SceneBounds(
        center=center.detach().cpu().numpy().astype(np.float32),
        radius=max(float(radius.detach().cpu()), 1e-4),
    )

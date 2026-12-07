"""Deterministic six-face and geometry-aware building camera planning for VCAR."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from seg_utils.camera_types import CameraSpec
from seg_utils.object_support import ObjectSupport, QueryRayProfile
from seg_utils.session import ArbitraryViewConfig


def _normalize(vector: np.ndarray, name: str) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        raise ValueError(f"Cannot normalize a zero-length {name}")
    return vector / norm


def _look_at_world_to_camera(
    position: np.ndarray,
    target: np.ndarray,
    preferred_up: np.ndarray,
) -> np.ndarray:
    """Create a +Z-forward, -Y-screen-up world-to-camera transform."""
    forward = _normalize(target - position, "view direction")
    up = _normalize(preferred_up, "up vector")
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        fallback = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(forward, fallback))) > 0.95:
            fallback = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        right = np.cross(forward, fallback)
    right = _normalize(right, "right vector")
    screen_up = _normalize(np.cross(right, forward), "screen up vector")
    camera_down = -screen_up

    rotation = np.stack([right, camera_down, forward], axis=0)
    world_to_camera = np.eye(4, dtype=np.float32)
    world_to_camera[:3, :3] = rotation
    world_to_camera[:3, 3] = -rotation @ position
    return world_to_camera


FACE_ORDER = ("front", "right", "top", "back", "left", "bottom")
# Truncated six-face endpoint matching frame 25 of the legacy 32-frame grid
# (sixface_left_bottom_0025, ~2.9 deg past left toward bottom). Views beyond
# this coordinate sit below -15 deg elevation and are unconditionally dropped
# by artifact-aware view curation.
SIX_FACE_TRUNCATED_END_COORDINATE = (
    25.0 * float(len(FACE_ORDER) - 1) / 31.0
)


def _transport_up(previous_forward: np.ndarray, forward: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Carry screen-up along the shortest rotation of the optical axis."""
    axis = np.cross(previous_forward, forward)
    sine = float(np.linalg.norm(axis))
    cosine = float(np.clip(np.dot(previous_forward, forward), -1.0, 1.0))
    if sine < 1e-7:
        # Equal axes need no rotation. At antipodes, rotate about screen-up.
        return up.copy()
    axis /= sine
    return (up * cosine + np.cross(axis, up) * sine
            + axis * float(np.dot(axis, up)) * (1.0 - cosine)).astype(np.float32)


def _slerp(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
    """Interpolate unit directions along the shortest spherical arc."""
    cosine = float(np.clip(np.dot(first, second), -1.0, 1.0))
    angle = math.acos(cosine)
    if angle < 1e-7:
        return first.copy()
    return _normalize(
        math.sin((1.0 - fraction) * angle) / math.sin(angle) * first
        + math.sin(fraction * angle) / math.sin(angle) * second,
        "interpolated view direction",
    ).astype(np.float32)


@dataclass(frozen=True)
class AdaptiveViewPlan:
    """Ordered six-face path plus the geometric decisions that produced it."""

    cameras: tuple[CameraSpec, ...]
    target: np.ndarray
    planning_radius: float
    query_distance: float
    safe_distance: float
    target_depth_shift: float
    background_guard_camera_depth: float | None
    total_sam_frames: int
    face_distances: dict[str, float]
    strategy: str = "query_relative_six_face_continuous_path"
    model_up_axis: str | None = None
    fallback_reason: str | None = None
    adjusted_target: np.ndarray | None = None
    adjusted_radius: float | None = None
    center_mode: str = "T"
    radius_mode: str = "r"

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "fallback_reason": self.fallback_reason,
            "camera_ids": [camera.camera_id for camera in self.cameras],
            "face_order": list(FACE_ORDER) if self.model_up_axis is None else [],
            "target": self.target.tolist(),
            "adjusted_target": (self.adjusted_target.tolist() if self.adjusted_target is not None else self.target.tolist()),
            "adjusted_radius": self.adjusted_radius,
            "center_mode": self.center_mode,
            "radius_mode": self.radius_mode,
            "planning_radius": self.planning_radius,
            "query_distance": self.query_distance,
            "safe_distance": self.safe_distance,
            "target_depth_shift": self.target_depth_shift,
            "background_guard_camera_depth": self.background_guard_camera_depth,
            "total_sam_frames": self.total_sam_frames,
            "virtual_views": len(self.cameras),
            "face_distances": self.face_distances,
            "model_up_axis": self.model_up_axis,
            "ring_branches": (["left", "right"] if self.model_up_axis else []),
            "ring_step_degrees": 15 if self.model_up_axis else None,
        }


class RingViewDegeneracyError(ValueError):
    """The query lies on the ring axis, so orbiting cannot add directions."""


def generate_full_ring_completion_views(
    support: ObjectSupport,
    ray_profile: QueryRayProfile,
    query_camera: CameraSpec,
    coarse_xyz: np.ndarray,
    model_up_axis: str = "+z",
    planning_config: ArbitraryViewConfig | None = None,
) -> AdaptiveViewPlan:
    """Two independent Query-to-back half rings, at the original distance.

    Preserve the experiment's target, pitch, clipping and rigidly transported
    orientation. Both back endpoints are retained as separate SAM evidence;
    Query is rendered twice for propagation but contributes only one vote.
    """
    if model_up_axis not in {"+x", "-x", "+y", "-y", "+z", "-z"}:
        raise ValueError("model_up_axis must be a signed x/y/z axis")
    base = generate_adaptive_completion_views(
        support, ray_profile, query_camera, coarse_xyz, total_sam_frames=0,
        planning_config=planning_config,
    )
    up = np.zeros(3, dtype=np.float64)
    up["xyz".index(model_up_axis[1])] = 1 if model_up_axis[0] == "+" else -1
    c2w = np.linalg.inv(query_camera.world_to_camera).astype(np.float64)
    radial = c2w[:3, 3] - base.target
    if np.linalg.norm(np.cross(radial, up)) < 1e-4 * base.query_distance:
        raise RingViewDegeneracyError("Full-ring completion needs an oblique query, not a view along the model up axis")
    x, y, z = up
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    cameras = []
    for branch, sign in (("left", -1), ("right", 1)):
        for step in range(1, 13):
            angle = math.radians(sign * step * 15)
            rotation = np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * (skew @ skew)
            pose = np.eye(4)
            pose[:3, :3] = rotation @ c2w[:3, :3]
            pose[:3, 3] = base.target + rotation @ radial
            cameras.append(CameraSpec(
                camera_id=f"ring_{branch}_{step:02d}",
                width=query_camera.width, height=query_camera.height,
                intrinsics=query_camera.intrinsics,
                world_to_camera=np.linalg.inv(pose), source="virtual",
                znear=query_camera.znear, zfar=query_camera.zfar,
            ))
    return replace(base, cameras=tuple(cameras), total_sam_frames=25,
                   strategy="full_scene_bidirectional_horizontal_ring",
                   model_up_axis=model_up_axis,
                   safe_distance=base.query_distance,
                   face_distances={"ring": base.query_distance})


def generate_building_completion_views(
    support: ObjectSupport,
    ray_profile: QueryRayProfile,
    query_camera: CameraSpec,
    coarse_xyz: np.ndarray,
    model_up_axis: str = "+z",
    minimum_view_separation_degrees: float = 45.0,
    planning_config: ArbitraryViewConfig | None = None,
) -> AdaptiveViewPlan:
    """Keep the ring unless its actual directions cannot form a voting core.

    Elevated and axial queries fall back to the existing query-relative
    six-face path, with the same 25-frame budget. Other planning errors propagate.
    """
    try:
        plan = generate_full_ring_completion_views(
            support, ray_profile, query_camera, coarse_xyz, model_up_axis,
            planning_config=planning_config,
        )
    except RingViewDegeneracyError:
        reason = "query_aligned_with_model_up_axis"
    else:
        cameras = [query_camera, *plan.cameras]
        directions = np.stack([camera.position - plan.target for camera in cameras])
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        angles = np.degrees(np.arccos(np.clip(directions @ directions.T, -1, 1)))
        if float(angles.max()) + 1e-5 >= minimum_view_separation_degrees:
            return plan
        reason = "ring_directions_cannot_meet_core_separation"
    fallback = generate_adaptive_completion_views(
        support, ray_profile, query_camera, coarse_xyz, total_sam_frames=25,
        planning_config=planning_config,
    )
    return replace(fallback, fallback_reason=reason)


def create_pinhole_intrinsics(
    width: int,
    height: int,
    fov_degrees: float,
) -> np.ndarray:
    """Create centered pinhole intrinsics from a vertical field of view."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if not 1.0 <= fov_degrees < 179.0:
        raise ValueError("fov_degrees must be in the interval [1, 179)")
    focal = height / (2.0 * math.tan(math.radians(fov_degrees) / 2.0))
    return np.array(
        [
            [focal, 0.0, width / 2.0],
            [0.0, focal, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def build_orbit_camera_spec(
    target: Sequence[float],
    scene_radius: float,
    yaw_degrees: float,
    pitch_degrees: float,
    distance_scale: float,
    width: int,
    height: int,
    fov_degrees: float,
    target_offset: Sequence[float] = (0.0, 0.0, 0.0),
    camera_id: str = "query_0000",
) -> CameraSpec:
    """Build a freely controlled orbit/pan/zoom query camera.

    ``target_offset`` is expressed in units of ``scene_radius`` so the same UI
    controls remain useful for scenes with very different world scales.
    """
    if scene_radius <= 0.0:
        raise ValueError("scene_radius must be positive")
    if distance_scale <= 0.0:
        raise ValueError("distance_scale must be positive")

    center = np.asarray(target, dtype=np.float32)
    offset = np.asarray(target_offset, dtype=np.float32) * scene_radius
    look_target = center + offset
    yaw = math.radians(float(yaw_degrees))
    pitch = math.radians(float(pitch_degrees))
    direction = np.array(
        [
            math.cos(pitch) * math.cos(yaw),
            math.cos(pitch) * math.sin(yaw),
            math.sin(pitch),
        ],
        dtype=np.float32,
    )
    distance = scene_radius * float(distance_scale)
    position = look_target + direction * distance
    world_to_camera = _look_at_world_to_camera(
        position,
        look_target,
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
    )
    return CameraSpec(
        camera_id=camera_id,
        width=int(width),
        height=int(height),
        intrinsics=create_pinhole_intrinsics(width, height, fov_degrees),
        world_to_camera=world_to_camera,
        source="query",
        image_name=camera_id,
        zfar=max(100.0, distance + scene_radius * 4.0),
    )


def generate_adaptive_completion_views(
    support: ObjectSupport,
    ray_profile: QueryRayProfile,
    query_camera: CameraSpec,
    coarse_xyz: np.ndarray,
    total_sam_frames: int = 26,
    planning_config: ArbitraryViewConfig | None = None,
    *,
    include_bottom_leg: bool = False,
) -> AdaptiveViewPlan:
    """Generate a continuous front/right/top/back/left/bottom camera path.

    ``total_sam_frames`` includes the unchanged query frame. By default
    (``include_bottom_leg=False``), samples run from ``front`` to
    ``sixface_left_bottom_0025`` (omitting the steep bottom-tail views below
    -15 deg elevation), yielding twenty-five virtual cameras at the default
    setting of 26 SAM frames. Set ``include_bottom_leg=True`` for the legacy
    full five-arc traversal.
    """
    config = planning_config or ArbitraryViewConfig()
    config.validate()
    if total_sam_frames < 0:
        raise ValueError("total_sam_frames cannot be negative")
    if 0 < total_sam_frames < len(FACE_ORDER):
        raise ValueError(
            f"total_sam_frames must be 0 or at least {len(FACE_ORDER)}"
        )
    xyz = np.asarray(coarse_xyz, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0:
        raise ValueError("coarse_xyz must be a non-empty array with shape (N, 3)")
    if not np.isfinite(xyz).all():
        raise ValueError("coarse_xyz contains non-finite coordinates")

    camera_position = query_camera.position.astype(np.float32)
    ray_direction = _normalize(
        ray_profile.ray_direction.astype(np.float32), "query ray"
    )
    support_center = support.center.astype(np.float32)
    support_ray_distance = float(
        np.dot(support_center - camera_position, ray_direction)
    )
    ray_camera_direction = (
        query_camera.world_to_camera[:3, :3] @ ray_direction
    )
    camera_depth_per_ray_unit = float(ray_camera_direction[2])
    if camera_depth_per_ray_unit <= 1e-6:
        raise ValueError("query ray does not point into the camera view")
    front_ray_distance = (
        ray_profile.front_depth / camera_depth_per_ray_unit
    )
    mask_width = ray_profile.mask_bbox[2] - ray_profile.mask_bbox[0] + 1
    mask_height = ray_profile.mask_bbox[3] - ray_profile.mask_bbox[1] + 1
    projected_radius = ray_profile.front_depth * max(
        mask_width / (2.0 * float(query_camera.intrinsics[0, 0])),
        mask_height / (2.0 * float(query_camera.intrinsics[1, 1])),
    )
    planning_radius = max(
        support.radius,
        projected_radius * config.projection_radius_scale,
        1e-4,
    )

    # A visible-surface center is normally biased toward the query camera.
    # The derived radius sets a depth prior relative to the visible front. A
    # deeper density peak provides only a conservative guard because it may be
    # either the back of the object or unrelated background.
    desired_depth = max(
        support_ray_distance,
        front_ray_distance + planning_radius * config.target_depth_scale,
    )
    deeper_peak_ray_distances = [
        item.depth / camera_depth_per_ray_unit
        for item in ray_profile.hypotheses
        if item.source == "density_peak"
        and item.depth / camera_depth_per_ray_unit
        > front_ray_distance + planning_radius * 0.5
    ]
    background_guard_ray_distance = (
        min(deeper_peak_ray_distances)
        if deeper_peak_ray_distances
        else None
    )
    if config.use_depth_peak_guard and background_guard_ray_distance is not None:
        guarded_depth = (
            front_ray_distance + background_guard_ray_distance
        ) * 0.5
        desired_depth = min(desired_depth, guarded_depth)
    target_depth_shift = desired_depth - support_ray_distance
    target = support_center + ray_direction * target_depth_shift

    # Derive T and r together using the original algorithm, then select each
    # independently. Selecting R must never silently change the derived T.
    adjusted_target = target.copy()
    adjusted_radius = planning_radius
    if config.planning_center_mode == "C":
        target = support_center.copy()
        target_depth_shift = 0.0
    if config.planning_radius_mode == "R":
        planning_radius = support.radius

    radial = camera_position - target
    query_distance = float(np.linalg.norm(radial))
    front_direction = _normalize(radial, "query radial direction").astype(
        np.float32
    )

    vertical_fov = 2.0 * math.atan(
        query_camera.height / (2.0 * float(query_camera.intrinsics[1, 1]))
    )
    fit_distance = planning_radius / max(
        math.tan(vertical_fov * 0.5) * 0.72,
        1e-4,
    )
    safe_distance = max(
        planning_radius * 2.5,
        fit_distance,
        float(query_camera.znear) * 2.0 + planning_radius,
        1e-4,
    )
    camera_to_world = np.linalg.inv(query_camera.world_to_camera)
    right_direction = camera_to_world[:3, 0].astype(np.float32)
    right_direction = _normalize(
        right_direction
        - front_direction * float(np.dot(right_direction, front_direction)),
        "query screen-right axis",
    ).astype(np.float32)
    top_direction = _normalize(
        np.cross(front_direction, right_direction),
        "query-relative top axis",
    ).astype(np.float32)
    directions = {
        "front": front_direction,
        "right": right_direction,
        "top": top_direction,
        "back": -front_direction,
        "left": -right_direction,
        "bottom": -top_direction,
    }

    relative = xyz - target[None, :]
    nearby = relative[
        np.linalg.norm(relative, axis=1) <= planning_radius * 1.5
    ]
    if len(nearby) < 32:
        nearby = relative

    tan_x = query_camera.width / (
        2.0 * float(query_camera.intrinsics[0, 0])
    )
    tan_y = query_camera.height / (
        2.0 * float(query_camera.intrinsics[1, 1])
    )
    face_distances: dict[str, float] = {"front": query_distance}
    for face in FACE_ORDER[1:]:
        direction = directions[face]
        toward_camera = nearby @ direction
        lateral = np.linalg.norm(nearby - toward_camera[:, None] * direction, axis=1)
        # Fit independently of roll, since screen-up is transported along the
        # path instead of being reset at the top/bottom faces.
        robust_need = float(np.quantile(
            toward_camera + lateral / max(0.8 * min(tan_x, tan_y), 1e-6), 0.99
        ))
        face_distances[face] = max(safe_distance, robust_need * 1.05)

    views: list[CameraSpec] = []
    previous_forward = query_camera.world_to_camera[2, :3].copy()
    previous_up = -query_camera.world_to_camera[1, :3].copy()
    if total_sam_frames:
        path_end = (
            float(len(FACE_ORDER) - 1)
            if include_bottom_leg
            else SIX_FACE_TRUNCATED_END_COORDINATE
        )
        path_coordinates = np.linspace(
            0.0,
            path_end,
            total_sam_frames,
            dtype=np.float32,
        )
        for path_index, coordinate in enumerate(path_coordinates[1:], start=1):
            edge_index = min(int(math.floor(float(coordinate))), len(FACE_ORDER) - 2)
            fraction = float(coordinate) - edge_index
            first_face = FACE_ORDER[edge_index]
            second_face = FACE_ORDER[edge_index + 1]
            direction = _slerp(
                directions[first_face], directions[second_face], fraction
            )
            distance = (
                face_distances[first_face] * (1.0 - fraction)
                + face_distances[second_face] * fraction
            )
            if abs(fraction - 1.0) < 1e-6:
                camera_id = f"sixface_{second_face}"
            elif abs(fraction) < 1e-6:
                camera_id = f"sixface_{first_face}"
            else:
                camera_id = (
                    f"sixface_{first_face}_{second_face}_{path_index:04d}"
                )
            position = target + direction * distance
            forward = _normalize(target - position, "view direction")
            up = _transport_up(previous_forward, forward, previous_up)
            world_to_camera = _look_at_world_to_camera(position, target, up)
            previous_forward, previous_up = world_to_camera[2, :3], -world_to_camera[1, :3]
            views.append(
                CameraSpec(
                    camera_id=camera_id,
                    width=query_camera.width,
                    height=query_camera.height,
                    intrinsics=query_camera.intrinsics,
                    world_to_camera=world_to_camera,
                    source="virtual",
                    source_index=len(views),
                    image_name=camera_id,
                    znear=min(query_camera.znear, planning_radius * 0.05),
                    zfar=max(query_camera.zfar, distance * 9.0),
                )
            )

    return AdaptiveViewPlan(
        cameras=tuple(views),
        target=target.astype(np.float32),
        planning_radius=float(planning_radius),
        query_distance=query_distance,
        safe_distance=float(safe_distance),
        target_depth_shift=float(target_depth_shift),
        background_guard_camera_depth=(
            float(
                background_guard_ray_distance * camera_depth_per_ray_unit
            )
            if background_guard_ray_distance is not None
            else None
        ),
        total_sam_frames=total_sam_frames if total_sam_frames else 1,
        face_distances={key: float(value) for key, value in face_distances.items()},
        adjusted_target=adjusted_target,
        adjusted_radius=float(adjusted_radius),
        center_mode=config.planning_center_mode,
        radius_mode=config.planning_radius_mode,
    )

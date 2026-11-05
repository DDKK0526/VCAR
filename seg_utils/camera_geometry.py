"""Camera-coordinate helpers shared by the Viser and gsplat adapters.

VCAR and Viser both use the COLMAP/OpenCV camera convention: local ``+X`` is
right, local ``+Y`` is down, and local ``+Z`` is forward.  Keeping the
conversion here makes that convention executable instead of relying on a
comment at each call site.
"""

from __future__ import annotations

import numpy as np


def _vector3(value: np.ndarray, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {vector.shape}")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain only finite values")
    return vector


def _unit_vector(value: np.ndarray, name: str) -> np.ndarray:
    vector = _vector3(value, name)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        raise ValueError(f"{name} must not be zero")
    return vector / norm


def validate_camera_to_world_rotation(rotation: np.ndarray) -> np.ndarray:
    """Validate and return an owned camera-to-world rotation matrix."""
    matrix = np.asarray(rotation, dtype=np.float32)
    if matrix.shape != (3, 3):
        raise ValueError(
            f"camera-to-world rotation must have shape (3, 3), got {matrix.shape}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError("camera-to-world rotation must contain finite values")
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-4):
        raise ValueError("camera-to-world rotation is not orthonormal")
    determinant = float(np.linalg.det(matrix))
    if not np.isclose(determinant, 1.0, atol=1e-4):
        raise ValueError(
            "camera-to-world rotation must be right-handed with determinant +1"
        )
    return matrix.copy()


def validate_viser_opencv_pose(
    rotation_camera_to_world: np.ndarray,
    position: np.ndarray,
    look_at: np.ndarray,
    up_direction: np.ndarray,
    minimum_axis_alignment: float = 0.995,
) -> None:
    """Verify that a captured Viser pose follows the OpenCV camera axes.

    Viser exposes redundant pose information: ``wxyz`` determines the local
    axes, ``look_at`` states the visible forward direction, and
    ``up_direction`` is the orbit controller's world-up hint.  The latter need
    not be perpendicular to the view direction, so it must be projected onto
    the image plane before comparing it with quaternion local ``-Y``.

    These comparisons catch an accidental OpenGL conversion or quaternion
    interpretation error without rejecting ordinary pitched cameras.  At an
    orbit pole the up hint has no usable image-plane component, so only the
    independently well-defined forward axis is checked.
    """
    rotation = validate_camera_to_world_rotation(rotation_camera_to_world)
    camera_position = _vector3(position, "camera position")
    forward = _unit_vector(
        _vector3(look_at, "camera look_at") - camera_position,
        "camera view direction",
    )
    up_hint = _unit_vector(up_direction, "camera up_direction")

    # OpenCV camera space is +X right, +Y down, +Z forward.  Rotation columns
    # are local axes expressed in world coordinates.
    quaternion_forward = rotation[:, 2]
    quaternion_up = -rotation[:, 1]
    forward_alignment = float(np.dot(quaternion_forward, forward))
    if forward_alignment < minimum_axis_alignment:
        raise ValueError(
            "Viser camera convention mismatch: quaternion local +Z does not "
            f"match look_at direction (alignment={forward_alignment:.6f})"
        )

    projected_up = up_hint - float(np.dot(up_hint, forward)) * forward
    projected_up_norm = float(np.linalg.norm(projected_up))
    if projected_up_norm < 1e-4:
        return
    projected_up /= projected_up_norm
    up_alignment = float(np.dot(quaternion_up, projected_up))
    if up_alignment < minimum_axis_alignment:
        raise ValueError(
            "Viser camera convention mismatch: quaternion local -Y does not "
            "match the image-plane projection of up_direction "
            f"(alignment={up_alignment:.6f})"
        )


def viewer_pose_to_world_to_camera(
    rotation_camera_to_world: np.ndarray,
    viewer_position: np.ndarray,
    scene_center: np.ndarray,
    scene_radius: float,
    model_to_viewer_rotation: np.ndarray | None = None,
) -> np.ndarray:
    """Convert a normalized Viewer pose into the original model coordinates.

    ``model_to_viewer_rotation`` rotates normalized model coordinates into the
    fixed Viewer world where +Z is always vertical. Its inverse must therefore
    be applied to both camera position and orientation before gsplat rendering.
    """
    camera_to_viewer = validate_camera_to_world_rotation(
        rotation_camera_to_world
    )
    if model_to_viewer_rotation is None:
        model_to_viewer = np.eye(3, dtype=np.float32)
    else:
        model_to_viewer = validate_camera_to_world_rotation(
            model_to_viewer_rotation
        )
    position = _vector3(viewer_position, "viewer camera position")
    center = _vector3(scene_center, "scene center")
    radius = float(scene_radius)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("scene radius must be finite and positive")

    viewer_to_model = model_to_viewer.T
    model_position = center + (viewer_to_model @ position) * radius
    camera_to_model = viewer_to_model @ camera_to_viewer
    world_to_camera = np.eye(4, dtype=np.float32)
    world_to_camera[:3, :3] = camera_to_model.T
    world_to_camera[:3, 3] = -(camera_to_model.T @ model_position)
    return world_to_camera

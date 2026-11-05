"""Shared camera representation for arbitrary-view segmentation.

Use ``CameraSpec`` at module boundaries and convert it to the camera object
expected by Gaussian Splatting only when rendering or projecting points.  The
explicit matrices avoid relying on a camera's position in a Python list.
"""

from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np
import torch

from seg_utils.render_utils import build_virtual_camera


CameraSource = Literal["train", "test", "query", "virtual"]


@dataclass(frozen=True)
class CameraSpec:
    """Serializable pinhole camera parameters and provenance."""

    camera_id: str
    width: int
    height: int
    intrinsics: np.ndarray
    world_to_camera: np.ndarray
    source: CameraSource
    source_index: Optional[int] = None
    image_name: Optional[str] = None
    znear: float = 0.01
    zfar: float = 100.0

    def __post_init__(self) -> None:
        intrinsics = np.asarray(self.intrinsics, dtype=np.float32)
        world_to_camera = np.asarray(
            self.world_to_camera, dtype=np.float32
        )
        if intrinsics.shape != (3, 3):
            raise ValueError(
                f"intrinsics must have shape (3, 3), got {intrinsics.shape}"
            )
        if world_to_camera.shape != (4, 4):
            raise ValueError(
                "world_to_camera must have shape (4, 4), got "
                f"{world_to_camera.shape}"
            )
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera width and height must be positive")

        # Store owned arrays so caller-side mutation cannot change a frozen
        # camera specification after it has entered a registry.
        object.__setattr__(self, "intrinsics", intrinsics.copy())
        object.__setattr__(
            self, "world_to_camera", world_to_camera.copy()
        )

    @property
    def position(self) -> np.ndarray:
        """Return the camera center in world coordinates."""
        camera_to_world = np.linalg.inv(self.world_to_camera)
        return camera_to_world[:3, 3].astype(np.float32)

    def to_render_camera(self, device: str = "cuda") -> Any:
        """Build the camera object consumed by the existing renderer."""
        camera = build_virtual_camera(
            intrinsics=torch.from_numpy(self.intrinsics),
            world_to_camera=torch.from_numpy(self.world_to_camera),
            image_width=self.width,
            image_height=self.height,
            znear=self.znear,
            zfar=self.zfar,
            custom_id=self.camera_id,
            device=device,
        )
        camera.image_name = self.image_name or self.camera_id
        camera.camera_id = self.camera_id
        camera.source = self.source
        camera.source_index = self.source_index
        return camera

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible camera record."""
        return {
            "camera_id": self.camera_id,
            "width": self.width,
            "height": self.height,
            "intrinsics": self.intrinsics.tolist(),
            "world_to_camera": self.world_to_camera.tolist(),
            "source": self.source,
            "source_index": self.source_index,
            "image_name": self.image_name,
            "znear": self.znear,
            "zfar": self.zfar,
        }


def camera_spec_from_camera(
    camera: Any,
    camera_id: str,
    source: CameraSource,
    source_index: Optional[int] = None,
) -> CameraSpec:
    """Convert an existing Gaussian Splatting camera to ``CameraSpec``."""
    width = int(camera.image_width)
    height = int(camera.image_height)
    fx = width / (2.0 * np.tan(float(camera.FoVx) / 2.0))
    fy = height / (2.0 * np.tan(float(camera.FoVy) / 2.0))
    intrinsics = np.array(
        [
            [fx, 0.0, width / 2.0],
            [0.0, fy, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    world_to_camera = np.eye(4, dtype=np.float32)
    world_to_camera[:3, :3] = np.asarray(camera.R, dtype=np.float32).T
    world_to_camera[:3, 3] = np.asarray(camera.T, dtype=np.float32)

    return CameraSpec(
        camera_id=camera_id,
        width=width,
        height=height,
        intrinsics=intrinsics,
        world_to_camera=world_to_camera,
        source=source,
        source_index=source_index,
        image_name=str(getattr(camera, "image_name", camera_id)),
        znear=float(getattr(camera, "znear", 0.01)),
        zfar=float(getattr(camera, "zfar", 100.0)),
    )

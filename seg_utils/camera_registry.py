"""Camera registry keyed by stable identifiers instead of frame positions."""

import json
from collections.abc import Iterable
from pathlib import Path

from seg_utils.camera_types import CameraSpec


class CameraRegistry:
    """Store camera specifications in insertion order with unique IDs."""

    def __init__(self, cameras: Iterable[CameraSpec] = ()) -> None:
        self._cameras: dict[str, CameraSpec] = {}
        for camera in cameras:
            self.add(camera)

    def add(self, camera: CameraSpec) -> None:
        if camera.camera_id in self._cameras:
            raise ValueError(f"Duplicate camera_id: {camera.camera_id}")
        self._cameras[camera.camera_id] = camera

    def get(self, camera_id: str) -> CameraSpec:
        try:
            return self._cameras[camera_id]
        except KeyError as error:
            raise KeyError(f"Unknown camera_id: {camera_id}") from error

    def values(self) -> list[CameraSpec]:
        return list(self._cameras.values())

    def __len__(self) -> int:
        return len(self._cameras)

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "cameras": [camera.to_dict() for camera in self.values()],
        }

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return output_path

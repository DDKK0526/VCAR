"""Camera conversion and live gsplat rendering for the Viser viewer.

Viser operates in a normalized scene so one browser movement scale remains
useful for 3DGS scenes with different physical extents. ``SceneTransform``
converts the browser camera back to the model's original world coordinates
before rendering.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
import threading
from typing import Callable, Iterator, Literal

import numpy as np
import torch
import viser
import viser.transforms as vtf

from gaussiansplatting.scene.gaussian_model import GaussianModel

from seg_utils.camera_geometry import (
    validate_viser_opencv_pose,
    viewer_pose_to_world_to_camera,
)
from seg_utils.camera_types import CameraSpec
from seg_utils.object_support import SceneBounds, estimate_scene_bounds
from seg_utils.pipeline import SegmentationContext
from seg_utils.gaussian_model_scope import BorrowedGaussianModel
from seg_utils.render_utils import render_gsplat_camera
from seg_utils.result_diagnostics import DisplaySelection
from seg_utils.viser_client import model_to_viewer_rotation
from seg_utils.view_planner import create_pinhole_intrinsics


@dataclass(frozen=True)
class InteractiveViewerConfig:
    """Runtime settings for the independent Viser application."""

    navigation_renderer: Literal["hybrid", "browser", "server"] = "hybrid"
    up_axis: Literal["+x", "-x", "+y", "-y", "+z", "-z"] = "+z"
    background_color: Literal["white", "black"] = "white"
    browser_max_gaussians: int = 1_000_000
    browser_min_opacity: float = 1.0 / 255.0
    preview_max_dimension: int = 640
    final_max_dimension: int = 1920
    settle_seconds: float = 0.2
    jpeg_quality: int = 85
    final_jpeg_quality: int = 100

    def validate(self) -> None:
        if self.navigation_renderer not in {"hybrid", "browser", "server"}:
            raise ValueError(
                "navigation_renderer must be 'hybrid', 'browser', or 'server'"
            )
        if self.up_axis not in {"+x", "-x", "+y", "-y", "+z", "-z"}:
            raise ValueError("up_axis must be one of +x, -x, +y, -y, +z, or -z")
        if self.background_color not in {"white", "black"}:
            raise ValueError("background_color must be 'white' or 'black'")
        if self.browser_max_gaussians < 0:
            raise ValueError("browser_max_gaussians cannot be negative")
        if not 0.0 <= self.browser_min_opacity <= 1.0:
            raise ValueError("browser_min_opacity must be between 0 and 1")
        if self.preview_max_dimension < 64:
            raise ValueError("preview_max_dimension must be at least 64")
        if self.final_max_dimension < self.preview_max_dimension:
            raise ValueError("final_max_dimension cannot be smaller than the preview")
        if self.settle_seconds < 0.0:
            raise ValueError("settle_seconds cannot be negative")
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be between 1 and 100")
        if not 1 <= self.final_jpeg_quality <= 100:
            raise ValueError("final_jpeg_quality must be between 1 and 100")


@dataclass(frozen=True)
class SceneTransform:
    """Map the fixed +Z-up Viewer world into original 3DGS coordinates."""

    center: np.ndarray
    radius: float
    model_up_axis: str = "+z"

    @classmethod
    def from_bounds(
        cls,
        bounds: SceneBounds,
        model_up_axis: str = "+z",
    ) -> "SceneTransform":
        model_to_viewer_rotation(model_up_axis)
        return cls(
            center=np.asarray(bounds.center, dtype=np.float32).copy(),
            radius=float(bounds.radius),
            model_up_axis=model_up_axis,
        )

    @property
    def model_to_viewer_rotation(self) -> np.ndarray:
        """Rotate normalized model coordinates into the +Z-up Viewer world."""
        return model_to_viewer_rotation(self.model_up_axis)

    @property
    def model_to_viewer_wxyz(self) -> np.ndarray:
        """Return the scene-node quaternion for the model map frame."""
        return vtf.SO3.from_matrix(self.model_to_viewer_rotation).wxyz

    def with_model_up_axis(self, model_up_axis: str) -> "SceneTransform":
        """Return the same normalization with a new model-to-viewer rotation."""
        return SceneTransform(
            center=self.center.copy(),
            radius=self.radius,
            model_up_axis=model_up_axis,
        )

    def viewer_to_model_position(self, position: np.ndarray) -> np.ndarray:
        viewer_position = np.asarray(position, dtype=np.float32)
        return (
            self.center
            + (self.model_to_viewer_rotation.T @ viewer_position) * self.radius
        )


@dataclass(frozen=True)
class BrowserSplatData:
    """One browser-ready Gaussian scene in the normalized model frame.

    Viser transports each retained Gaussian as a packed 32-byte record and
    renders it under the per-client map parent with WebGL. Colors use
    degree-zero spherical harmonics; authoritative query images are still
    rendered by gsplat on the server.
    """

    centers: np.ndarray
    covariances: np.ndarray
    rgbs: np.ndarray
    opacities: np.ndarray
    source_gaussians: int
    eligible_gaussians: int
    source_indices: np.ndarray | None = None
    cache_key: tuple | None = None

    @property
    def retained_gaussians(self) -> int:
        return int(self.centers.shape[0])

    @property
    def packed_bytes(self) -> int:
        return self.retained_gaussians * 32


@dataclass(frozen=True)
class ViewerCameraState:
    """Owned snapshot of a Viser camera message.

    ``up_direction`` is the fixed +Z Viewer-world hint used to keep mouse
    rotation yaw/pitch-only; it is independent of the model map's selected
    height axis.
    """

    wxyz: np.ndarray
    position: np.ndarray
    look_at: np.ndarray
    up_direction: np.ndarray
    fov: float
    aspect: float
    near: float
    far: float

    @classmethod
    def capture(cls, camera: viser.CameraHandle) -> "ViewerCameraState":
        return cls(
            wxyz=np.asarray(camera.wxyz, dtype=np.float32).copy(),
            position=np.asarray(camera.position, dtype=np.float32).copy(),
            look_at=np.asarray(camera.look_at, dtype=np.float32).copy(),
            up_direction=np.asarray(camera.up_direction, dtype=np.float32).copy(),
            fov=float(camera.fov),
            aspect=max(float(camera.aspect), 1e-6),
            near=float(camera.near),
            far=float(camera.far),
        )

    def to_camera_spec(
        self,
        scene_transform: SceneTransform,
        maximum_dimension: int,
        camera_id: str,
    ) -> CameraSpec:
        width, height = _render_size(self.aspect, maximum_dimension)
        rotation_camera_to_world = vtf.SO3(self.wxyz).as_matrix()
        validate_viser_opencv_pose(
            rotation_camera_to_world=rotation_camera_to_world,
            position=self.position,
            look_at=self.look_at,
            up_direction=self.up_direction,
        )
        world_to_camera = viewer_pose_to_world_to_camera(
            rotation_camera_to_world=rotation_camera_to_world,
            viewer_position=self.position,
            scene_center=scene_transform.center,
            scene_radius=scene_transform.radius,
            model_to_viewer_rotation=(scene_transform.model_to_viewer_rotation),
        )
        intrinsics = create_pinhole_intrinsics(
            width=width,
            height=height,
            fov_degrees=float(np.degrees(self.fov)),
        )
        scene_radius = scene_transform.radius
        return CameraSpec(
            camera_id=camera_id,
            width=width,
            height=height,
            intrinsics=intrinsics,
            world_to_camera=world_to_camera,
            source="query",
            image_name=camera_id,
            znear=max(self.near * scene_radius, 1e-4),
            zfar=max(self.far * scene_radius, scene_radius * 20.0, 1.0),
        )


def _render_size(aspect: float, maximum_dimension: int) -> tuple[int, int]:
    """Return an aspect-preserving size whose longest side is bounded."""
    if aspect >= 1.0:
        width = maximum_dimension
        height = round(maximum_dimension / aspect)
    else:
        height = maximum_dimension
        width = round(maximum_dimension * aspect)
    return max(64, int(width)), max(64, int(height))


class GaussianSceneRenderer:
    """复用原模型查看各阶段；分割可持锁借用原模型，显示掩码与原参数隔离。

    小集合仅缓存当前切片，补集共享原张量并单独隐藏 opacity。
    只有 ABR 或缺少索引的旧结果需要额外加载现有结果 PLY。
    """

    def __init__(self, ctx: SegmentationContext) -> None:
        self.ctx = ctx
        self.lock = threading.RLock()
        self.original_ply_path = Path(self.ctx.ply_path).resolve()
        self._ply_path = self.original_ply_path
        self._gaussians: GaussianModel | None = None
        self._models = {}
        self._display_cache = None
        self._browser_splat_cache: dict[tuple, BrowserSplatData] = {}
        self._load_unlocked()
        assert self._gaussians is not None
        self.bounds = estimate_scene_bounds(self._gaussians.get_xyz)

    @property
    def ply_path(self) -> Path:
        return self._ply_path

    def set_ply_path(self, ply_path: str | Path) -> None:
        """Select a source, reloading only when its file fingerprint changes."""
        next_path = Path(ply_path).expanduser().resolve()
        with self.lock:
            model = self._source_model(next_path)
            self._ply_path = next_path
            self._gaussians = model

    def _source_model(self, path):
        path = Path(path).resolve()
        stat = path.stat()
        fingerprint = (stat.st_size, stat.st_mtime_ns)
        cached = self._models.get(path)
        if cached is not None and cached[0] == fingerprint:
            return cached[1]
        model = GaussianModel(self.ctx.sh_degree)
        model.load_ply(str(path))
        if cached is not None:
            self.invalidate_browser_splat_cache(path)
        self._display_cache = None
        self._models = {key: value for key, value in self._models.items()
                        if key == self.original_ply_path}
        self._models[path] = (fingerprint, model)
        return model

    def _display_model(self, selection):
        path = self.ply_path if selection is None else selection.source_path
        source = self._source_model(path)
        if selection is None or selection.indices is None:
            return source
        key = selection.key
        if self._display_cache is not None and self._display_cache[0] == key:
            return self._display_cache[1]
        indices = torch.as_tensor(selection.indices, device=source.get_xyz.device, dtype=torch.long)
        if indices.numel() and (indices.min() < 0 or indices.max() >= len(source.get_xyz)):
            raise ValueError('Display selection is outside the original model')
        display = GaussianModel(source.max_sh_degree)
        display.active_sh_degree = source.active_sh_degree
        for name in ('_xyz', '_features_dc', '_features_rest', '_scaling', '_rotation', '_opacity'):
            values = getattr(source, name).detach()
            setattr(display, name, values if selection.invert else values[indices])
        if selection.invert:
            display._opacity = source._opacity.detach().clone()
            display._opacity[indices] = -torch.inf
        self._display_cache = (key, display)
        return display

    def prepare_selection(self, selection):
        """Validate and prepare a display once, returning its exact visible count."""
        with self.lock:
            model = self._display_model(selection)
            count = len(model.get_xyz)
            if selection.invert and selection.indices is not None:
                count -= len(selection.indices)
            return count

    def invalidate_browser_splat_cache(self, ply_path: str | Path) -> None:
        """Forget a browser proxy after its stable PLY path is overwritten."""
        target = Path(ply_path).expanduser().resolve()
        with self.lock:
            self._browser_splat_cache = {
                key: value
                for key, value in self._browser_splat_cache.items()
                if key[0] != target
            }

    def _load_unlocked(self) -> None:
        self._gaussians = self._source_model(self.ply_path)

    def _unload_unlocked(self) -> None:
        self._gaussians = None
        self._display_cache = None
        self._models.clear()
        torch.cuda.empty_cache()

    def render(
        self,
        camera_spec: CameraSpec,
        background_rgb: tuple[float, float, float] | None = None,
        selection: DisplaySelection | None = None,
    ) -> np.ndarray:
        """Render a CameraSpec with the resident Gaussian model."""
        with self.lock:
            gaussians = self._display_model(selection)
            background = self.ctx.background
            if background_rgb is not None:
                background = torch.as_tensor(
                    background_rgb,
                    dtype=self.ctx.background.dtype,
                    device=self.ctx.background.device,
                )
            if len(gaussians.get_xyz) == 0:
                color = (background.detach().cpu().numpy() * 255).astype(np.uint8)
                return np.broadcast_to(color, (camera_spec.height, camera_spec.width, 3)).copy()
            camera = camera_spec.to_render_camera()
            image, alphas, render_meta = render_gsplat_camera(
                gaussians,
                camera,
                camera_spec.width,
                camera_spec.height,
                znear=camera_spec.znear,
                zfar=camera_spec.zfar,
                backgrounds=background,
            )
            del camera, alphas, render_meta
            return image

    def browser_splat_data(
        self,
        scene_transform: SceneTransform,
        maximum_gaussians: int,
        minimum_opacity: float,
        selection: DisplaySelection | None = None,
    ) -> BrowserSplatData:
        """Return normalized DC-color splats for one-time browser upload."""
        # Orientation is applied by the browser's parent map frame, so proxy
        # tensors are shared across all six model-up choices.
        center_key = tuple(float(value) for value in scene_transform.center)
        path = self.ply_path if selection is None else selection.source_path
        pool = None if selection is None else selection.pool_indices
        pool_key = None if pool is None else hashlib.sha256(pool.tobytes()).hexdigest()
        stat = path.stat()
        cache_key = (
            path, stat.st_size, stat.st_mtime_ns, pool_key,
            int(maximum_gaussians),
            float(minimum_opacity),
            center_key,
            float(scene_transform.radius),
        )
        with self.lock:
            cached = self._browser_splat_cache.get(cache_key)
            if cached is not None:
                return self._mask_browser_data(cached, selection)

            gaussians = self._source_model(path)
            rows = slice(None) if pool is None else torch.as_tensor(pool, device=gaussians.get_xyz.device)
            positions = gaussians.get_xyz.detach()[rows]
            raw_scales = gaussians._scaling.detach()[rows]
            raw_rotations = gaussians._rotation.detach()[rows]
            raw_opacities = gaussians._opacity.detach()[rows].reshape(-1)
            dc_features = gaussians.get_features_dc.detach()[rows, 0, :]
            opacities = torch.sigmoid(raw_opacities)
            maximum_raw_scale = torch.amax(raw_scales, dim=1)
            rotation_norm = torch.linalg.vector_norm(raw_rotations, dim=1)
            maximum_finite_log_scale = float(np.log(np.finfo(np.float32).max))

            valid = (
                torch.isfinite(positions).all(dim=1)
                & torch.isfinite(raw_scales).all(dim=1)
                & (maximum_raw_scale < maximum_finite_log_scale)
                & torch.isfinite(raw_rotations).all(dim=1)
                & torch.isfinite(rotation_norm)
                & (rotation_norm > 1e-12)
                & torch.isfinite(dc_features).all(dim=1)
                & torch.isfinite(raw_opacities)
                & (opacities >= float(minimum_opacity))
            )
            indices = torch.nonzero(valid, as_tuple=False).reshape(-1)
            eligible_gaussians = int(indices.numel())
            if eligible_gaussians == 0:
                raise ValueError("No finite Gaussians remain for browser navigation")

            if maximum_gaussians > 0 and eligible_gaussians > maximum_gaussians:
                # Prefer opaque splats with a larger spatial footprint. The
                # browser view is only a navigation proxy; the frozen query is
                # always re-rendered from the complete model on the server.
                importance = opacities[indices] * torch.exp(maximum_raw_scale[indices])
                selected = torch.topk(
                    importance,
                    k=int(maximum_gaussians),
                    largest=True,
                    sorted=False,
                ).indices
                indices = indices[selected]

            center = torch.as_tensor(
                scene_transform.center,
                dtype=positions.dtype,
                device=positions.device,
            )
            radius = float(scene_transform.radius)
            centers = ((positions[indices] - center) / radius).float().cpu().numpy()
            selected_scales = torch.exp(raw_scales[indices])
            covariances_upper = gaussians.covariance_activation(
                selected_scales,
                1.0,
                raw_rotations[indices],
            )
            covariance_terms = (
                (covariances_upper / (radius * radius)).float().cpu().numpy()
            )
            rgbs = (
                (0.5 + 0.28209479177387814 * dc_features[indices])
                .float()
                .clamp(0.0, 1.0)
                .cpu()
                .numpy()
            )
            alpha = (
                opacities[indices].float().clamp(0.0, 1.0).reshape(-1, 1).cpu().numpy()
            )

            count = len(centers)
            covariances = np.empty((count, 3, 3), dtype=np.float32)
            covariances[:, 0, 0] = covariance_terms[:, 0]
            covariances[:, 0, 1] = covariance_terms[:, 1]
            covariances[:, 0, 2] = covariance_terms[:, 2]
            covariances[:, 1, 0] = covariance_terms[:, 1]
            covariances[:, 1, 1] = covariance_terms[:, 3]
            covariances[:, 1, 2] = covariance_terms[:, 4]
            covariances[:, 2, 0] = covariance_terms[:, 2]
            covariances[:, 2, 1] = covariance_terms[:, 4]
            covariances[:, 2, 2] = covariance_terms[:, 5]

            result = BrowserSplatData(
                centers=np.ascontiguousarray(centers, dtype=np.float32),
                covariances=np.ascontiguousarray(covariances, dtype=np.float32),
                rgbs=np.ascontiguousarray(rgbs, dtype=np.float32),
                opacities=np.ascontiguousarray(alpha, dtype=np.float32),
                source_gaussians=int(len(positions)),
                eligible_gaussians=eligible_gaussians,
                source_indices=(indices.cpu().numpy() if pool is None else pool[indices.cpu().numpy()]),
                cache_key=cache_key,
            )
            # Keep the original scene hot for result/original toggles, but do
            # not retain every timestamped segmentation result forever.
            self._browser_splat_cache = {
                key: value for key, value in self._browser_splat_cache.items()
                if key[0] == self.original_ply_path and key[3] is None
            }
            self._browser_splat_cache[cache_key] = result
            return self._mask_browser_data(result, selection)

    @staticmethod
    def _mask_browser_data(data, selection):
        if selection is None or selection.indices is None:
            return data
        alpha = data.opacities.copy()
        alpha[~selection.visible_rows(data.source_indices)] = 0
        return replace(data, opacities=alpha)

    @contextmanager
    def borrow_original_model(self) -> Iterator[BorrowedGaussianModel]:
        """暂停服务端渲染并借出完整原模型；退出及异常均不卸载它。

        当前显示可能是结果切片或补集，必须从原始 PLY 缓存取模型。
        借用期间不允许修改原参数；显示切片可在恢复浏览时按需重建。
        """
        with self.lock:
            model = self._source_model(self.original_ply_path)
            fingerprint = self._models[self.original_ply_path][0]
            self._display_cache = None
            torch.cuda.empty_cache()
            yield BorrowedGaussianModel(model, self.original_ply_path, fingerprint)

    @contextmanager
    def released_for_pipeline(self) -> Iterator[None]:
        """Release preview memory and reserve the GPU for one pipeline run."""
        with self.lock:
            self._unload_unlocked()
            try:
                yield
            finally:
                self._load_unlocked()


class LiveRenderWorker(threading.Thread):
    """Render only the newest camera update and refine it after settling."""

    def __init__(
        self,
        renderer: GaussianSceneRenderer,
        scene_transform: SceneTransform,
        config: InteractiveViewerConfig,
        publish: Callable[[int, np.ndarray, bool], None],
        report_error: Callable[[Exception], None],
        settled_only: bool = False,
        background_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        super().__init__(daemon=True)
        self.renderer = renderer
        self.scene_transform = scene_transform
        self.config = config
        self.publish = publish
        self.report_error = report_error
        self._condition = threading.Condition()
        self._camera: ViewerCameraState | None = None
        self._generation = 0
        self._paused = False
        self._running = True
        self._settled_only = settled_only
        self._background_rgb = tuple(float(value) for value in background_rgb)
        self._selection = None

    def set_selection(self, selection: DisplaySelection | None) -> None:
        """Bind this client's view and discard any frame from its previous selection."""
        with self._condition:
            self._selection = selection
            self._generation += 1

    def set_settled_only(self, settled_only: bool) -> None:
        """Choose between hybrid refinement and streamed preview rendering."""
        with self._condition:
            self._settled_only = bool(settled_only)

    def set_background_rgb(self, background_rgb: tuple[float, float, float]) -> None:
        """Change live-render background and invalidate any in-flight frame."""
        values = tuple(float(value) for value in background_rgb)
        if len(values) != 3 or any(value not in {0.0, 1.0} for value in values):
            raise ValueError("background_rgb must be an RGB black/white tuple")
        with self._condition:
            self._background_rgb = values
            self._generation += 1

    def set_scene_transform(self, scene_transform: SceneTransform) -> None:
        """Change model orientation and invalidate any in-flight old view."""
        with self._condition:
            self.scene_transform = scene_transform
            self._generation += 1

    def submit(self, camera: ViewerCameraState) -> int | None:
        with self._condition:
            if self._paused or not self._running:
                return None
            self._camera = camera
            self._generation += 1
            self._condition.notify()
            return self._generation

    def pause(self) -> None:
        with self._condition:
            self._paused = True
            self._camera = None
            self._generation += 1

    def resume(self, camera: ViewerCameraState) -> int:
        with self._condition:
            self._paused = False
            self._camera = camera
            self._generation += 1
            self._condition.notify()
            return self._generation

    def stop(self) -> None:
        with self._condition:
            self._running = False
            self._generation += 1
            self._condition.notify()

    def _current_task(
        self,
    ) -> (
        tuple[
            int,
            ViewerCameraState,
            tuple[float, float, float],
            SceneTransform,
            DisplaySelection | None,
        ]
        | None
    ):
        with self._condition:
            if self._paused or self._camera is None:
                return None
            return (
                self._generation,
                self._camera,
                self._background_rgb,
                self.scene_transform,
                self._selection,
            )

    def _is_current(self, generation: int) -> bool:
        with self._condition:
            return self._running and not self._paused and generation == self._generation

    def _render(
        self,
        generation: int,
        camera: ViewerCameraState,
        maximum_dimension: int,
        suffix: str,
        settled: bool,
        background_rgb: tuple[float, float, float],
        scene_transform: SceneTransform,
        selection: DisplaySelection | None = None,
    ) -> None:
        spec = camera.to_camera_spec(
            scene_transform,
            maximum_dimension,
            camera_id=f"live_{generation}_{suffix}",
        )
        image = self.renderer.render(spec, background_rgb=background_rgb, selection=selection)
        if self._is_current(generation):
            self.publish(generation, image, settled)

    def run(self) -> None:
        while True:
            with self._condition:
                while self._running and (self._paused or self._camera is None):
                    self._condition.wait()
                if not self._running:
                    return

            task = self._current_task()
            if task is None:
                continue
            generation, camera, background_rgb, scene_transform, selection = task
            try:
                with self._condition:
                    settled_only = self._settled_only
                if not settled_only:
                    self._render(
                        generation,
                        camera,
                        self.config.preview_max_dimension,
                        "preview",
                        False,
                        background_rgb,
                        scene_transform,
                        selection,
                    )
                with self._condition:
                    changed = self._condition.wait_for(
                        lambda: (
                            not self._running
                            or self._paused
                            or generation != self._generation
                        ),
                        timeout=self.config.settle_seconds,
                    )
                if not changed and self._is_current(generation):
                    self._render(
                        generation,
                        camera,
                        self.config.final_max_dimension,
                        "final",
                        True,
                        background_rgb,
                        scene_transform,
                        selection,
                    )
                    with self._condition:
                        if generation == self._generation:
                            self._camera = None
            except Exception as error:
                self.report_error(error)
                with self._condition:
                    if generation == self._generation:
                        self._camera = None

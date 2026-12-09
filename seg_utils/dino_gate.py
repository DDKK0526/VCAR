"""Query-conditioned DINOv3 three-zone mask construction for multi-view completion.

Usage:
    gate = DinoLocalPositiveGate(model_path, device="cuda")
    gate.fit(query_rgb, query_mask, query_camera, support)
    gated_mask, info = gate.filter_mask(
        rgb, raw_mask, camera, threshold=0.50, negative_exempt_threshold=0.85
    )
    tz = gate.build_three_zone_mask(raw_mask, gated_mask, allows_negative=True)

Each non-Query view is partitioned into three mutually consistent pixel zones:
  - positive: SAM foreground pixels confirmed by the Query-trained DINO head (p > threshold).
  - ignore:   DINO-withdrawn SAM positives (raw & p <= threshold) plus high-confidence
              DINO negative exemptions (~raw & p >= negative_exempt_threshold).
  - negative: Trusted exterior (~raw & ~exempt) on negative-capable views; empty on
              positive-only views.

Weights must exist locally; loading never downloads models from the network.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from importlib.util import find_spec
from itertools import product
import hashlib
import json
import os
from pathlib import Path
from typing import Any, TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from seg_utils.camera_types import CameraSpec
    from seg_utils.object_support import ObjectSupport


DEFAULT_DINO_MODEL_PATH = str(
    Path(__file__).resolve().parents[1] / "checkpoints" / "dinov3-vitl16-pretrain-lvd1689m"
)
DEFAULT_DINO_POS_THRESHOLD = 0.50
DEFAULT_NEG_EXEMPT_THRESHOLD = 0.85
DINO_GATE_VERSION = "dino_local_positive_v1"
_IMAGE_SIZE = 384
_MINIMUM_CLASS_PATCHES = 4


@dataclass(frozen=True)
class ThreeZoneMask:
    """Pixel-aligned SAM and DINO three-zone supervision masks for one view."""

    raw: np.ndarray
    positive: np.ndarray
    negative: np.ndarray
    exempt: np.ndarray
    allows_negative: bool
    dino_prob: np.ndarray | None = None

    @property
    def allowed_foreground(self) -> np.ndarray:
        """Pixels that must not be penalized as exterior overflow (raw | exempt)."""
        return self.raw | self.exempt

    @property
    def ignore(self) -> np.ndarray:
        """Uncertain pixels excluded from both positive and negative supervision."""
        return (self.raw & ~self.positive) | self.exempt

    def resize(self, width: int, height: int) -> "ThreeZoneMask":
        """Resize boolean masks with nearest-neighbor and probability map linearly."""
        if self.raw.shape == (height, width):
            return self
        size = (int(width), int(height))

        def _resize_bool(mask: np.ndarray) -> np.ndarray:
            return (
                cv2.resize(
                    mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
                )
                > 0
            )

        raw = _resize_bool(self.raw)
        positive = _resize_bool(self.positive) & raw
        exempt = _resize_bool(self.exempt) & ~raw
        negative = (~raw & ~exempt) if self.allows_negative else np.zeros_like(raw)
        prob = None
        if self.dino_prob is not None:
            prob = cv2.resize(
                self.dino_prob.astype(np.float32),
                size,
                interpolation=cv2.INTER_LINEAR,
            )
        return ThreeZoneMask(
            raw=raw,
            positive=positive,
            negative=negative,
            exempt=exempt,
            allows_negative=self.allows_negative,
            dino_prob=prob,
        )


def upsample_patch_probability(
    view_patches: dict[str, np.ndarray] | None,
    height: int,
    width: int,
) -> np.ndarray | None:
    """Project DINO 24x24 crop scores back to full native image coordinates."""
    if view_patches is None or "scores" not in view_patches or "crop" not in view_patches:
        return None
    x0, y0, x1, y1 = (int(v) for v in np.asarray(view_patches["crop"]).tolist())
    if x1 <= x0 or y1 <= y0:
        return None
    scores = torch.as_tensor(view_patches["scores"], dtype=torch.float32).view(
        1, 1, *view_patches["scores"].shape
    )
    crop_prob = (
        F.interpolate(
            scores, size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False
        )[0, 0]
        .cpu()
        .numpy()
    )
    full_prob = np.zeros((height, width), dtype=np.float32)
    full_prob[y0:y1, x0:x1] = crop_prob
    return full_prob


def build_three_zone_mask(
    raw_mask: np.ndarray,
    gated_mask: np.ndarray | None = None,
    exempt_mask: np.ndarray | None = None,
    *,
    allows_negative: bool = True,
    dino_prob: np.ndarray | None = None,
    neg_exempt_threshold: float = DEFAULT_NEG_EXEMPT_THRESHOLD,
) -> ThreeZoneMask:
    """Construct a ThreeZoneMask from raw SAM mask and optional DINO gated/exempt masks."""
    raw = np.asarray(raw_mask) > 0
    if gated_mask is not None:
        positive = (np.asarray(gated_mask) > 0) & raw
    else:
        positive = raw.copy()

    if exempt_mask is not None:
        exempt = (np.asarray(exempt_mask) > 0) & ~raw
    elif dino_prob is not None:
        prob_arr = np.asarray(dino_prob, dtype=np.float32)
        exempt = (~raw) & (prob_arr > 0.0) & (prob_arr >= float(neg_exempt_threshold))
    else:
        exempt = np.zeros_like(raw, dtype=bool)

    negative = (~raw & ~exempt) if allows_negative else np.zeros_like(raw, dtype=bool)
    return ThreeZoneMask(
        raw=raw,
        positive=positive,
        negative=negative,
        exempt=exempt,
        allows_negative=allows_negative,
        dino_prob=dino_prob,
    )


def validate_dino_model_path(path: str | None = None) -> Path:
    """Resolve an offline DINOv3 directory when the optional gate is enabled."""
    configured_path = path or os.environ.get("VCAR_DINOV3_MODEL_PATH")
    model_path = Path(configured_path or DEFAULT_DINO_MODEL_PATH).expanduser()
    model_path = model_path.resolve()
    if not model_path.is_dir():
        raise ValueError(f"DINOv3 model directory does not exist: {model_path}")
    config_path = model_path / "config.json"
    if not config_path.is_file():
        raise ValueError(f"DINOv3 model directory is missing config.json: {model_path}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read DINOv3 config: {config_path}") from error
    if config.get("model_type") != "dinov3_vit":
        raise ValueError("DINO local filtering requires a DINOv3 ViT checkpoint")
    weight_names = (
        "model.safetensors",
        "model.safetensors.index.json",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
    )
    if not any((model_path / name).is_file() for name in weight_names):
        raise ValueError(f"DINOv3 model directory has no local model weights: {model_path}")
    if find_spec("transformers") is None:
        raise RuntimeError(
            "DINOv3 filtering requires transformers; disable the option or install it"
        )
    return model_path


def _validate_arrays(
    rgb: np.ndarray,
    mask: np.ndarray,
    camera: CameraSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep RGB, mask and camera in the same native image coordinates."""
    rgb = np.asarray(rgb)
    mask = np.asarray(mask)
    expected_shape = (camera.height, camera.width)
    if rgb.shape != (*expected_shape, 3):
        raise ValueError("DINO RGB dimensions must match the native camera dimensions")
    if rgb.dtype != np.uint8:
        raise ValueError("DINO RGB input must be a native uint8 RGB image")
    if mask.shape != expected_shape:
        raise ValueError("DINO mask dimensions must match the native camera dimensions")
    return rgb, (mask > 0).astype(np.uint8) * 255


def _crop_bounds(
    camera: CameraSpec,
    support: ObjectSupport,
) -> tuple[int, int, int, int] | None:
    """Project trusted support rather than letting predicted masks choose crops."""
    corners = np.asarray(
        list(product(*zip(support.bbox_min, support.bbox_max))),
        dtype=np.float32,
    )
    transform = camera.world_to_camera
    xyz = corners @ transform[:3, :3].T + transform[:3, 3]
    visible_corners = xyz[xyz[:, 2] > 1e-6]
    if not len(visible_corners):
        return None
    projected = visible_corners @ camera.intrinsics.T
    uv = projected[:, :2] / visible_corners[:, 2:3]
    if not np.isfinite(uv).all():
        return None
    lower = uv.min(axis=0)
    upper = uv.max(axis=0)
    margin = np.maximum((upper - lower) * 0.20, 32)
    bounds = (
        max(0, int(lower[0] - margin[0])),
        max(0, int(lower[1] - margin[1])),
        min(camera.width, int(upper[0] + margin[0])),
        min(camera.height, int(upper[1] + margin[1])),
    )
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        return None
    return bounds


class DinoLocalPositiveGate:
    """A frozen DINO backbone and a per-Query weakly supervised patch head."""

    def __init__(
        self, model_path: Path, device: torch.device | str, *, backbone=None
    ) -> None:
        self.model_path = validate_dino_model_path(str(model_path))
        self.device = torch.device(device)
        self._support: ObjectSupport | None = None
        self._head: torch.nn.Linear | None = None
        self._fit_diagnostics: dict[str, Any] = {
            "status": "skipped",
            "reason": "not_fitted",
        }
        self.training_patches = None
        self.view_patches = None
        self.last_exempt_mask: np.ndarray | None = None
        self.last_dino_prob: np.ndarray | None = None
        try:
            if backbone is None:
                from transformers import AutoModel

                # Only initialization touches ambient RNG; never retain a Query head.
                with torch.random.fork_rng(devices=self._rng_devices()):
                    backbone = (
                        AutoModel.from_pretrained(
                            str(self.model_path),
                            local_files_only=True,
                        )
                        .to(self.device)
                        .eval()
                    )
            self._model = backbone
        except Exception as error:
            raise RuntimeError(
                f"Cannot load local DINOv3 weights from {self.model_path}: {error}"
            ) from error
        self._model.requires_grad_(False)
        self._patch_size = int(self._model.config.patch_size)
        if _IMAGE_SIZE % self._patch_size:
            raise ValueError("DINOv3 patch size must divide the 384-pixel input")
        self._grid_size = _IMAGE_SIZE // self._patch_size
        self._mean = torch.tensor(
            [0.485, 0.456, 0.406],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.229, 0.224, 0.225],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 3, 1, 1)

    def _rng_devices(self) -> list[int]:
        if self.device.type != "cuda":
            return []
        index = self.device.index
        return [torch.cuda.current_device() if index is None else index]

    def _extract_features(
        self,
        rgb: np.ndarray,
        crop: tuple[int, int, int, int],
    ) -> torch.Tensor:
        image = (
            Image.fromarray(rgb)
            .crop(crop)
            .resize(
                (_IMAGE_SIZE, _IMAGE_SIZE),
                Image.Resampling.BICUBIC,
            )
        )
        pixels = torch.from_numpy(np.asarray(image).copy()).to(self.device)
        pixels = pixels.permute(2, 0, 1).unsqueeze(0).float() / 255
        autocast = nullcontext()
        if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            autocast = torch.autocast("cuda", dtype=torch.bfloat16)
        with torch.inference_mode(), autocast:
            result = self._model(pixel_values=(pixels - self._mean) / self._std)
            first_patch = 1 + int(self._model.config.num_register_tokens)
            features = result.last_hidden_state[0, first_patch:]
            if len(features) != self._grid_size**2:
                raise ValueError("DINOv3 returned an unexpected spatial patch grid")
            return F.normalize(features.float(), dim=-1)

    def _extract_features_batch(
        self,
        items: list[tuple[np.ndarray, tuple[int, int, int, int]]],
        *,
        batch_size: int = 32,
    ) -> torch.Tensor:
        """Extract L2-normalized patch features for multiple (rgb, crop) views in batches."""
        if not items:
            return torch.empty((0, self._grid_size**2, 0), device=self.device)
        resized = [
            np.asarray(
                Image.fromarray(rgb)
                .crop(crop)
                .resize((_IMAGE_SIZE, _IMAGE_SIZE), Image.Resampling.BICUBIC)
            )
            for rgb, crop in items
        ]
        autocast = nullcontext()
        if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            autocast = torch.autocast("cuda", dtype=torch.bfloat16)
        first_patch = 1 + int(self._model.config.num_register_tokens)
        chunks: list[torch.Tensor] = []
        with torch.inference_mode(), autocast:
            for start in range(0, len(resized), batch_size):
                batch_np = np.stack(resized[start : start + batch_size], axis=0)
                pixels = torch.from_numpy(batch_np).to(self.device)
                pixels = pixels.permute(0, 3, 1, 2).float() / 255.0
                result = self._model(pixel_values=(pixels - self._mean) / self._std)
                feats = result.last_hidden_state[:, first_patch:]
                if feats.shape[1] != self._grid_size**2:
                    raise ValueError("DINOv3 returned an unexpected spatial patch grid")
                chunks.append(F.normalize(feats.float(), dim=-1))
        return torch.cat(chunks, dim=0)

    def fit(
        self,
        query_rgb: np.ndarray,
        query_mask: np.ndarray,
        camera: CameraSpec,
        support: ObjectSupport,
    ) -> dict[str, Any]:
        """Fit from confident Query labels, or preserve all masks if insufficient."""
        rgb, mask = _validate_arrays(query_rgb, query_mask, camera)
        self._support = support
        self._head = None
        self.training_patches = None
        crop = _crop_bounds(camera, support)
        diagnostics: dict[str, Any] = {
            "status": "skipped",
            "version": DINO_GATE_VERSION,
            "model_path": str(self.model_path),
            "weak_labels": True,
            "seed": 42,
            "crop": list(crop) if crop else None,
        }
        config_path = self.model_path / "config.json"
        if config_path.is_file():
            diagnostics["model_config_sha256"] = hashlib.sha256(
                config_path.read_bytes(),
            ).hexdigest()
            diagnostics["model_weight_files"] = [
                {
                    "name": path.name,
                    "bytes": path.stat().st_size,
                    "mtime_ns": path.stat().st_mtime_ns,
                }
                for path in sorted(self.model_path.glob("*.safetensors"))
            ]
        if crop is None:
            diagnostics["reason"] = "trusted_support_outside_query"
            self._fit_diagnostics = diagnostics
            return diagnostics.copy()

        mask_image = (
            Image.fromarray(mask)
            .crop(crop)
            .resize(
                (_IMAGE_SIZE, _IMAGE_SIZE),
                Image.Resampling.NEAREST,
            )
        )
        weights = torch.from_numpy(
            (np.asarray(mask_image) > 0).astype(np.float32),
        ).view(1, 1, _IMAGE_SIZE, _IMAGE_SIZE)
        weights = F.avg_pool2d(weights, self._patch_size).flatten()
        foreground = weights > 0.9
        background = weights < 0.05
        labels_grid = np.full(len(weights), -1, dtype=np.int8)
        labels_grid[foreground.numpy()] = 1
        labels_grid[background.numpy()] = 0
        self.training_patches = {
            "crop": np.asarray(crop),
            "image_size": np.asarray([camera.width, camera.height]),
            "labels": labels_grid.reshape(self._grid_size, self._grid_size),
            "mask_fraction": weights.numpy().reshape(self._grid_size, self._grid_size),
        }
        positive_count = int(foreground.sum())
        negative_count = int(background.sum())
        diagnostics.update(
            {
                "positive_training_patches": positive_count,
                "negative_training_patches": negative_count,
                "training_patches": positive_count + negative_count,
                "minimum_class_patches": _MINIMUM_CLASS_PATCHES,
            }
        )
        if min(positive_count, negative_count) < _MINIMUM_CLASS_PATCHES:
            diagnostics["reason"] = "insufficient_query_patches"
            self._fit_diagnostics = diagnostics
            return diagnostics.copy()

        features = self._extract_features(rgb, crop)
        with torch.inference_mode(False), torch.enable_grad():
            selected = (foreground | background).to(self.device)
            training = features.detach().clone()[selected]
            labels = foreground[foreground | background].float().to(self.device)
            with torch.random.fork_rng(devices=self._rng_devices()):
                torch.random.default_generator.manual_seed(42)
                if self.device.type == "cuda":
                    torch.cuda.default_generators[self._rng_devices()[0]].manual_seed(42)
                head = torch.nn.Linear(
                    training.shape[-1],
                    1,
                    device=self.device,
                    dtype=torch.float32,
                )
                torch.nn.init.zeros_(head.weight)
                torch.nn.init.zeros_(head.bias)
                optimizer = torch.optim.Adam(head.parameters(), lr=0.03)
                positive_weight = torch.tensor(
                    negative_count / positive_count,
                    device=self.device,
                )
                for _ in range(400):
                    optimizer.zero_grad()
                    logits = head(training).flatten()
                    loss = F.binary_cross_entropy_with_logits(
                        logits,
                        labels,
                        pos_weight=positive_weight,
                    )
                    loss = loss + 0.001 * head.weight.square().mean()
                    loss.backward()
                    optimizer.step()
                self._head = head.eval()
        with torch.inference_mode():
            predictions = self._head(training).flatten() > 0
            accuracy = (predictions == (labels > 0.5)).float().mean().item()
            self.training_patches["scores"] = (
                torch.sigmoid(self._head(features))
                .reshape(self._grid_size, self._grid_size)
                .cpu()
                .numpy()
            )
        diagnostics.update(
            {
                "status": "ready",
                "query_patch_training_accuracy": accuracy,
                "crop_pixel_fraction": (crop[2] - crop[0])
                * (crop[3] - crop[1])
                / (camera.width * camera.height),
            }
        )
        self._fit_diagnostics = diagnostics
        return diagnostics.copy()

    def filter_mask(
        self,
        rgb: np.ndarray,
        mask: np.ndarray,
        camera: CameraSpec,
        threshold: float,
        negative_exempt_threshold: float = DEFAULT_NEG_EXEMPT_THRESHOLD,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Remove low-confidence local positives and compute high-confidence negative exemptions."""
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("DINO positive threshold must be between 0 and 1")
        if (
            not np.isfinite(negative_exempt_threshold)
            or not 0 <= negative_exempt_threshold <= 1
        ):
            raise ValueError("DINO negative-exempt threshold must be between 0 and 1")
        rgb, gated = _validate_arrays(rgb, mask, camera)
        raw_bool = gated > 0
        self.view_patches = None
        self.last_exempt_mask = np.zeros_like(gated, dtype=np.uint8)
        self.last_dino_prob = None
        original_count = int(np.count_nonzero(gated))
        diagnostics: dict[str, Any] = {
            "status": "skipped",
            "version": DINO_GATE_VERSION,
            "threshold": threshold,
            "negative_exempt_threshold": float(negative_exempt_threshold),
            "original_mask_pixels": original_count,
            "removed_mask_pixels": 0,
            "exempt_mask_pixels": 0,
            "crop": None,
        }
        if getattr(camera, "source", None) == "query":
            diagnostics["reason"] = "trusted_query"
            return gated, diagnostics
        if self._head is None or self._support is None:
            diagnostics["reason"] = self._fit_diagnostics.get("reason", "not_fitted")
            return gated, diagnostics
        crop = _crop_bounds(camera, self._support)
        if crop is None:
            diagnostics["reason"] = "trusted_support_outside_view"
            return gated, diagnostics

        features = self._extract_features(rgb, crop)
        x0, y0, x1, y1 = crop
        with torch.inference_mode():
            probability = torch.sigmoid(self._head(features).flatten())
            probability = probability.view(1, 1, self._grid_size, self._grid_size)
            self.view_patches = {
                "crop": np.asarray(crop),
                "image_size": np.asarray([camera.width, camera.height]),
                "scores": probability[0, 0].cpu().numpy().copy(),
                "threshold": np.asarray(threshold),
                "exempt_threshold": np.asarray(negative_exempt_threshold),
            }
            crop_prob = (
                F.interpolate(
                    probability,
                    size=(y1 - y0, x1 - x0),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                .cpu()
                .numpy()
            )
        full_prob = np.zeros((camera.height, camera.width), dtype=np.float32)
        full_prob[y0:y1, x0:x1] = crop_prob
        self.last_dino_prob = full_prob

        crop_mask = gated[y0:y1, x0:x1]
        evaluated_count = int(np.count_nonzero(crop_mask))
        crop_mask[crop_prob <= threshold] = 0
        retained_count = int(np.count_nonzero(gated))

        exempt_bool = np.zeros_like(raw_bool, dtype=bool)
        exempt_bool[y0:y1, x0:x1] = (~raw_bool[y0:y1, x0:x1]) & (
            crop_prob >= float(negative_exempt_threshold)
        )
        self.last_exempt_mask = exempt_bool.astype(np.uint8) * 255
        exempt_count = int(exempt_bool.sum())

        diagnostics.update(
            {
                "status": "ready",
                "crop": list(crop),
                "crop_pixel_fraction": (x1 - x0)
                * (y1 - y0)
                / (camera.width * camera.height),
                "evaluated_mask_pixels": evaluated_count,
                "evaluated_mask_fraction": evaluated_count / max(original_count, 1),
                "retained_mask_pixels": retained_count,
                "removed_mask_pixels": original_count - retained_count,
                "exempt_mask_pixels": exempt_count,
            }
        )
        return gated, diagnostics

    def filter_masks_batch(
        self,
        items: list[tuple[np.ndarray, np.ndarray, CameraSpec]],
        threshold: float,
        negative_exempt_threshold: float = DEFAULT_NEG_EXEMPT_THRESHOLD,
    ) -> list[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            dict[str, Any] | None,
            dict[str, Any],
        ]
    ]:
        """Batched equivalent of ``filter_mask`` across multiple supplemental views.

        Returns per-view ``(gated_u8, exempt_u8, full_prob, view_patches, diagnostics)``.
        """
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("DINO positive threshold must be between 0 and 1")
        if (
            not np.isfinite(negative_exempt_threshold)
            or not 0 <= negative_exempt_threshold <= 1
        ):
            raise ValueError("DINO negative-exempt threshold must be between 0 and 1")

        results: list[
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray | None,
                dict[str, Any] | None,
                dict[str, Any],
            ]
            | None
        ] = [None] * len(items)
        pending_idx: list[int] = []
        pending_inputs: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
        pending_meta: list[
            tuple[np.ndarray, np.ndarray, CameraSpec, tuple[int, int, int, int], int, dict[str, Any]]
        ] = []

        for idx, (rgb_in, mask_in, camera) in enumerate(items):
            rgb, gated = _validate_arrays(rgb_in, mask_in, camera)
            original_count = int(np.count_nonzero(gated))
            exempt_zero = np.zeros_like(gated, dtype=np.uint8)
            diagnostics: dict[str, Any] = {
                "status": "skipped",
                "version": DINO_GATE_VERSION,
                "threshold": threshold,
                "negative_exempt_threshold": float(negative_exempt_threshold),
                "original_mask_pixels": original_count,
                "removed_mask_pixels": 0,
                "exempt_mask_pixels": 0,
                "crop": None,
            }
            if getattr(camera, "source", None) == "query":
                diagnostics["reason"] = "trusted_query"
                results[idx] = (gated, exempt_zero, None, None, diagnostics)
                continue
            if self._head is None or self._support is None:
                diagnostics["reason"] = self._fit_diagnostics.get("reason", "not_fitted")
                results[idx] = (gated, exempt_zero, None, None, diagnostics)
                continue
            crop = _crop_bounds(camera, self._support)
            if crop is None:
                diagnostics["reason"] = "trusted_support_outside_view"
                results[idx] = (gated, exempt_zero, None, None, diagnostics)
                continue

            pending_idx.append(idx)
            pending_inputs.append((rgb, crop))
            pending_meta.append((rgb, gated, camera, crop, original_count, diagnostics))

        if pending_inputs:
            features_batch = self._extract_features_batch(pending_inputs)
            with torch.inference_mode():
                probs_batch = torch.sigmoid(self._head(features_batch)).view(
                    len(pending_inputs), 1, self._grid_size, self._grid_size
                )
            for bi, orig_idx in enumerate(pending_idx):
                _, gated, camera, crop, original_count, diagnostics = pending_meta[bi]
                raw_bool = gated > 0
                x0, y0, x1, y1 = crop
                prob_grid = probs_batch[bi : bi + 1]
                view_patches = {
                    "crop": np.asarray(crop),
                    "image_size": np.asarray([camera.width, camera.height]),
                    "scores": prob_grid[0, 0].cpu().numpy().copy(),
                    "threshold": np.asarray(threshold),
                    "exempt_threshold": np.asarray(negative_exempt_threshold),
                }
                with torch.inference_mode():
                    crop_prob = (
                        F.interpolate(
                            prob_grid,
                            size=(y1 - y0, x1 - x0),
                            mode="bilinear",
                            align_corners=False,
                        )[0, 0]
                        .cpu()
                        .numpy()
                    )
                full_prob = np.zeros((camera.height, camera.width), dtype=np.float32)
                full_prob[y0:y1, x0:x1] = crop_prob

                crop_mask = gated[y0:y1, x0:x1]
                evaluated_count = int(np.count_nonzero(crop_mask))
                crop_mask[crop_prob <= threshold] = 0
                retained_count = int(np.count_nonzero(gated))

                exempt_bool = np.zeros_like(raw_bool, dtype=bool)
                exempt_bool[y0:y1, x0:x1] = (~raw_bool[y0:y1, x0:x1]) & (
                    crop_prob >= float(negative_exempt_threshold)
                )
                exempt_u8 = exempt_bool.astype(np.uint8) * 255
                exempt_count = int(exempt_bool.sum())

                diagnostics.update(
                    {
                        "status": "ready",
                        "crop": list(crop),
                        "crop_pixel_fraction": (x1 - x0)
                        * (y1 - y0)
                        / (camera.width * camera.height),
                        "evaluated_mask_pixels": evaluated_count,
                        "evaluated_mask_fraction": evaluated_count / max(original_count, 1),
                        "retained_mask_pixels": retained_count,
                        "removed_mask_pixels": original_count - retained_count,
                        "exempt_mask_pixels": exempt_count,
                    }
                )
                results[orig_idx] = (gated, exempt_u8, full_prob, view_patches, diagnostics)

        return [item for item in results if item is not None]

    def save_patch_diagnostics(self, path: Path, *, training: bool = False) -> None:
        """Persist the evaluated grid; absent crops must never look like background."""
        arrays = self.training_patches if training else self.view_patches
        if arrays is not None:
            np.savez_compressed(path, **arrays)

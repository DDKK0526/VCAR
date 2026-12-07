"""Query and session configuration types for arbitrary-view 3DGS segmentation.

Usage:
    query = SegmentationQuery(
        query_camera_id="query_0",
        object_name="chair",
        fg_points=[[320, 240]],
    )
    config = ArbitraryViewConfig()
    building_config = ArbitraryViewConfig.for_large_building(model_up_axis="+z")
"""

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from seg_utils.camera_registry import CameraRegistry
from seg_utils.ownership import (
    DEFAULT_FOREGROUND_SHARE,
    DEFAULT_POSITIVE_VIEW_SEPARATION_DEGREES,
)


@dataclass(frozen=True)
class SegmentationQuery:
    """User prompt frozen against one explicit query camera."""

    query_camera_id: str
    object_name: str
    fg_points: list[list[int]] = field(default_factory=list)
    bg_points: list[list[int]] = field(default_factory=list)
    box: Optional[list[int]] = None
    text: Optional[str] = None

    def validate(self) -> None:
        has_text = bool(self.text and self.text.strip())
        has_spatial = bool(self.fg_points or self.bg_points or self.box)
        if not has_text and not has_spatial:
            raise ValueError("A text, point, or box prompt is required")
        if has_text and has_spatial:
            raise ValueError(
                "Text and point/box prompts cannot be mixed in one query"
            )
        if not self.object_name.strip():
            raise ValueError("object_name cannot be empty")
        if self.object_name in {".", ".."} or any(
            separator in self.object_name for separator in ("/", "\\")
        ):
            raise ValueError("object_name must be a single filesystem-safe name")


@dataclass(frozen=True)
class ArbitraryViewConfig:
    """Completion strategy and independently tunable 6-stage segmentation settings."""

    # Stage 2: View planning and artifact-aware directional curation.
    completion_strategy: str = "six_face"
    completion_views: int = 26
    model_up_axis: str = "+z"
    use_view_curation: bool = True
    sam_predicted_iou_threshold: float = 0.5
    empty_frame_threshold: float = 0.005
    empty_mask_threshold: float = 0.001

    # Spatial support & camera planning parameters.
    depth_hypotheses: int = 3
    support_radius_percentile: float = 90.0
    depth_mask_weight: float = 0.75
    planning_center_mode: str = "T"
    planning_radius_mode: str = "r"
    projection_radius_scale: float = 0.75
    target_depth_scale: float = 0.35
    use_depth_peak_guard: bool = True

    # Stage 3: DINO three-zone masks and continuous contribution voting.
    use_dino_local_positive_gate: bool = True
    dino_local_positive_threshold: float = 0.5
    dino_negative_exempt_threshold: float = 0.85
    dino_model_path: str = ""
    voting_threshold: float = 0.7

    # Stage 4: Upstream hidden-background and multi-view visual-hull filter.
    use_hidden_bg_filter: bool = True

    # Stage 5: Foreground edge refinement (ABR + joint fine-tuning + speck cleanup).
    auto_boundary_refinement: bool = True
    fg_refine_steps: int = 40
    abr_min_compression: float = 0.4
    abr_tolerance_ratio: float = 0.7
    use_speck_governance: bool = True

    # Stage 6: Two-stage background remnant cleanup (Exposure + Inpaint Contour Prune).
    use_ownership: bool = True
    ownership_min_foreground_share: float = DEFAULT_FOREGROUND_SHARE
    ownership_min_positive_view_separation_degrees: float = (
        DEFAULT_POSITIVE_VIEW_SEPARATION_DEGREES
    )
    use_inpaint_contour_prune: bool = True
    contour_prune_steps: int = 160
    use_deep_contour_cleanup: bool = True
    contour_prune_early_stop: bool = False

    # Output & service configuration.
    save_background: bool = False
    api_url: str = "http://localhost:8000"

    @classmethod
    def for_large_building(cls, **overrides: Any) -> "ArbitraryViewConfig":
        """Building preset using bidirectional ring sampling; edge refinement off by default."""
        values: dict[str, Any] = dict(
            completion_strategy="full_ring",
            completion_views=25,
            voting_threshold=0.7,
            auto_boundary_refinement=False,
        )
        values.update(overrides)
        config = cls(**values)
        config.validate()
        return config

    def validate(self) -> None:
        if self.planning_center_mode not in {"C", "T"}:
            raise ValueError("planning_center_mode must be C or T")
        if self.planning_radius_mode not in {"R", "r"}:
            raise ValueError("planning_radius_mode must be R or r")
        for name, maximum in (
            ("depth_mask_weight", 1.0),
            ("projection_radius_scale", 3.0),
            ("target_depth_scale", 2.0),
            ("ownership_min_foreground_share", 1.0),
            ("ownership_min_positive_view_separation_degrees", 180.0),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0.0 <= float(value) <= maximum
            ):
                raise ValueError(f"{name} must be finite and between 0 and {maximum}")

        for bool_field in (
            "use_depth_peak_guard",
            "use_view_curation",
            "use_dino_local_positive_gate",
            "use_hidden_bg_filter",
            "auto_boundary_refinement",
            "use_speck_governance",
            "use_ownership",
            "use_inpaint_contour_prune",
            "use_deep_contour_cleanup",
            "contour_prune_early_stop",
            "save_background",
        ):
            if not isinstance(getattr(self, bool_field), bool):
                raise ValueError(f"{bool_field} must be a boolean")

        if self.completion_strategy not in {"six_face", "full_ring"}:
            raise ValueError("completion_strategy must be six_face or full_ring")
        if self.model_up_axis not in {"+x", "-x", "+y", "-y", "+z", "-z"}:
            raise ValueError("model_up_axis must be a signed x/y/z axis")

        for thresh_field in (
            "dino_local_positive_threshold",
            "dino_negative_exempt_threshold",
            "voting_threshold",
            "sam_predicted_iou_threshold",
            "abr_tolerance_ratio",
            "empty_frame_threshold",
            "empty_mask_threshold",
        ):
            val = getattr(self, thresh_field)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or not 0.0 <= float(val) <= 1.0
            ):
                raise ValueError(f"{thresh_field} must be a finite number between 0 and 1")

        if not isinstance(self.dino_model_path, str):
            raise ValueError("dino_model_path must be a string")
        if self.use_dino_local_positive_gate and self.completion_views == 0:
            raise ValueError(
                "DINO local foreground checking requires completion views; "
                "enable completion or disable use_dino_local_positive_gate"
            )
        if self.completion_strategy == "full_ring" and self.completion_views != 25:
            raise ValueError("The full-ring strategy requires 25 merged SAM views")
        if (
            isinstance(self.completion_views, bool)
            or not isinstance(self.completion_views, int)
            or not 0 <= self.completion_views <= 64
        ):
            raise ValueError("completion_views must be between 0 and 64")
        if 0 < self.completion_views < 6:
            raise ValueError(
                "completion_views must be 0 or at least 6 for the six-face path"
            )
        if (
            isinstance(self.depth_hypotheses, bool)
            or not isinstance(self.depth_hypotheses, int)
            or not 1 <= self.depth_hypotheses <= 8
        ):
            raise ValueError("depth_hypotheses must be between 1 and 8")
        if (
            isinstance(self.fg_refine_steps, bool)
            or not isinstance(self.fg_refine_steps, int)
            or not 0 <= self.fg_refine_steps <= 240
        ):
            raise ValueError("fg_refine_steps must be an integer between 0 and 240")
        if (
            isinstance(self.contour_prune_steps, bool)
            or not isinstance(self.contour_prune_steps, int)
            or not 0 <= self.contour_prune_steps <= 320
        ):
            raise ValueError("contour_prune_steps must be an integer between 0 and 320")
        if (
            isinstance(self.abr_min_compression, bool)
            or not isinstance(self.abr_min_compression, (int, float))
            or not 0.0 < float(self.abr_min_compression) <= 1.0
        ):
            raise ValueError("abr_min_compression must be in the interval (0, 1]")
        if (
            isinstance(self.support_radius_percentile, bool)
            or not isinstance(self.support_radius_percentile, (int, float))
            or not 0.0 < float(self.support_radius_percentile) <= 100.0
        ):
            raise ValueError(
                "support_radius_percentile must be in the interval (0, 100]"
            )
        parsed_api_url = urlparse(self.api_url)
        if parsed_api_url.scheme not in {"http", "https"} or not parsed_api_url.netloc:
            raise ValueError("api_url must be an absolute HTTP(S) URL")
        if parsed_api_url.query or parsed_api_url.fragment:
            raise ValueError("api_url cannot contain a query string or fragment")


@dataclass
class SegmentationSession:
    """Runtime state shared by arbitrary-view pipeline stages."""

    ctx: Any
    query: SegmentationQuery
    cameras: CameraRegistry
    output_dir: Path
    config: ArbitraryViewConfig
    object_support: Any = None
    dino_provider: Any = None

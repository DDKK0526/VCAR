"""Query and session types for the arbitrary-view segmentation pipeline."""

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from seg_utils.camera_registry import CameraRegistry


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
    """Completion strategy and independently tunable segmentation settings."""

    voting_method: str = "continuous"
    voting_threshold: float = 0.7
    use_3d_connectivity: bool = True
    core_min_positive_views: int = 4
    core_min_view_separation_degrees: float = 45.0
    connectivity_scale_multiplier: float = 1.2
    completion_views: int = 32
    depth_hypotheses: int = 3
    sam_predicted_iou_threshold: float = 0.5
    abr_min_compression: float = 0.2
    abr_tolerance_ratio: float = 0.2
    empty_frame_threshold: float = 0.005
    empty_mask_threshold: float = 0.001
    support_radius_percentile: float = 90.0
    depth_mask_weight: float = 0.75
    planning_center_mode: str = "T"
    planning_radius_mode: str = "r"
    projection_radius_scale: float = 0.75
    target_depth_scale: float = 0.35
    use_depth_peak_guard: bool = True
    save_background: bool = False
    api_url: str = "http://localhost:8000"
    completion_strategy: str = "six_face"
    model_up_axis: str = "+z"
    auto_boundary_refinement: bool = False
    # None restores the historical coupling when reading an older configuration.
    use_rendered_query_votes: Optional[bool] = None
    use_full_scene_background_veto: bool = False
    # Optional Query-trained identity check for supplemental foreground votes.
    use_dino_local_positive_gate: bool = True
    dino_local_positive_threshold: float = 0.5
    dino_model_path: str = ""

    def __post_init__(self) -> None:
        if self.use_rendered_query_votes is None:
            object.__setattr__(self, "use_rendered_query_votes", self.use_full_scene_background_veto)

    @classmethod
    def for_large_building(cls, **overrides: Any) -> "ArbitraryViewConfig":
        """Building evidence with ring/six-face sampling; ABR stays independent."""
        values = dict(
            completion_strategy="full_ring",
            completion_views=25,
            voting_threshold=1.0 if overrides.get("voting_method", "continuous") == "three_state" else 0.7,
            use_full_scene_background_veto=True,
        )
        values.update(overrides)
        config = cls(**values)
        config.validate()
        return config

    def validate(self) -> None:
        if self.voting_method not in {"three_state", "continuous"}:
            raise ValueError("voting_method must be three_state or continuous")
        # Query-only runs bypass voting; a default method must not disable that workflow.
        if self.planning_center_mode not in {"C", "T"}:
            raise ValueError("planning_center_mode must be C or T")
        if self.planning_radius_mode not in {"R", "r"}:
            raise ValueError("planning_radius_mode must be R or r")
        for name, maximum in (("depth_mask_weight", 1.0),
                              ("projection_radius_scale", 3.0),
                              ("target_depth_scale", 2.0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= maximum:
                raise ValueError(f"{name} must be finite and between 0 and {maximum}")
        if not isinstance(self.use_depth_peak_guard, bool):
            raise ValueError("use_depth_peak_guard must be a boolean")
        if self.completion_strategy not in {"six_face", "full_ring"}:
            raise ValueError("completion_strategy must be six_face or full_ring")
        if self.model_up_axis not in {"+x", "-x", "+y", "-y", "+z", "-z"}:
            raise ValueError("model_up_axis must be a signed x/y/z axis")
        if not isinstance(self.auto_boundary_refinement, bool):
            raise ValueError("auto_boundary_refinement must be a boolean")
        if not isinstance(self.use_3d_connectivity, bool):
            raise ValueError("use_3d_connectivity must be a boolean")
        if not isinstance(self.use_full_scene_background_veto, bool):
            raise ValueError("use_full_scene_background_veto must be a boolean")
        if not isinstance(self.use_rendered_query_votes, bool):
            raise ValueError("use_rendered_query_votes must be a boolean")
        if not isinstance(self.use_dino_local_positive_gate, bool):
            raise ValueError("use_dino_local_positive_gate must be a boolean")
        if (
            isinstance(self.dino_local_positive_threshold, bool)
            or not isinstance(self.dino_local_positive_threshold, (int, float))
            or not 0.0 <= self.dino_local_positive_threshold <= 1.0
        ):
            raise ValueError(
                "dino_local_positive_threshold must be a finite number between 0 and 1"
            )
        if not isinstance(self.dino_model_path, str):
            raise ValueError("dino_model_path must be a string")
        if self.use_dino_local_positive_gate and self.completion_views == 0:
            raise ValueError(
                "DINO local foreground checking requires completion views; "
                "enable completion or disable use_dino_local_positive_gate"
            )
        if self.completion_strategy == "full_ring" and self.completion_views != 25:
            raise ValueError("The full-ring baseline requires 25 merged SAM views")
        if not 0.0 <= self.voting_threshold <= 1.0:
            raise ValueError("voting_threshold must be between 0 and 1")
        if (
            isinstance(self.core_min_positive_views, bool)
            or not isinstance(self.core_min_positive_views, int)
            or not 1 <= self.core_min_positive_views <= 64
        ):
            raise ValueError(
                "core_min_positive_views must be an integer between 1 and 64"
            )
        if not 0.0 <= self.core_min_view_separation_degrees <= 180.0:
            raise ValueError(
                "core_min_view_separation_degrees must be between 0 and 180"
            )
        if not 0.1 <= self.connectivity_scale_multiplier <= 5.0:
            raise ValueError(
                "connectivity_scale_multiplier must be between 0.1 and 5"
            )
        if not 0 <= self.completion_views <= 64:
            raise ValueError("completion_views must be between 0 and 64")
        if 0 < self.completion_views < 6:
            raise ValueError(
                "completion_views must be 0 or at least 6 for the six-face path"
            )
        if not 1 <= self.depth_hypotheses <= 8:
            raise ValueError("depth_hypotheses must be between 1 and 8")
        if not 0.0 <= self.sam_predicted_iou_threshold <= 1.0:
            raise ValueError(
                "sam_predicted_iou_threshold must be between 0 and 1"
            )
        if not 0.0 < self.abr_min_compression <= 1.0:
            raise ValueError("abr_min_compression must be in the interval (0, 1]")
        if not 0.0 <= self.abr_tolerance_ratio <= 1.0:
            raise ValueError("abr_tolerance_ratio must be between 0 and 1")
        if not 0.0 <= self.empty_frame_threshold <= 1.0:
            raise ValueError("empty_frame_threshold must be between 0 and 1")
        if not 0.0 <= self.empty_mask_threshold <= 1.0:
            raise ValueError("empty_mask_threshold must be between 0 and 1")
        if not 0.0 < self.support_radius_percentile <= 100.0:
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

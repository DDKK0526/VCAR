"""Viser controller for arbitrary-view 3DGS segmentation.

By default, navigation combines Viser's browser-side WebGL Gaussian renderer
with an authoritative server refinement: local splats remain fluid while the
camera moves, then a high-resolution full-SH gsplat image replaces them after
the camera settles. Freezing uses the same authoritative server renderer. Pure
browser and fully streamed server modes remain available explicitly.

Interaction:
    - W/S, A/D, Q/E: move along the current camera's forward, right, and up axes.
    - Mouse drag: rotate the first-person camera; mouse input does not translate
      or dolly the view.
    - Freeze View: capture the current camera for segmentation.
    - Click: add a point in the selected prompt mode.
    - Shift + drag: draw a box while the Box prompt mode is selected.
    - After segmentation: freely explore or switch between both 3DGS models.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
import threading
import traceback
from typing import Any

import cv2
import numpy as np
import viser
import torch

from seg_utils.arbitrary_pipeline import (
    ArbitraryPostprocessState,
    apply_arbitrary_boundary_refinement,
    remove_arbitrary_boundary_refinement,
    run_arbitrary_view_pipeline,
    update_arbitrary_voting_threshold,
    update_arbitrary_connectivity,
)
from seg_utils.continuous_voting import METHOD_LABELS
from seg_utils.camera_types import CameraSpec
from seg_utils.viser_planning import PlanningPanel
from seg_utils.viser_query import QueryPanel
from seg_utils.viser_diagnostics import DiagnosticsPanel, SCENES
from seg_utils.result_diagnostics import diagnostic_selection, DisplaySelection
from seg_utils.dino_runtime import DinoModelProvider, format_dino_status
from seg_utils.experiment_run import write_run_state
from seg_utils.pipeline import SegmentationContext
from seg_utils.session import ArbitraryViewConfig, SegmentationQuery
from seg_utils.viser_client import (
    UP_AXIS_CHOICES,
    create_vcar_viser_server,
    set_client_navigation_speeds,
)
from seg_utils.viser_rendering import (
    BrowserSplatData,
    GaussianSceneRenderer,
    InteractiveViewerConfig,
    LiveRenderWorker,
    SceneTransform,
    ViewerCameraState,
)


PROMPT_NAVIGATE = "Navigate"
PROMPT_FOREGROUND = "Foreground point"
PROMPT_BACKGROUND = "Background point"
PROMPT_BOX = "Box"
PROMPT_MODES = (
    PROMPT_NAVIGATE,
    PROMPT_FOREGROUND,
    PROMPT_BACKGROUND,
    PROMPT_BOX,
)
SCENE_ORIGINAL = "original"
SCENE_RESULT = "result"
BACKGROUND_CHOICES = ("White", "Black")


@dataclass
class ClientSession:
    """Per-browser state for one frozen query and its annotations."""

    client: viser.ClientHandle
    scene_transform: SceneTransform
    worker: LiveRenderWorker | None = None
    navigation_renderer: str = "server"
    map_frame: viser.FrameHandle | None = None
    browser_splats: viser.GaussianSplatHandle | None = None
    browser_splat_generation: int = 0
    browser_scene_cache: dict = field(default_factory=dict)
    display_selection: DisplaySelection | None = None
    render_generation: int = 0
    settled_image_visible: bool = False
    camera_ready: bool = False
    up_axis: str = "+z"
    background_color: str = "white"
    frozen: bool = False
    planning: Any = None
    query_panel: Any = None
    diagnostics: Any = None
    query_background_color: str = "white"
    query_up_axis: str = "+z"
    busy: bool = False
    frozen_viewer_camera: ViewerCameraState | None = None
    query_camera: CameraSpec | None = None
    query_image: np.ndarray | None = None
    result_path: str | None = None
    postprocess_state: ArbitraryPostprocessState | None = None
    abr_applied: bool = False
    voting_ui_method: str = "continuous"
    voting_thresholds: dict[str, float] = field(default_factory=lambda: {"three_state": 0.7, "continuous": 0.7})
    active_scene: str = SCENE_ORIGINAL
    foreground_points: list[list[int]] = field(default_factory=list)
    background_points: list[list[int]] = field(default_factory=list)
    box: list[int] | None = None
    handles: dict[str, Any] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)


class InteractiveSegmentationViewer:
    """Independent Viser application for arbitrary-view segmentation."""

    def __init__(
        self,
        ctx: SegmentationContext,
        host: str = "0.0.0.0",
        port: int = 8080,
        sam_api_url: str = "http://localhost:8000",
        output_path: str | Path | None = None,
        viewer_config: InteractiveViewerConfig | None = None,
        dino_model_path: str = "",
        analysis_port: int = 8081,
        spatial_port: int = 8082,
    ) -> None:
        if not hasattr(viser.SceneApi, "on_click") or not hasattr(
            viser.SceneApi, "on_rect_select"
        ):
            raise RuntimeError("This viewer requires viser >= 1.1.0")

        self.ctx = ctx
        self.config = viewer_config or InteractiveViewerConfig()
        self.config.validate()
        self.renderer = GaussianSceneRenderer(ctx)
        self.base_scene_transform = SceneTransform.from_bounds(self.renderer.bounds)
        self.sam_api_url = sam_api_url.rstrip("/")
        self.dino_model_path = dino_model_path
        self.dino_provider = DinoModelProvider()
        self._dino_preload_lock = threading.Lock()
        self._analysis_lock = threading.Lock()
        self._analysis_server = None
        self._analysis_host = host
        self._analysis_port = analysis_port
        self._spatial_port = spatial_port
        self.output_path = (
            Path(output_path or Path(ctx.ply_path).parent).expanduser().resolve()
        )
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.sessions: dict[int, ClientSession] = {}
        self.sessions_lock = threading.Lock()

        self.server, self._viser_client_build = create_vcar_viser_server(
            host=host,
            port=port,
            label="VCAR Interactive Viewer",
        )
        # Navigation always lives in a fixed +Z-up Viewer world. The selected
        # model axis is mapped into this world by each client's /vcar/map frame.
        self.server.scene.set_up_direction("+z")
        self.server.initial_camera.position = (2.5, 0.0, 0.8)
        self.server.initial_camera.look_at = (0.0, 0.0, 0.0)
        self.server.initial_camera.up = (0.0, 0.0, 1.0)
        self.server.initial_camera.fov = float(np.deg2rad(50.0))
        self.server.initial_camera.near = 0.01
        self.server.initial_camera.far = 100.0
        self.server.on_client_connect(self._on_client_connect)
        self.server.on_client_disconnect(self._on_client_disconnect)

    def run(self) -> None:
        """Block while the Viser server is running."""
        try:
            self.server.sleep_forever()
        finally:
            if self._analysis_server is not None:
                self._analysis_server.close()

    def _open_analysis(self, session, directory):
        """用户显式请求时才启动分析页面，不进入导航渲染锁。"""
        if directory is None or session.busy:
            return
        try:
            with self._analysis_lock:
                if self._analysis_server is None:
                    from seg_utils.analysis_viewer import start_analysis_server
                    self._analysis_server = start_analysis_server(
                        self.output_path, host=self._analysis_host,
                        port=self._analysis_port, spatial_port=self._spatial_port,
                    )
            from seg_utils.viser_client import open_analysis_page
            open_analysis_page(session.client, self._analysis_server.port, str(directory))
        except Exception as error:
            self._notify_error(session, f"Could not open analysis: {error}")

    def _on_client_connect(self, client: viser.ClientHandle) -> None:
        scene_transform = self.base_scene_transform.with_model_up_axis(
            self.config.up_axis
        )
        session = ClientSession(
            client=client,
            scene_transform=scene_transform,
            navigation_renderer=self.config.navigation_renderer,
            up_axis=self.config.up_axis,
            background_color=self.config.background_color,
        )
        with self.sessions_lock:
            self.sessions[client.client_id] = session

        session.map_frame = client.scene.add_frame(
            "/vcar/map",
            show_axes=False,
            wxyz=scene_transform.model_to_viewer_wxyz,
        )
        self._build_gui(session)

        worker = LiveRenderWorker(
            renderer=self.renderer,
            scene_transform=session.scene_transform,
            config=self.config,
            publish=lambda generation, image, settled: self._publish_live_image(
                session, generation, image, settled
            ),
            report_error=lambda error: self._report_render_error(session, error),
            settled_only=session.navigation_renderer == "hybrid",
            background_rgb=_background_rgb(session.background_color),
        )
        session.worker = worker
        worker.start()
        self._register_callbacks(session)
        set_client_navigation_speeds(
            client,
            float(session.handles["movement_speed"].value),
            float(session.handles["rotation_speed"].value),
        )
        if self._uses_browser_splats(session.navigation_renderer):
            self._initialize_browser_navigation(session)

    def _on_client_disconnect(self, client: viser.ClientHandle) -> None:
        with self.sessions_lock:
            session = self.sessions.pop(client.client_id, None)
        if session is not None:
            if session.worker is not None:
                session.worker.stop()
            if session.query_panel is not None:
                session.query_panel.close()

    def _build_gui(self, session: ClientSession) -> None:
        client = session.client
        client.gui.set_panel_label("VCAR Interactive Segmentation")
        client.gui.configure_theme(
            control_layout="collapsible",
            control_width="large",
            dark_mode=True,
            show_share_button=False,
            brand_color=(66, 133, 244),
        )
        client.gui.add_markdown(
            "Use **W/S**, **A/D**, and **Q/E** to move along the current "
            "camera's forward/back, left/right, and down/up axes. Drag with "
            "any mouse button to look around in first person; mouse input "
            "only rotates the view. Freeze the view before annotating."
        )

        client.gui.add_markdown("### Navigation speeds")
        up_axis = client.gui.add_dropdown(
            "Map up axis",
            options=UP_AXIS_CHOICES,
            initial_value=self.config.up_axis,
            disabled=True,
            hint=(
                "Rotate the model so this signed model axis points upward "
                "in the fixed Viewer world."
            ),
        )
        background_color = client.gui.add_dropdown(
            "Background color",
            options=BACKGROUND_CHOICES,
            initial_value=self.config.background_color.capitalize(),
            disabled=True,
            hint="Use the same background for moving and settled renders.",
        )
        movement_speed = client.gui.add_slider(
            "Movement speed",
            min=0.1,
            max=5.0,
            step=0.1,
            initial_value=1.0,
            hint=("Scales camera-local W/A/S/D/Q/E movement in Navigate mode."),
        )
        rotation_speed = client.gui.add_slider(
            "Rotation speed",
            min=0.1,
            max=3.0,
            step=0.1,
            initial_value=1.0,
            hint=(
                "Scales stable horizontal yaw and vertical pitch; rotation "
                "never rolls the camera."
            ),
        )

        with client.gui.add_folder("Segmentation", expand_by_default=True):
            freeze_button = client.gui.add_button(
                "Freeze View",
                color="blue",
                hint="Capture the current browser camera as the query view.",
            )
            resume_button = client.gui.add_button(
                "Resume Navigation",
                visible=False,
                hint="Clear the frozen query and continue roaming.",
            )

            prompt_mode = client.gui.add_dropdown(
                "Interaction mode",
                options=PROMPT_MODES,
                initial_value=PROMPT_NAVIGATE,
            )
            client.gui.add_markdown(
                "Point mode: click the image. Box mode: hold **Shift** and "
                "drag a rectangle. Spatial prompts and text prompts cannot "
                "be mixed in one run."
            )
            annotation_status = client.gui.add_markdown(
                "Foreground points: 0  \nBackground points: 0  \nBox: none"
            )
            text_prompt = client.gui.add_text(
                "Text prompt",
                initial_value="",
                hint="Leave empty when using point or box prompts.",
            )
            object_name = client.gui.add_text(
                "Object name",
                initial_value="object",
            )
            session.query_panel = QueryPanel(self, session)
            clear_button = session.query_panel.clear
            explore_original_button = client.gui.add_button(
                "Explore Original 3DGS",
                visible=False,
            )
            explore_result_button = client.gui.add_button(
                "Explore Segmented 3DGS",
                visible=False,
            )

            session.planning = PlanningPanel(self, session)

            with client.gui.add_folder("Completion & mask quality", expand_by_default=False):
                client.gui.add_markdown(
                    "### Segmentation settings  \n"
                    "Segment and Rerun segmentation automatically prepare the current camera plan."
                )
                segmentation_preset = client.gui.add_dropdown(
                    "Segmentation preset",
                    options=("General (six-face)", "Large building (rendered evidence)"),
                    initial_value="General (six-face)",
                )
                preset_hint = client.gui.add_markdown(
                    "General: coarse-model six-face completion; ABR is applied manually."
                )
                enable_completion = client.gui.add_checkbox(
                    "Enable completion",
                    initial_value=True,
                )
                completion_views = client.gui.add_slider(
                    "Six-face SAM frames (including query)",
                    min=6,
                    max=64,
                    step=1,
                    initial_value=32,
                )
                use_dino_local_positive_gate = client.gui.add_checkbox(
                    "DINO local foreground check",
                    initial_value=True,
                    hint=(
                        "Use the Query appearance to check supplemental foreground. "
                        "Available with completion in either preset."
                    ),
                )
                dino_local_positive_threshold = client.gui.add_slider(
                    "DINO foreground threshold",
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    initial_value=0.5,
                    hint=(
                        "Higher values remove more uncertain foreground evidence. "
                        "Changes require Rerun segmentation."
                    ),
                )
                dino_status = client.gui.add_markdown('DINO: enabled by default; freezing prepares CPU weights, Segment warms the GPU.')
                dino_prepare = client.gui.add_button('Prepare / retry DINO')
                use_rendered_query_votes = client.gui.add_checkbox(
                    'Rendered Query votes (three-state)', initial_value=False,
                    hint='Three-state only. Continuous voting always uses full-scene Query contributions; background veto stays independent.')
                use_full_scene_background_veto = client.gui.add_checkbox(
                    'Multi-view background veto', initial_value=False,
                    hint='Extra full-scene render + SAM pass; independent of Query voting.')
                sam_predicted_iou_threshold = client.gui.add_slider(
                    "SAM predicted-IoU threshold",
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    initial_value=0.5,
                )
                save_background = client.gui.add_checkbox(
                    "Save background model",
                    initial_value=False,
                )
                api_url = client.gui.add_text(
                    "SAM API URL",
                    initial_value=self.sam_api_url,
                )

            with client.gui.add_folder("Voting", expand_by_default=False):
                client.gui.add_markdown(
                    "Update voting reuses saved evidence and resets connectivity and ABR. "
                    "The result then equals Voting: Saved. First switch on an older result may render "
                    "missing contributions once; it does not rerun SAM or DINO."
                )
                voting_method = client.gui.add_dropdown(
                    "Voting method", options=tuple(METHOD_LABELS.values()),
                    initial_value=METHOD_LABELS["continuous"],
                    hint="Continuous aggregates visible contributions over the whole coarse pool; the score is not a probability.",
                )
                voting_threshold = client.gui.add_slider(
                    "Multi-view voting threshold",
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    initial_value=0.7,
                )
                update_voting_button = client.gui.add_button(
                    "Update voting", color="blue", disabled=True,
                )
                voting_status = client.gui.add_markdown("No applied voting threshold yet.")
            with client.gui.add_folder("3D Connectivity", expand_by_default=False):
                use_3d_connectivity = client.gui.add_checkbox(
                    "Enable 3D connectivity", initial_value=True,
                    hint="Applies on Segment or Update connectivity. Uncheck and update to restore Voting: Saved.",
                )
                client.gui.add_markdown(
                    "Only Voting: Saved enters connectivity; Unknown is not grown into foreground. "
                    "Update uses the last applied voting threshold, ignoring pending edits in Voting."
                )
                core_min_positive_views = client.gui.add_slider(
                    "Core minimum positive views",
                    min=1,
                    max=64,
                    step=1,
                    initial_value=4,
                    hint=(
                        "With a value of 1, angular separation is not required for the core."
                    ),
                )
                core_min_view_separation = client.gui.add_slider(
                    "Core minimum view separation (deg)",
                    min=0.0,
                    max=180.0,
                    step=5.0,
                    initial_value=45.0,
                )
                connectivity_scale_multiplier = client.gui.add_slider(
                    "Connectivity radius / Gaussian scale",
                    min=0.1,
                    max=5.0,
                    step=0.1,
                    initial_value=1.2,
                )
                update_connectivity_button = client.gui.add_button(
                    "Update connectivity", color="blue", disabled=True,
                )
                connectivity_status = client.gui.add_markdown("No completed result yet.")

            with client.gui.add_folder("ABR refinement", expand_by_default=False):
                client.gui.add_markdown("### ABR boundary refinement")
                abr_min_compression = client.gui.add_slider(
                    "ABR minimum compression",
                    min=0.01,
                    max=1.0,
                    step=0.01,
                    initial_value=0.2,
                )
                abr_tolerance_ratio = client.gui.add_slider(
                    "ABR overflow tolerance",
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    initial_value=0.2,
                )
                auto_boundary_refinement = client.gui.add_checkbox(
                    "Apply ABR after segmentation", initial_value=False,
                )

            with client.gui.add_folder("Saved evidence adjustments", expand_by_default=False):
                client.gui.add_markdown(
                    "Voting and ABR actions reuse saved evidence without calling "
                    "SAM. **Rerun segmentation** automatically prepares the current plan, reuses Query evidence, "
                    "and reruns completion SAM. Updating voting "
                    "and 3D connectivity removes ABR; reapplying ABR starts from "
                    "the uncompressed voting result. DINO settings require a "
                    "new segmentation run; cached voting retains its saved check."
                )
                update_abr_button = client.gui.add_button(
                    "Apply / update ABR",
                    color="blue",
                    disabled=True,
                )
                remove_abr_button = client.gui.add_button(
                    "Remove ABR",
                    disabled=True,
                )

            segment_button = client.gui.add_button("Segment", color="green", disabled=True)
            rerun_segmentation_button = client.gui.add_button(
                "Rerun segmentation", color="green", disabled=True,
                hint="Reuse the saved Query, prepare the current settings, and rerun completion in a new experiment.",
            )
            session.planning.return_query = client.gui.add_button(
                "Return to frozen Query", disabled=True, visible=False,
            )
            session.diagnostics = DiagnosticsPanel(self, session)

        status = client.gui.add_markdown(
            "**State:** Navigating  \nMove to the desired view, then press "
            "**Freeze View**."
        )
        session.handles = {
            "freeze": freeze_button,
            "resume": resume_button,
            "prompt_mode": prompt_mode,
            "annotation_status": annotation_status,
            "clear": clear_button,
            "text_prompt": text_prompt,
            "object_name": object_name,
            "segment": segment_button,
            "explore_original": explore_original_button,
            "explore_result": explore_result_button,
            "up_axis": up_axis,
            "background_color": background_color,
            "movement_speed": movement_speed,
            "rotation_speed": rotation_speed,
            "voting_method": voting_method,
            "voting_threshold": voting_threshold,
            "voting_status": voting_status,
            "use_3d_connectivity": use_3d_connectivity,
            "connectivity_status": connectivity_status,
            "core_min_positive_views": core_min_positive_views,
            "core_min_view_separation": core_min_view_separation,
            "connectivity_scale_multiplier": connectivity_scale_multiplier,
            "enable_completion": enable_completion,
            "segmentation_preset": segmentation_preset,
            "preset_hint": preset_hint,
            "auto_boundary_refinement": auto_boundary_refinement,
            "completion_views": completion_views,
            "use_dino_local_positive_gate": use_dino_local_positive_gate,
            "dino_local_positive_threshold": dino_local_positive_threshold,
            "sam_predicted_iou_threshold": sam_predicted_iou_threshold,
            "use_rendered_query_votes": use_rendered_query_votes,
            "use_full_scene_background_veto": use_full_scene_background_veto,
            "dino_status": dino_status,
            "dino_prepare": dino_prepare,
            "save_background": save_background,
            "abr_min_compression": abr_min_compression,
            "abr_tolerance_ratio": abr_tolerance_ratio,
            "api_url": api_url,
            "update_voting": update_voting_button,
            "update_connectivity": update_connectivity_button,
            "rerun_segmentation": rerun_segmentation_button,
            "update_abr": update_abr_button,
            "remove_abr": remove_abr_button,
            "status": status,
        }
        self._sync_completion_controls_unlocked(session)
        session.planning.sync()

    def _register_callbacks(self, session: ClientSession) -> None:
        client = session.client
        handles = session.handles

        @handles["voting_method"].on_update
        def _(_) -> None:
            with session.lock:
                method = next(key for key, label in METHOD_LABELS.items()
                              if label == handles["voting_method"].value)
                if method != session.voting_ui_method:
                    session.voting_thresholds[session.voting_ui_method] = float(handles["voting_threshold"].value)
                    session.voting_ui_method = method
                    handles["voting_threshold"].value = session.voting_thresholds[method]
                handles["voting_threshold"].label = (
                    "Foreground contribution share" if method == "continuous" else "Multi-view voting threshold")

        @handles["segmentation_preset"].on_update
        def _(_) -> None:
            with session.lock:
                building = handles["segmentation_preset"].value.startswith("Large building")
                handles["enable_completion"].value = True
                handles["enable_completion"].disabled = building
                handles["completion_views"].value = 25 if building else 32
                handles["completion_views"].disabled = building
                handles["completion_views"].label = (
                    "Building SAM frames (including query)" if building else "Six-face SAM frames (including query)"
                )
                session.voting_thresholds["three_state"] = 1.0 if building else 0.7
                if session.voting_ui_method == "three_state":
                    handles["voting_threshold"].value = session.voting_thresholds["three_state"]
                handles["use_rendered_query_votes"].value = building
                handles["use_full_scene_background_veto"].value = building
                handles["auto_boundary_refinement"].value = False
                handles["abr_min_compression"].value = 0.2
                handles["abr_tolerance_ratio"].value = 0.2
                handles["core_min_positive_views"].value = 4
                handles["use_3d_connectivity"].value = True
                handles["core_min_view_separation"].value = 45.0
                handles["connectivity_scale_multiplier"].value = 1.2
                handles["sam_predicted_iou_threshold"].value = 0.5
                handles["preset_hint"].content = (
                    "Large building: rendered Query evidence, coarse-model completion, "
                    "and full-scene visible background checks. "
                    "Uses **Map up axis**; elevated queries fall back to six faces. "
                    "Defaults: 25 views, three-state threshold 1.0, continuous threshold 0.7, ABR off. Changes require **Rerun segmentation**."
                    if building else
                    "General: coarse-model six-face completion; ABR is applied manually."
                )
                self._sync_completion_controls_unlocked(session)

        def update_completion_controls(_) -> None:
            with session.lock:
                self._sync_completion_controls_unlocked(session)

        handles["enable_completion"].on_update(update_completion_controls)
        handles["use_dino_local_positive_gate"].on_update(update_completion_controls)
        handles["use_dino_local_positive_gate"].on_update(lambda _: self._prepare_dino(session))
        handles["dino_prepare"].on_click(lambda _: self._prepare_dino(session, explicit=True))

        @client.camera.on_update
        def _(camera: viser.CameraHandle) -> None:
            with session.lock:
                camera_state = ViewerCameraState.capture(camera)
                if not session.camera_ready:
                    session.camera_ready = True
                    self._sync_navigation_controls_unlocked(session)
                if session.frozen or session.busy or session.worker is None:
                    return
                navigation_renderer = session.navigation_renderer
                restore_browser_preview = (
                    navigation_renderer == "hybrid" and session.settled_image_visible
                )
                if restore_browser_preview:
                    session.settled_image_visible = False
                if navigation_renderer in {"hybrid", "server"}:
                    generation = session.worker.submit(camera_state)
                    if generation is not None:
                        session.render_generation = generation
            if restore_browser_preview:
                self._show_browser_preview(session)

        @handles["freeze"].on_click
        def _(_) -> None:
            self._freeze_view(session)

        @handles["resume"].on_click
        def _(_) -> None:
            self._resume_navigation(session)

        @handles["clear"].on_click
        def _(_) -> None:
            self._clear_prompts(session)

        def update_navigation_speeds(_) -> None:
            set_client_navigation_speeds(
                session.client,
                float(handles["movement_speed"].value),
                float(handles["rotation_speed"].value),
            )

        handles["movement_speed"].on_update(update_navigation_speeds)
        handles["rotation_speed"].on_update(update_navigation_speeds)

        @handles["up_axis"].on_update
        def _(_) -> None:
            self._change_up_axis(session, str(handles["up_axis"].value))

        @handles["background_color"].on_update
        def _(_) -> None:
            self._change_background_color(
                session,
                str(handles["background_color"].value).lower(),
            )

        @handles["segment"].on_click
        def _(_) -> None:
            self._run_segmentation(session)

        @handles["rerun_segmentation"].on_click
        def _(_) -> None:
            self._run_segmentation(session, reuse_saved_query=True)

        @handles["update_voting"].on_click
        def _(_) -> None:
            self._run_result_postprocess(session, "voting")

        @handles["update_connectivity"].on_click
        def _(_) -> None:
            self._run_result_postprocess(session, "connectivity")

        @handles["update_abr"].on_click
        def _(_) -> None:
            self._run_result_postprocess(session, "abr")

        @handles["remove_abr"].on_click
        def _(_) -> None:
            self._run_result_postprocess(session, "remove_abr")

        @handles["explore_original"].on_click
        def _(_) -> None:
            self._switch_interactive_scene(session, SCENE_ORIGINAL)

        @handles["explore_result"].on_click
        def _(_) -> None:
            self._switch_interactive_scene(session, SCENE_RESULT)

        session.planning.bind_callbacks()
        session.query_panel.bind_callbacks()

        @client.scene.on_click()
        def _(event: viser.SceneClickEvent) -> None:
            self._handle_point_prompt(session, event.screen_pos)

        @client.scene.on_rect_select(modifier="shift")
        def _(event: viser.SceneRectSelectEvent) -> None:
            self._handle_box_prompt(
                session,
                event.screen_min,
                event.screen_max,
            )

    def _publish_live_image(
        self,
        session: ClientSession,
        generation: int,
        image: np.ndarray,
        settled: bool,
    ) -> None:
        with session.lock:
            if (
                session.frozen
                or session.busy
                or generation != session.render_generation
            ):
                return
            navigation_renderer = session.navigation_renderer
            browser_splats = session.browser_splats
            if navigation_renderer == "browser":
                return
            if navigation_renderer == "hybrid":
                if not settled or browser_splats is None:
                    return
                session.settled_image_visible = True
            quality = (
                self.config.final_jpeg_quality if settled else self.config.jpeg_quality
            )
            # Keep the generation check and client message batch under the
            # same session lock. Otherwise a newer camera event could land
            # between them and let an old full-resolution frame win the race.
            with session.client.atomic():
                if navigation_renderer == "hybrid" and browser_splats is not None:
                    browser_splats.visible = False
                session.client.scene.set_background_image(
                    image,
                    format="jpeg",
                    jpeg_quality=quality,
                )

    def _initialize_browser_navigation(self, session: ClientSession) -> None:
        """Install the original model as a client-local WebGL splat scene."""
        self._set_status(
            session,
            "**State:** Loading browser WebGL preview...",
        )
        try:
            self.renderer.set_ply_path(self.renderer.original_ply_path)
            data = self._replace_browser_splats(session, visible=True)
            self._show_browser_preview(session)
        except Exception as error:
            traceback.print_exception(error)
            with session.lock:
                session.navigation_renderer = "server"
                camera_ready = session.camera_ready
                if session.worker is not None:
                    session.worker.set_settled_only(False)
            self._set_status(
                session,
                "**State:** Navigating with server fallback  \n"
                f"Browser preview setup failed: `{error}`",
            )
            if camera_ready and session.worker is not None:
                generation = session.worker.submit(
                    ViewerCameraState.capture(session.client.camera)
                )
                if generation is not None:
                    with session.lock:
                        session.render_generation = generation
            self._notify_error(
                session,
                "Browser WebGL preview could not be prepared; using the "
                "server renderer.",
            )
            return

        payload_mib = data.packed_bytes / (1024.0 * 1024.0)
        if session.navigation_renderer == "hybrid":
            renderer_status = (
                "**State:** Navigating in quality-first hybrid mode  \n"
                "Movement uses the local WebGL preview; after "
                f"{self.config.settle_seconds:g} s still, the full-SH "
                f"{self.config.final_max_dimension}px server render replaces "
                "it.  \n"
            )
            with session.lock:
                camera_ready = session.camera_ready
            if camera_ready and session.worker is not None:
                generation = session.worker.submit(
                    ViewerCameraState.capture(session.client.camera)
                )
                if generation is not None:
                    with session.lock:
                        session.render_generation = generation
        else:
            renderer_status = (
                "**State:** Navigating with browser-only WebGL  \n"
                "This fastest mode uses DC color only; choose `hybrid` for "
                "full-SH quality after the camera settles.  \n"
            )
        self._set_status(
            session,
            renderer_status
            + "Move to the desired view, then press **Freeze View**.  \n"
            f"Preview Gaussians: {data.retained_gaussians:,}/"
            f"{data.source_gaussians:,} ({payload_mib:.1f} MiB packed)",
        )

    def _replace_browser_splats(
        self,
        session: ClientSession,
        visible: bool,
    ) -> BrowserSplatData:
        """Upload the renderer's active model to one browser client."""
        data = self.renderer.browser_splat_data(
            scene_transform=session.scene_transform,
            maximum_gaussians=self.config.browser_max_gaussians,
            minimum_opacity=self.config.browser_min_opacity,
            selection=session.display_selection,
        )
        cached = session.browser_scene_cache.get(data.cache_key)
        if cached is not None:
            handle, previous_mask = cached
            mask_key = None if session.display_selection is None else session.display_selection.key
            with session.client.atomic():
                if session.browser_splats is not None:
                    session.browser_splats.visible = False
                if previous_mask != mask_key:
                    handle.opacities = data.opacities
                handle.visible = visible
            session.browser_scene_cache[data.cache_key] = (handle, mask_key)
            session.browser_splats = handle
            return data
        with session.lock:
            generation = session.browser_splat_generation + 1
        next_handle = session.client.scene.add_gaussian_splats(
            f"/vcar/map/browser_splats_{generation}",
            centers=data.centers,
            covariances=data.covariances,
            rgbs=data.rgbs,
            opacities=data.opacities,
            visible=visible,
        )
        with session.lock:
            previous_handle = session.browser_splats
            session.browser_splats = next_handle
            session.browser_splat_generation = generation
        if previous_handle is not None:
            previous_handle.visible = False
        mask_key = None if session.display_selection is None else session.display_selection.key
        session.browser_scene_cache[data.cache_key] = (next_handle, mask_key)
        # Keep the shared original and current pool; discard old experiment nodes.
        for key, (handle, _) in list(session.browser_scene_cache.items()):
            is_original = key is not None and key[0] == self.renderer.original_ply_path and key[3] is None
            if key != data.cache_key and not is_original:
                handle.remove()
                del session.browser_scene_cache[key]
        return data

    @staticmethod
    def _uses_browser_splats(navigation_renderer: str) -> bool:
        return navigation_renderer in {"hybrid", "browser"}

    @staticmethod
    def _show_browser_preview(session: ClientSession) -> None:
        browser_splats = session.browser_splats
        if browser_splats is None:
            raise RuntimeError("Browser navigation scene is unavailable")
        with session.client.atomic():
            session.client.scene.set_background_image(
                _solid_background_image(session.background_color),
                format="png",
            )
            browser_splats.visible = True

    @staticmethod
    def _pause_navigation_rendering(session: ClientSession) -> None:
        if session.worker is not None:
            session.worker.pause()
        if session.browser_splats is not None:
            session.browser_splats.visible = False
        session.settled_image_visible = False

    def _resume_navigation_rendering(
        self,
        session: ClientSession,
        camera_state: ViewerCameraState,
    ) -> None:
        if self._uses_browser_splats(session.navigation_renderer):
            self._show_browser_preview(session)
            session.settled_image_visible = False
            if session.navigation_renderer == "hybrid":
                if session.worker is None:
                    raise RuntimeError("Hybrid refinement worker is unavailable")
                session.worker.set_settled_only(True)
                generation = session.worker.resume(camera_state)
                with session.lock:
                    session.render_generation = generation
        else:
            if session.worker is None:
                raise RuntimeError("Server navigation worker is unavailable")
            session.worker.set_settled_only(False)
            generation = session.worker.resume(camera_state)
            with session.lock:
                session.render_generation = generation

    def _report_render_error(
        self,
        session: ClientSession,
        error: Exception,
    ) -> None:
        traceback.print_exception(error)
        self._set_status(session, f"**Render error:** `{error}`")

    def _freeze_view(self, session: ClientSession) -> None:
        with session.lock:
            if session.frozen or session.busy or session.planning.inspecting:
                return
            if session.active_scene != SCENE_ORIGINAL:
                self._notify_error(
                    session,
                    "Switch to the original 3DGS before freezing a query.",
                )
                return
            if not session.camera_ready:
                self._notify_error(
                    session,
                    "The browser camera is not ready yet. Try again shortly.",
                )
                return
            session.frozen = True
            self._sync_navigation_controls_unlocked(session)
            self._pause_navigation_rendering(session)
            camera_state = ViewerCameraState.capture(session.client.camera)
            camera_id = datetime.now().strftime("query_%Y%m%d_%H%M%S_%f")
            query_camera = camera_state.to_camera_spec(
                session.scene_transform,
                self.config.final_max_dimension,
                camera_id,
            )
            self._set_status(session, "**State:** Freezing query view...")

        try:
            query_image = self.renderer.render(
                query_camera,
                background_rgb=_background_rgb(session.background_color),
            )
        except Exception as error:
            traceback.print_exception(error)
            with session.lock:
                session.frozen = False
                self._sync_navigation_controls_unlocked(session)
                self._resume_navigation_rendering(session, camera_state)
            self._set_status(session, f"**Could not freeze view:** `{error}`")
            self._notify_error(session, str(error))
            return

        with session.lock:
            session.query_background_color = session.background_color
            session.query_up_axis = session.up_axis
            session.planning.clear()
            session.frozen_viewer_camera = camera_state
            session.query_camera = query_camera
            session.query_image = query_image
            session.result_path = None
            session.postprocess_state = None
            session.abr_applied = False
            self._reset_annotations_unlocked(session)
            session.query_panel.history.clear()
            session.handles["freeze"].disabled = True
            session.handles["resume"].visible = True
            session.handles["segment"].disabled = True
            session.handles["prompt_mode"].value = PROMPT_FOREGROUND
            session.handles["explore_original"].visible = False
            session.handles["explore_result"].visible = False
            self._sync_navigation_controls_unlocked(session)
            self._set_result_tuning_controls_unlocked(session)

        session.client.scene.set_background_image(
            query_image,
            format="jpeg",
            jpeg_quality=self.config.final_jpeg_quality,
        )
        self._set_status(
            session,
            "**State:** Query view frozen  \nAdd a point or box prompt, or "
            "enter a text prompt, review the green mask, then press **Segment**.",
        )

        self._prepare_dino(session)

    def _resume_navigation(self, session: ClientSession) -> None:
        with session.lock:
            if session.busy or not session.frozen:
                return
            frozen_camera = session.frozen_viewer_camera
            session.planning.clear()
            session.frozen = False
            session.frozen_viewer_camera = None
            session.query_camera = None
            session.query_image = None
            session.result_path = None
            session.postprocess_state = None
            session.abr_applied = False
            self._reset_annotations_unlocked(session)
            session.handles["freeze"].disabled = False
            session.handles["resume"].visible = False
            session.handles["segment"].disabled = True
            session.handles["prompt_mode"].value = PROMPT_NAVIGATE
            session.handles["explore_original"].visible = False
            session.handles["explore_result"].visible = False
            self._sync_navigation_controls_unlocked(session)
            self._set_result_tuning_controls_unlocked(session)

        if frozen_camera is not None:
            camera = session.client.camera
            with session.client.atomic():
                camera.position = frozen_camera.position
                camera.look_at = frozen_camera.look_at
                camera.up_direction = (0.0, 0.0, 1.0)
                camera.fov = frozen_camera.fov
        current_camera = ViewerCameraState.capture(session.client.camera)
        self._resume_navigation_rendering(session, current_camera)
        self._set_status(
            session,
            "**State:** Navigating  \nMove to the desired view, then press "
            "**Freeze View**.",
        )

    def _handle_point_prompt(
        self,
        session: ClientSession,
        screen_position: tuple[float, float],
    ) -> None:
        with session.lock:
            if not session.frozen or session.busy or session.query_image is None:
                return
            mode = session.handles["prompt_mode"].value
            if mode not in {PROMPT_FOREGROUND, PROMPT_BACKGROUND}:
                return
            height, width = session.query_image.shape[:2]
            point = _screen_to_pixel(screen_position, width, height)
            session.query_panel.remember()
            if mode == PROMPT_FOREGROUND:
                session.foreground_points.append(point)
            else:
                session.background_points.append(point)
            self._publish_annotations_unlocked(session)

    def _handle_box_prompt(
        self,
        session: ClientSession,
        screen_min: tuple[float, float],
        screen_max: tuple[float, float],
    ) -> None:
        with session.lock:
            if not session.frozen or session.busy or session.query_image is None:
                return
            if session.handles["prompt_mode"].value != PROMPT_BOX:
                return
            height, width = session.query_image.shape[:2]
            minimum = _screen_to_pixel(screen_min, width, height)
            maximum = _screen_to_pixel(screen_max, width, height)
            session.query_panel.remember()
            session.box = [minimum[0], minimum[1], maximum[0], maximum[1]]
            self._publish_annotations_unlocked(session)

    def _clear_prompts(self, session: ClientSession) -> None:
        with session.lock:
            if session.busy or not session.frozen:
                return
            session.query_panel.remember()
            self._reset_annotations_unlocked(session)
            if session.query_image is not None:
                session.client.scene.set_background_image(
                    session.query_image,
                    format="jpeg",
                    jpeg_quality=self.config.final_jpeg_quality,
                )

    def _reset_annotations_unlocked(self, session: ClientSession) -> None:
        session.foreground_points.clear()
        session.background_points.clear()
        session.box = None
        self._update_annotation_status_unlocked(session)

    def _publish_annotations_unlocked(self, session: ClientSession) -> None:
        assert session.query_image is not None
        self._update_annotation_status_unlocked(session)

    def _update_annotation_status_unlocked(
        self,
        session: ClientSession,
    ) -> None:
        if session.planning is not None:
            session.planning.invalidate()
        if session.query_panel is not None:
            session.query_panel.changed()
        box_status = str(session.box) if session.box is not None else "none"
        session.handles["annotation_status"].content = (
            f"Foreground points: {len(session.foreground_points)}  \n"
            f"Background points: {len(session.background_points)}  \n"
            f"Box: {box_status}"
        )

    def _query_and_config(self, session: ClientSession):
        handles = session.handles
        query = SegmentationQuery(
            query_camera_id=session.query_camera.camera_id,
            object_name=str(handles["object_name"].value).strip(),
            fg_points=[point.copy() for point in session.foreground_points],
            bg_points=[point.copy() for point in session.background_points],
            box=session.box.copy() if session.box is not None else None,
            text=(str(handles["text_prompt"].value).strip() or None),
        )
        completion_view_count = (
            int(handles["completion_views"].value)
            if bool(handles["enable_completion"].value)
            else 0
        )
        config = ArbitraryViewConfig(
            completion_strategy=(
                "full_ring" if handles["segmentation_preset"].value.startswith("Large building") else "six_face"
            ),
            model_up_axis=session.query_up_axis,
            use_full_scene_background_veto=bool(handles["use_full_scene_background_veto"].value),
            use_rendered_query_votes=bool(handles["use_rendered_query_votes"].value),
            auto_boundary_refinement=bool(handles["auto_boundary_refinement"].value),
            voting_method=next(key for key, label in METHOD_LABELS.items() if label == handles["voting_method"].value),
            voting_threshold=float(handles["voting_threshold"].value),
            use_3d_connectivity=bool(handles["use_3d_connectivity"].value),
            core_min_positive_views=int(handles["core_min_positive_views"].value),
            core_min_view_separation_degrees=float(
                handles["core_min_view_separation"].value
            ),
            connectivity_scale_multiplier=float(
                handles["connectivity_scale_multiplier"].value
            ),
            completion_views=completion_view_count,
            use_dino_local_positive_gate=(
                completion_view_count > 0
                and bool(handles["use_dino_local_positive_gate"].value)
            ),
            dino_local_positive_threshold=float(
                handles["dino_local_positive_threshold"].value
            ),
            dino_model_path=self.dino_model_path,
            sam_predicted_iou_threshold=float(
                handles["sam_predicted_iou_threshold"].value
            ),
            abr_min_compression=float(handles["abr_min_compression"].value),
            abr_tolerance_ratio=float(handles["abr_tolerance_ratio"].value),
            save_background=bool(handles["save_background"].value),
            api_url=str(handles["api_url"].value).strip(),
            **session.planning.config_values(),
        )
        return query, config

    def _prepare_dino(self, session, explicit=False):
        with session.lock:
            if session.busy or (not explicit and not session.handles["use_dino_local_positive_gate"].value):
                return
            if not session.frozen:
                session.handles["dino_status"].content = 'DINO queued: freeze a Query to prepare safely.'
                return
        if not self._dino_preload_lock.acquire(blocking=False):
            session.handles["dino_status"].content = 'DINO preparation already running.'
            return

        def prepare():
            session.handles["dino_status"].content = 'DINO loading weights on CPU; navigation GPU remains available.'
            try:
                self.dino_provider.prepare(self.dino_model_path, prefetch=True)
                message = format_dino_status(self.dino_provider.diagnostics())
            except Exception as error:
                message = 'DINO 准备失败，请点击 Prepare / retry DINO 重试。'
                self._notify_error(session, str(error))
            finally:
                self._dino_preload_lock.release()
            with self.sessions_lock:
                sessions = list(self.sessions.values())
            for target in sessions:
                target.handles["dino_status"].content = message

        threading.Thread(target=prepare, name='vcar-dino-prepare', daemon=True).start()

    def _query_context(self, session: ClientSession):
        return replace(self.ctx, background=torch.as_tensor(
            _background_rgb(session.query_background_color),
            dtype=self.ctx.background.dtype, device=self.ctx.background.device,
        ))

    def _run_segmentation(
        self,
        session: ClientSession,
        reuse_saved_query: bool = False,
    ) -> None:
        with session.lock:
            if session.busy:
                return
            if reuse_saved_query:
                if (
                    session.query_camera is None
                    or session.query_image is None
                    or session.result_path is None
                ):
                    self._notify_error(
                        session,
                        "Complete one segmentation before reusing its query.",
                    )
                    return
            else:
                if not session.frozen or session.query_camera is None:
                    self._notify_error(session, "Freeze a query view first.")
                    return
                if session.active_scene != SCENE_ORIGINAL:
                    self._notify_error(
                        session,
                        "Segmentation queries must start from the original 3DGS.",
                    )
                    return

            handles = session.handles
            query, config = self._query_and_config(session)
            try:
                query.validate()
                config.validate()
                mask = session.query_panel.require_ready(query, config)
            except ValueError as error:
                self._notify_error(session, str(error))
                return
            query_camera = session.query_camera
            session.busy = True
            self._sync_navigation_controls_unlocked(session)
            self._pause_navigation_rendering(session)
            handles["segment"].disabled = True
            handles["resume"].disabled = True
            self._set_result_tuning_controls_unlocked(session)

        output_dir = None
        segmentation_complete = False
        try:
            output_dir = session.planning.ensure_run(query.object_name)
            self._set_status(
                session,
                "**State:** Preparing segmentation  \n"
                "Using the displayed Query mask and current settings. Navigation is paused.",
            )
            if config.use_dino_local_positive_gate:
                # Join preparation before acquiring the renderer lock (fixed lock order).
                self.dino_provider.prepare(config.dino_model_path, compute_lock=self.renderer.lock)
                handles["dino_status"].content = format_dino_status(self.dino_provider.diagnostics())
            preview = session.planning.prepare(query, config, mask)
            write_run_state(output_dir, "running", preview=preview.snapshot_path)
            self._set_status(session, "**State:** Segmenting with the prepared camera plan. Navigation is paused.")
            # Planning releases its renderer lock before updating session state.
            # Borrow the same resident source again; no unload/reload in between.
            with self.renderer.borrow_original_model() as source_model:
                result = run_arbitrary_view_pipeline(
                    ctx=self._query_context(session),
                    query_camera=query_camera,
                    query=query,
                    config=config,
                    output_dir=output_dir,
                    prepared_preview=preview,
                    dino_provider=self.dino_provider,
                    source_model=source_model,
                )

            params = result["params"]
            segmentation_complete = True
            write_run_state(output_dir, "completed", preview=preview.snapshot_path)
            completion = params["view_completion"]
            applied_threshold = completion.get('voting_threshold')
            if applied_threshold is not None:
                applied_method = METHOD_LABELS[completion.get('voting_method', 'three_state')]
                handles['voting_status'].content = f'Last applied: {applied_method}, threshold {applied_threshold:.2f}'
            else:
                handles['voting_status'].content = 'Voting not applied: Query-only result.'
            boundary = params["post_processing"]["boundary_compression"]
            self._set_connectivity_status(session, completion.get('geometric_filter'))
            with session.lock:
                session.result_path = result["seg_path"]
                session.postprocess_state = result["postprocess_state"]
                session.diagnostics.attach(output_dir)
                session.abr_applied = bool(boundary["applied"])
            self._activate_interactive_scene(
                session,
                SCENE_RESULT,
                camera_state=session.frozen_viewer_camera,
            )
            self._set_status(
                session,
                "**State:** Exploring segmented 3DGS  \n"
                "Use **W/A/S/D**, **Q/E**, and the mouse to inspect the "
                "result.  \n"
                f"Final Gaussians: {params['final_gaussians']}  \n"
                f"Rendered completion views: {completion['rendered_views']}  \n"
                "Open **Analyze result** for per-view screening and planning.  \n"
                f"Output: `{result['seg_path']}`",
            )
            session.client.add_notification(
                "Segmentation complete",
                str(result["seg_path"]),
                color="green",
                auto_close_seconds=8.0,
            )
        except Exception as error:
            traceback.print_exception(error)
            if output_dir is not None and not segmentation_complete:
                write_run_state(output_dir, "failed", error=error)
            self._set_status(session, f"**Segmentation failed:** `{error}`")
            self._notify_error(session, str(error))
        finally:
            with session.lock:
                session.busy = False
                self._sync_navigation_controls_unlocked(session)
                handles["segment"].disabled = not session.frozen
                session.planning.sync()
                handles["resume"].disabled = False
                self._set_result_tuning_controls_unlocked(session)
            if not session.frozen:
                self._resume_navigation_rendering(session, ViewerCameraState.capture(session.client.camera))

    @staticmethod
    def _set_connectivity_status(session, diagnostics):
        if not diagnostics or diagnostics.get('strategy') == 'disabled_for_query_only':
            text = 'Connectivity unavailable: no completion voting result.'
        elif diagnostics.get('applied', True):
            count = diagnostics.get('disconnected_gaussians_removed', 0)
            text = f'Applied to Voting: Saved. Removed here: {count:,}. Unknown is excluded before this stage.'
        else:
            text = 'Not applied to the current voting result. Final Foreground equals Voting: Saved.'
        session.handles['connectivity_status'].content = text

    def _set_result_tuning_controls_unlocked(
        self,
        session: ClientSession,
    ) -> None:
        """Synchronize post-processing button state with the active result."""
        state = session.postprocess_state
        available = state is not None and session.result_path is not None
        session.handles["update_voting"].disabled = (
            session.busy or not available or not state.supports_voting_update
        )
        session.handles["update_connectivity"].disabled = session.handles["update_voting"].disabled
        session.handles["update_abr"].disabled = session.busy or not available
        session.handles["rerun_segmentation"].disabled = (
            session.busy
            or not available
            or session.query_camera is None
            or session.query_image is None
        )
        session.handles["remove_abr"].disabled = (
            session.busy or not available or not session.abr_applied
        )
        if session.planning is not None:
            session.planning.sync()

    def _run_result_postprocess(
        self,
        session: ClientSession,
        action: str,
    ) -> None:
        """Apply one result-only update and reload the browser scene."""
        with session.lock:
            if session.busy:
                return
            state = session.postprocess_state
            if state is None or session.result_path is None:
                self._notify_error(session, "Complete a segmentation first.")
                return
            if action in {"voting", "connectivity"} and not state.supports_voting_update:
                self._notify_error(
                    session,
                    "Voting and connectivity updates require saved completion evidence.",
                )
                return
            session.busy = True
            self._sync_navigation_controls_unlocked(session)
            self._set_result_tuning_controls_unlocked(session)
            self._pause_navigation_rendering(session)
            camera_state = ViewerCameraState.capture(session.client.camera)
            voting_threshold = float(session.handles["voting_threshold"].value)
            voting_method = next(key for key, label in METHOD_LABELS.items()
                                 if label == session.handles["voting_method"].value)
            use_connectivity = bool(session.handles["use_3d_connectivity"].value)
            core_min_positive_views = int(
                session.handles["core_min_positive_views"].value
            )
            core_min_view_separation = float(
                session.handles["core_min_view_separation"].value
            )
            connectivity_scale_multiplier = float(
                session.handles["connectivity_scale_multiplier"].value
            )
            min_compression = float(session.handles["abr_min_compression"].value)
            tolerance_ratio = float(session.handles["abr_tolerance_ratio"].value)

        action_label = {
            "voting": "Updating voting; resetting connectivity and ABR",
            "connectivity": "Updating connectivity from the last applied voting result",
            "abr": "Applying ABR from the uncompressed baseline",
            "remove_abr": "Restoring the uncompressed voting result",
        }.get(action)
        if action_label is None:
            with session.lock:
                session.busy = False
                self._sync_navigation_controls_unlocked(session)
                self._set_result_tuning_controls_unlocked(session)
            self._notify_error(session, f"Unknown post-processing action: {action}")
            return
        self._set_status(session, f"**State:** {action_label}...")

        try:
            with self.renderer.released_for_pipeline():
                if action == "voting":
                    result = update_arbitrary_voting_threshold(
                        state,
                        voting_threshold,
                        voting_method=voting_method,
                    )
                elif action == "connectivity":
                    result = update_arbitrary_connectivity(
                        state,
                        enabled=use_connectivity,
                        core_min_positive_views=core_min_positive_views,
                        core_min_view_separation_degrees=(core_min_view_separation),
                        connectivity_scale_multiplier=(connectivity_scale_multiplier),
                    )
                elif action == "abr":
                    result = apply_arbitrary_boundary_refinement(
                        state,
                        min_compression,
                        tolerance_ratio,
                    )
                else:
                    result = remove_arbitrary_boundary_refinement(state)

            self.renderer.invalidate_browser_splat_cache(result["seg_path"])
            with session.lock:
                session.result_path = result["seg_path"]
                session.abr_applied = action == "abr"
            self._activate_interactive_scene(
                session,
                SCENE_RESULT,
                camera_state=camera_state,
            )

            if action in {"voting", "connectivity"}:
                geometric = result["geometric_filter"]
                applied_method = METHOD_LABELS[result.get("voting_method", "three_state")]
                session.handles['voting_status'].content = f"Last applied: {applied_method}, threshold {result['voting_threshold']:.2f}"
                self._set_connectivity_status(session, geometric)
                details = (
                    f"Applied voting threshold: {result['voting_threshold']:.2f}  \n"
                    f"Foreground Gaussians: {result['final_gaussians']} / "
                    f"{result['total_candidates']}  \n"
                    "ABR: removed (use **Apply / update ABR** to add it again)"
                )
                if geometric.get('applied', False):
                    details += (f"  \nStrong core: {geometric['strong_core_gaussians']}"
                                f"  \nConnected growth: {geometric['connected_growth_gaussians']}"
                                f"  \nRemoved by connectivity: {geometric['disconnected_gaussians_removed']}")
                else:
                    details += "  \nConnectivity not applied; current result equals Voting: Saved."
                if geometric.get("single_view_evidence"):
                    details += "  \nOnly the query mask is available; the result has no multi-view confirmation."
                title = "Voting result updated" if action == "voting" else "Connectivity updated"
            elif action == "abr":
                boundary = result["boundary_compression"]
                details = (
                    f"ABR minimum compression: {boundary['min_compression']:.2f}  \n"
                    f"ABR overflow tolerance: {boundary['tolerance_ratio']:.2f}  \n"
                    f"Compressed Gaussians: {boundary['compressed_points']} / "
                    f"{boundary['original_points']}"
                )
                title = "ABR updated"
            else:
                details = (
                    f"ABR: removed  \nForeground Gaussians: {result['final_gaussians']}"
                )
                title = "ABR removed"

            self._set_status(
                session,
                "**State:** Exploring updated segmented 3DGS  \n"
                f"{details}  \n"
                f"Output: `{result['seg_path']}`",
            )
            session.client.add_notification(
                title,
                str(result["seg_path"]),
                color="green",
                auto_close_seconds=6.0,
            )
        except Exception as error:
            traceback.print_exception(error)
            self._resume_navigation_rendering(session, camera_state)
            self._set_status(session, f"**Result update failed:** `{error}`")
            self._notify_error(session, str(error))
        finally:
            with session.lock:
                session.busy = False
                self._sync_navigation_controls_unlocked(session)
                self._set_result_tuning_controls_unlocked(session)

    def _switch_interactive_scene(
        self,
        session: ClientSession,
        scene_name: str,
    ) -> None:
        with session.lock:
            if session.busy or session.active_scene == scene_name:
                return
            if scene_name == SCENE_RESULT and session.result_path is None:
                self._notify_error(session, "No segmented 3DGS is available.")
                return
            session.planning.inspecting = False
            session.busy = True
            self._sync_navigation_controls_unlocked(session)
            self._pause_navigation_rendering(session)
            camera_state = ViewerCameraState.capture(session.client.camera)

        label = next(label for label, value in SCENES.items() if value == scene_name)
        self._set_status(session, f"**State:** Loading {label} 3DGS...")
        try:
            self._activate_interactive_scene(
                session,
                scene_name,
                camera_state=camera_state,
            )
        except Exception as error:
            traceback.print_exception(error)
            self._resume_navigation_rendering(session, camera_state)
            self._set_status(
                session,
                f"**Could not load {label} 3DGS:** `{error}`",
            )
            self._notify_error(session, str(error))
        else:
            self._set_status(
                session,
                f"**State:** Exploring {label} 3DGS  \n"
                "Use **W/A/S/D**, **Q/E**, and the mouse to move.",
            )
        finally:
            with session.lock:
                session.busy = False
                self._sync_navigation_controls_unlocked(session)

    def _activate_interactive_scene(
        self,
        session: ClientSession,
        scene_name: str,
        camera_state: ViewerCameraState | None,
    ) -> None:
        """Bind source-row visibility for browser and server without changing evidence."""
        with session.lock:
            if scene_name == SCENE_ORIGINAL:
                selection = DisplaySelection(self.renderer.original_ply_path, description='Full original scene.')
            elif scene_name in SCENES.values() and session.result_path is not None:
                directory = Path(session.result_path).parent
                if scene_name == SCENE_RESULT and (session.abr_applied or not (directory / 'selection.npz').exists()):
                    # Preserve ABR geometry and support old results without row identities.
                    selection = DisplaySelection(Path(session.result_path).resolve(),
                                                 description='Final foreground, including current ABR scales if applied.')
                else:
                    selection = diagnostic_selection(directory, scene_name)
                    if selection.source_path != self.renderer.original_ply_path:
                        raise ValueError('This result belongs to a different original scene')
            else:
                raise ValueError(f"Unknown or unavailable scene: {scene_name}")
            self._pause_navigation_rendering(session)

        previous_selection = session.display_selection
        try:
            # Validate/load once on switching; workers carry per-client selections.
            count = self.renderer.prepare_selection(selection)
            session.display_selection = selection
            if self._uses_browser_splats(session.navigation_renderer):
                self._replace_browser_splats(session, visible=False)
        except Exception:
            session.display_selection = previous_selection
            raise
        if session.worker is not None:
            session.worker.set_selection(selection)
        if session.diagnostics is not None:
            session.diagnostics.details.content = f'Gaussians: {count:,}  \n{selection.description}'

        if camera_state is not None:
            camera = session.client.camera
            with session.client.atomic():
                camera.position = camera_state.position
                camera.look_at = camera_state.look_at
                camera.up_direction = (0.0, 0.0, 1.0)
                camera.fov = camera_state.fov

        with session.lock:
            session.active_scene = scene_name
            session.frozen = False
            session.handles["freeze"].disabled = scene_name != SCENE_ORIGINAL
            session.handles["resume"].visible = False
            session.handles["segment"].disabled = True
            session.handles["prompt_mode"].value = PROMPT_NAVIGATE
            session.handles["explore_original"].visible = False
            session.handles["explore_result"].visible = False
            self._sync_navigation_controls_unlocked(session)

        current_camera = ViewerCameraState.capture(session.client.camera)
        self._resume_navigation_rendering(session, current_camera)

    def _change_up_axis(self, session: ClientSession, axis: str) -> None:
        """Rotate one model map while keeping Viewer navigation +Z-up."""
        with session.lock:
            if (not session.camera_ready or session.frozen or session.busy
                    or (session.planning is not None and session.planning.inspecting)):
                session.handles["up_axis"].value = session.up_axis
                return
            if axis == session.up_axis:
                return
            next_transform = session.scene_transform.with_model_up_axis(axis)
            session.up_axis = axis
            session.scene_transform = next_transform
            uses_browser_splats = self._uses_browser_splats(session.navigation_renderer)
            if uses_browser_splats:
                session.settled_image_visible = False
            if session.map_frame is None:
                raise RuntimeError("Viewer map frame is unavailable")
            with session.client.atomic():
                session.map_frame.wxyz = next_transform.model_to_viewer_wxyz
                if not uses_browser_splats:
                    session.client.scene.set_background_image(
                        _solid_background_image(session.background_color),
                        format="png",
                    )
            if uses_browser_splats:
                self._show_browser_preview(session)
            camera_state = ViewerCameraState.capture(session.client.camera)
            if session.worker is not None:
                session.worker.set_scene_transform(next_transform)
            if session.worker is not None and session.navigation_renderer in {
                "hybrid",
                "server",
            }:
                generation = session.worker.submit(camera_state)
                if generation is not None:
                    session.render_generation = generation
        session.client.add_notification(
            "Map orientation updated",
            f"Model {axis.upper()} now points upward; the camera pose is unchanged.",
            color="green",
            auto_close_seconds=3.0,
        )

    def _change_background_color(
        self,
        session: ClientSession,
        color: str,
    ) -> None:
        """Keep browser and server navigation backgrounds synchronized."""
        background_rgb = _background_rgb(color)
        with session.lock:
            if (not session.camera_ready or session.frozen or session.busy
                    or (session.planning is not None and session.planning.inspecting)):
                session.handles[
                    "background_color"
                ].value = session.background_color.capitalize()
                return
            if color == session.background_color:
                return
            session.background_color = color
            camera_state = ViewerCameraState.capture(session.client.camera)
            if session.worker is not None:
                session.worker.set_background_rgb(background_rgb)
            if self._uses_browser_splats(session.navigation_renderer):
                session.settled_image_visible = False
                self._show_browser_preview(session)
            else:
                session.client.scene.set_background_image(
                    _solid_background_image(color),
                    format="png",
                )
            if session.worker is not None and session.navigation_renderer in {
                "hybrid",
                "server",
            }:
                generation = session.worker.submit(camera_state)
                if generation is not None:
                    session.render_generation = generation
        session.client.add_notification(
            "Background updated",
            f"Moving and settled renders now use {color}.",
            color="green",
            auto_close_seconds=3.0,
        )

    @staticmethod
    def _sync_navigation_controls_unlocked(session: ClientSession) -> None:
        """Keep visual convention changes out of frozen and busy states."""
        disabled = not session.camera_ready or session.frozen or session.busy
        if session.planning is not None and session.planning.inspecting:
            disabled = True
        session.handles["up_axis"].disabled = disabled
        session.handles["background_color"].disabled = disabled
        if session.diagnostics is not None:
            session.diagnostics.sync()
        InteractiveSegmentationViewer._sync_completion_controls_unlocked(session)
        if session.planning is not None:
            session.planning.sync()

    @staticmethod
    def _sync_completion_controls_unlocked(session: ClientSession) -> None:
        """Preserve user DINO choices while completion or workers are inactive."""
        handles = session.handles
        building = handles["segmentation_preset"].value.startswith("Large building")
        completion_enabled = bool(handles["enable_completion"].value)
        handles["segmentation_preset"].disabled = session.busy
        handles["enable_completion"].disabled = session.busy or building
        handles["completion_views"].disabled = (
            session.busy or building or not completion_enabled
        )
        handles["use_dino_local_positive_gate"].disabled = (
            session.busy or not completion_enabled
        )
        handles["dino_local_positive_threshold"].disabled = (
            session.busy
            or not completion_enabled
            or not bool(handles["use_dino_local_positive_gate"].value)
        )

    def _set_status(self, session: ClientSession, content: str) -> None:
        session.handles["status"].content = content

    @staticmethod
    def _notify_error(session: ClientSession, message: str) -> None:
        session.client.add_notification(
            "VCAR error",
            message,
            color="red",
            auto_close_seconds=10.0,
        )


def _screen_to_pixel(
    screen_position: tuple[float, float],
    width: int,
    height: int,
) -> list[int]:
    x = int(round(float(screen_position[0]) * (width - 1)))
    y = int(round(float(screen_position[1]) * (height - 1)))
    return [
        min(max(x, 0), width - 1),
        min(max(y, 0), height - 1),
    ]


def _background_rgb(color: str) -> tuple[float, float, float]:
    if color == "white":
        return (1.0, 1.0, 1.0)
    if color == "black":
        return (0.0, 0.0, 0.0)
    raise ValueError("background color must be 'white' or 'black'")


def _solid_background_image(color: str) -> np.ndarray:
    value = 255 if color == "white" else 0
    _background_rgb(color)
    return np.full((2, 2, 3), value, dtype=np.uint8)


def _draw_annotations(
    image: np.ndarray,
    foreground_points: list[list[int]],
    background_points: list[list[int]],
    box: list[int] | None,
) -> np.ndarray:
    """Draw RGB prompt markers without mutating the frozen query image."""
    annotated = image.copy()
    radius = max(5, round(min(image.shape[:2]) * 0.01))
    for x, y in foreground_points:
        cv2.circle(annotated, (x, y), radius, (0, 255, 0), -1)
        cv2.circle(annotated, (x, y), radius, (255, 255, 255), 2)
    for x, y in background_points:
        cv2.circle(annotated, (x, y), radius, (255, 0, 0), -1)
        cv2.circle(annotated, (x, y), radius, (255, 255, 255), 2)
    if box is not None:
        cv2.rectangle(
            annotated,
            (box[0], box[1]),
            (box[2], box[3]),
            (0, 128, 255),
            max(2, radius // 3),
        )
    return annotated

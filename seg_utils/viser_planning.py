"""Spatial planning parameter controls and preview lifecycle for the Viser UI.

Segment and Rerun automatically prepare the spatial plan; completed runs can be
inspected in the read-only analysis viewer via Analyze result.
"""

from datetime import datetime

from seg_utils.experiment_run import create_run, read_run_state, write_run_state
from seg_utils.planning_geometry import overlay_segments
from seg_utils.planning_preview import (
    archive_preview,
    can_reuse_query_evidence,
    prepare_planning_preview,
    query_evidence_identity,
)


_INVALIDATING_HANDLE_NAMES = (
    "text_prompt",
    "object_name",
    "segmentation_preset",
    "enable_completion",
    "completion_views",
    "use_view_curation",
    "use_dino_local_positive_gate",
    "dino_local_positive_threshold",
    "dino_negative_exempt_threshold",
    "sam_predicted_iou_threshold",
    "save_background",
    "api_url",
    "voting_threshold",
    "use_hidden_bg_filter",
    "fg_refine_steps",
    "abr_min_compression",
    "abr_tolerance_ratio",
    "use_speck_governance",
    "auto_boundary_refinement",
    "use_inpaint_contour_prune",
    "contour_prune_steps",
    "use_deep_contour_cleanup",
    "contour_prune_early_stop",
)


class PlanningPanel:
    def __init__(self, viewer, session):
        self.viewer = viewer
        self.session = session
        self.preview = None
        self.run_directory = None
        self.stale = True
        self.inspecting = False
        self.controls = {}
        gui = session.client.gui
        with gui.add_folder("Spatial support & cameras", expand_by_default=False):
            gui.add_markdown(
                "Segment / Rerun automatically uses these settings. "
                "View the saved plan with Analyze result after segmentation."
            )
            self.controls["depth_mask_weight"] = gui.add_slider(
                "Depth mask weight α",
                min=0.0,
                max=1.0,
                step=0.05,
                initial_value=0.75,
                hint="Unitless, default 0.75. Depth band: α × normalized mask contribution + (1−α) × normalized foreground-point contribution. No valid point evidence: effective α=1.",
            )
            self.controls["support_radius_percentile"] = gui.add_slider(
                "Support R coverage (%)",
                min=1.0,
                max=100.0,
                step=1.0,
                initial_value=90.0,
                hint="Default 90%. Distance quantile weighted by mask contribution inside the trusted depth band; not a Gaussian-count percentile. C remains the per-axis weighted median.",
            )
            self.controls["planning_center_mode"] = gui.add_dropdown(
                "Camera planning center",
                options=("C", "T"),
                initial_value="T",
                hint="Default T. C: estimated support center. T: depth-adjusted center. Independent of radius selection.",
            )
            self.controls["planning_radius_mode"] = gui.add_dropdown(
                "Camera planning radius",
                options=("R", "r"),
                initial_value="r",
                hint="Default r. R: estimated support radius. r: projection-adjusted radius. This is a planning scale, not the camera orbit radius.",
            )
            self.controls["projection_radius_scale"] = gui.add_slider(
                "Projection scale k",
                min=0.0,
                max=3.0,
                step=0.05,
                initial_value=0.75,
                hint="Unitless, default 0.75. r=max(R, k × projected mask half-extent, 1e-4 model units).",
            )
            self.controls["target_depth_scale"] = gui.add_slider(
                "Center depth scale β",
                min=0.0,
                max=2.0,
                step=0.05,
                initial_value=0.35,
                hint="Unitless, default 0.35. Desired ray depth=max(depth(C), front ray depth + βr). T always uses derived r even when R is selected.",
            )
            self.controls["use_depth_peak_guard"] = gui.add_checkbox(
                "Deeper-peak guard",
                initial_value=True,
                hint="Default on. Peaks beyond front+0.5r cap desired depth at the midpoint of front and the nearest eligible peak; may move T toward the camera. No peak means no cap.",
            )
            gui.add_markdown(
                "Fixed protections: log-depth MAD band = max(3×1.4826×MAD, 0.05); "
                "R/r floor 1e−4 model units. Six-face distances also fit FoV and "
                "nearby candidates (99% quantile). Ring distance stays at Query distance."
            )
            self.details = gui.add_markdown("No effective values yet.")
            self.status = gui.add_markdown(
                "Spatial planning runs automatically on Segment."
            )

    def config_values(self):
        return {name: handle.value for name, handle in self.controls.items()}

    def bind_callbacks(self):
        for handle in self.controls.values():
            handle.on_update(lambda _: self.invalidate())
        for name in _INVALIDATING_HANDLE_NAMES:
            if name in self.session.handles:
                self.session.handles[name].on_update(lambda _: self.invalidate())
        self.return_query.on_click(lambda _: self.restore_query())

    def invalidate(self):
        with self.session.lock:
            self.stale = True
            self.status.content = (
                "Settings changed. Segment / Rerun will update the spatial plan automatically."
            )
            self.sync()

    def clear(self):
        if self.run_directory is not None:
            state = read_run_state(self.run_directory)
            if state["status"] in {"planning", "planning_failed"}:
                write_run_state(self.run_directory, "planning_only")
        self.run_directory = None
        self.preview = None
        self.inspecting = False
        self.invalidate()
        self.status.content = "Spatial planning runs automatically on Segment."
        self.describe()

    def sync(self):
        session = self.session
        available = (
            session.query_camera is not None and session.query_image is not None
        )
        for handle in self.controls.values():
            handle.disabled = session.busy
        for name in (
            "text_prompt",
            "object_name",
            "clear",
            "voting_threshold",
            "use_hidden_bg_filter",
            "sam_predicted_iou_threshold",
            "fg_refine_steps",
            "abr_min_compression",
            "abr_tolerance_ratio",
            "use_speck_governance",
            "auto_boundary_refinement",
            "save_background",
            "api_url",
        ):
            if name in session.handles:
                session.handles[name].disabled = session.busy
        if session.query_panel is not None:
            session.query_panel.retry.disabled = session.busy or not available
            session.query_panel.undo.disabled = session.busy or not session.frozen
        mask_ready = (
            session.query_panel is not None
            and session.query_panel.evidence is not None
        )
        self.return_query.visible = available and not session.frozen
        self.return_query.disabled = (
            session.busy or not available or session.frozen
        )
        if "segment" in session.handles:
            session.handles["segment"].disabled = (
                session.busy
                or not available
                or not mask_ready
                or not session.frozen
            )
        if "rerun_segmentation" in session.handles:
            session.handles["rerun_segmentation"].disabled = (
                session.busy
                or not available
                or not mask_ready
                or session.result_path is None
            )
        if self.inspecting:
            session.handles["freeze"].disabled = True

    def prepare(self, query, config, mask):
        """Prepare the spatial plan inside the caller's busy section."""
        s, v = self.session, self.viewer
        ctx = v._query_context(s)
        self.ensure_run(query.object_name)
        identity = query_evidence_identity(ctx, s.query_camera, query, config)
        reuse = can_reuse_query_evidence(self.preview, identity, mask)
        current = self.preview
        if current is not None and reuse and not self.stale:
            try:
                current.require_match(ctx, s.query_camera, query, config)
            except ValueError:
                current = None
        else:
            current = None
        if current is None:
            self.status.content = (
                "Updating support and cameras from cached Query evidence…"
                if reuse
                else "Lifting the displayed Query mask and rendering contribution evidence…"
            )
            directory = (
                self.run_directory
                / "planning"
                / ("preview-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
            )
            kwargs = dict(
                ctx=ctx,
                camera=s.query_camera,
                query=query,
                config=config,
                directory=directory,
                query_rgb=s.query_image,
                previous=self.preview,
                prepared_mask=mask,
            )
            if reuse:
                current = prepare_planning_preview(**kwargs)
            else:
                with v.renderer.borrow_original_model() as borrowed:
                    current = prepare_planning_preview(
                        **kwargs, source_model=borrowed
                    )
        with s.lock:
            current_query, current_config = v._query_and_config(s)
            current.require_match(
                v._query_context(s), s.query_camera, current_query, current_config
            )
            self.preview = current
            self.stale = False
            write_run_state(
                self.run_directory, "planning", preview=current.snapshot_path
            )
            self.status.content = (
                "Spatial plan ready. Segmentation uses these cameras and settings."
            )
            self.describe()
        return current

    def ensure_run(self, object_name):
        """Executed runs are immutable; a new run archives its own planning preview."""
        if self.run_directory is not None:
            if read_run_state(self.run_directory)["status"] in {
                "planning",
                "planning_failed",
            }:
                return self.run_directory
        self.run_directory = create_run(self.viewer.output_path, object_name)
        if self.preview is not None:
            self.preview = archive_preview(
                self.preview, self.run_directory / "planning" / "evidence"
            )
        return self.run_directory

    def restore_query(self):
        s, v = self.session, self.viewer
        with s.lock:
            if (
                s.busy
                or s.query_camera is None
                or s.frozen_viewer_camera is None
            ):
                return
            self.inspecting = False
            v._change_up_axis(s, s.query_up_axis)
            v._change_background_color(s, s.query_background_color)
            s.busy = True
            v._sync_navigation_controls_unlocked(s)
        try:
            v._activate_interactive_scene(
                s, "original", camera_state=s.frozen_viewer_camera
            )
            with s.lock:
                v._pause_navigation_rendering(s)
                s.frozen = True
                s.handles["resume"].visible = True
                s.handles["freeze"].disabled = True
                s.handles["prompt_mode"].value = "Foreground point"
                s.query_panel.draw()
        except Exception as error:
            v._notify_error(s, str(error))
        finally:
            with s.lock:
                s.busy = False
                v._sync_navigation_controls_unlocked(s)

    def describe(self):
        if self.preview is None:
            self.details.content = "No effective values yet."
            return
        p = self.preview
        support, plan, profile = (
            p.initial["support"],
            p.plan,
            p.initial["ray_profile"],
        )
        alpha = profile.effective_depth_mask_weight
        center_text = ", ".join(f"{value:.5g}" for value in support.center)
        target_text = ", ".join(f"{value:.5g}" for value in plan.adjusted_target)
        band_text = ", ".join(
            f"{value:.5g}" for value in profile.support_depth_interval
        )
        peak_text = (
            f"{plan.background_guard_camera_depth:.5g}"
            if plan.background_guard_camera_depth is not None
            else "none"
        )
        self.details.content = (
            f"**Effective:** {plan.center_mode}+{plan.radius_mode}; "
            f"mask/point weights {alpha:.2f}/{1-alpha:.2f}; R coverage {p.config.support_radius_percentile:g}%.  \n"
            f"C = [{center_text}]; R = {support.radius:.5g}  \n"
            f"T = [{target_text}]; r = {plan.adjusted_radius:.5g}  \n"
            f"Depth band = [{band_text}]; selected center shift = {plan.target_depth_shift:.5g}  \n"
            f"Projection k = {p.config.projection_radius_scale:g}; depth β = {p.config.target_depth_scale:g}; "
            f"peak guard = {p.config.use_depth_peak_guard}; eligible peak depth = {peak_text}  \n"
            f"Actual strategy: {plan.strategy}; virtual cameras: {len(plan.cameras)}; "
            f"Query distance: {plan.query_distance:.5g}; safety distance: {plan.safe_distance:.5g}.  \n"
            + (
                "Ring radius selection does not change its fixed Query-distance orbit.  \n"
                if plan.model_up_axis
                else ""
            )
            + (f"Fallback: {plan.fallback_reason}  \n" if plan.fallback_reason else "")
            + f"Snapshot: `{p.snapshot_path}`"
        )

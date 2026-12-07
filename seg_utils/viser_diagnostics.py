"""3DGS stage selector and post-processing comparisons for the Viser viewer.

Call attach with the completed result's post_processing metadata. The menu
offers zero-copy 3D comparisons for every pipeline stage with saved evidence.
Analyze result opens the separate per-view diagnostics for the attached run.
"""

from pathlib import Path

from seg_utils.result_diagnostics import resolve_active_result_dir


SCENES = {
    "Original Scene": "original",
    "Final Foreground": "result",
    "Final Background": "background",
    "[1] Coarse Candidate Pool": "initial",
    "[2] Continuous Voting: Passed (F0)": "voting_saved",
    "[2] Continuous Voting: Rejected": "voting_removed",
    "[2] Continuous Voting: Unseen": "voting_unknown",
    "[3] Hidden-BG Filter: Kept Baseline (F1)": "hidden_bg_saved",
    "[3] Hidden-BG Filter: Stripped Hidden BG": "hidden_bg_removed",
    "[4] Edge Refinement: Before (F1 Baseline)": "abr_before",
    "[4] Edge Refinement: Cleared Specks & Ghosts": "edge_pruned",
    "[5] BG Cleanup: Before Cleanup": "ownership_before",
    "[5] BG Cleanup: Exposure Removed (Stage 1)": "ownership_removed",
    "[5] BG Cleanup: Contour Prune Removed (Stage 2)": "contour_prune_removed",
}
COMPARISON_FALLBACKS = {
    "ownership_before": "Final Background",
    "ownership_removed": "Final Background",
    "contour_prune_removed": "Final Background",
    "abr_before": "Final Foreground",
    "edge_pruned": "Final Foreground",
}


class DiagnosticsPanel:
    def __init__(self, viewer, session):
        self.viewer = viewer
        self.session = session
        self.directory = None
        self.comparisons = set()
        self.scene = session.client.gui.add_dropdown(
            "3D model",
            options=self._scene_options(),
            initial_value="Original Scene",
            disabled=True,
        )
        self.details = session.client.gui.add_markdown(
            "Original Scene: full source model."
        )
        self.analysis = session.client.gui.add_button(
            "Analyze result", disabled=True
        )
        self.scene.on_update(self._switch_scene)
        self.analysis.on_click(
            lambda _: viewer._open_analysis(session, self.directory)
        )

    def attach(self, directory, post_processing=None):
        self.directory = Path(directory)
        self.comparisons.clear()
        post_processing = post_processing or {}
        active_dir = resolve_active_result_dir(self.directory)
        has_selection = (active_dir / "selection.npz").is_file()

        ownership = post_processing.get("ownership", {})
        if (
            ownership.get("applied")
            and ownership.get("extra_gaussians", 0) > 0
            and has_selection
        ):
            self.comparisons.update(("ownership_before", "ownership_removed"))

        contour_prune = post_processing.get("contour_prune", {})
        if (
            contour_prune.get("applied")
            and contour_prune.get("pruned_gaussians", 0) > 0
            and has_selection
        ):
            self.comparisons.update(
                ("ownership_before", "contour_prune_removed")
            )

        boundary = post_processing.get("boundary_compression", {})
        state = self.session.postprocess_state
        if boundary.get("applied"):
            if (
                (
                    boundary.get("compressed_points", 0) > 0
                    or boundary.get("fg_refine_steps", 0) > 0
                )
                and state is not None
                and state.resolve_baseline_path().is_file()
            ):
                self.comparisons.add("abr_before")
            if (
                boundary.get("pruned_speck_points", 0) > 0
                and has_selection
            ):
                self.comparisons.add("edge_pruned")
        self.sync()

    def _scene_options(self):
        available = (
            self.comparisons if self.session.result_path is not None else ()
        )
        return tuple(
            label
            for label, mode in SCENES.items()
            if mode not in COMPARISON_FALLBACKS or mode in available
        )

    def _switch_scene(self, event):
        if (
            event.client_id is not None
            and not self.scene.disabled
            and self.scene.value in self.scene.options
        ):
            self.viewer._switch_interactive_scene(
                self.session, SCENES[self.scene.value]
            )

    def sync(self):
        disabled = self.session.busy or self.directory is None
        self.scene.disabled = (
            self.session.busy or self.session.result_path is None
        )
        self.analysis.disabled = disabled
        options = self._scene_options()
        if self.scene.options != options:
            self.scene.options = options
        mode = self.session.active_scene
        fallback = COMPARISON_FALLBACKS.get(mode, "Original Scene")
        label = next(
            (name for name in options if SCENES[name] == mode), fallback
        )
        if self.scene.value != label:
            self.scene.value = label

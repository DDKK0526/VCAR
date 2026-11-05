"""主页面只提供 3DGS 结果切换，逐帧证据在独立分析页面查看。

attach 绑定最近完成的实验目录，冻结新 Query 或恢复导航时仍可分析它。
点击分析按钮才启动 CPU 分析服务。
阶段切换使用原模型行号，不导出额外 PLY；缺失的历史阶段不可猜测。
"""

from pathlib import Path


SCENES = {
    'Original Scene': 'original',
    'Final Foreground': 'result',
    'Final Background': 'background',
    '[1] Initial Coarse set': 'initial',
    '[2] Filter: Saved': 'filter_saved',
    '[2] Filter: Removed': 'filter_removed',
    '[3] Voting: Saved': 'voting_saved',
    '[3] Voting: Removed': 'voting_removed',
    '[3] Voting: Unknown': 'voting_unknown',
    '[4] 3D Connectivity: Saved': 'connectivity_saved',
    '[4] 3D Connectivity: Removed': 'connectivity_removed',
}


class DiagnosticsPanel:
    def __init__(self, viewer, session):
        self.viewer = viewer
        self.session = session
        self.directory = None
        self.scene = session.client.gui.add_dropdown(
            '3D model', options=tuple(SCENES), initial_value='Original Scene', disabled=True,
        )
        self.details = session.client.gui.add_markdown('Original Scene: full source model.')
        self.analysis = session.client.gui.add_button('Analyze result', disabled=True)
        self.scene.on_update(lambda _: self._switch_scene())
        self.analysis.on_click(lambda _: viewer._open_analysis(session, self.directory))

    def attach(self, directory):
        self.directory = Path(directory)
        self.sync()

    def _switch_scene(self):
        if self.session.result_path is not None and not self.session.busy:
            self.viewer._switch_interactive_scene(self.session, SCENES[self.scene.value])

    def sync(self):
        disabled = self.session.busy or self.directory is None
        self.scene.disabled = self.session.busy or self.session.result_path is None
        self.analysis.disabled = disabled
        self.scene.value = next(
            (label for label, value in SCENES.items() if value == self.session.active_scene),
            'Original Scene',
        )

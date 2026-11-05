"""Frozen Query overlay controller; SAM requests never change navigation state.

Each edit replaces the pending request. Only the latest revision may publish,
and the ready evidence is passed unchanged to segmentation. DINO loading
belongs to the viewer, while this panel only schedules it and reports status.
"""

import numpy as np

from seg_utils.query_preview import LatestPreviewWorker, prepare_query_mask


class QueryPanel:
    def __init__(self, viewer, session):
        self.viewer, self.session = viewer, session
        self.evidence = None
        self.revision = 0
        self.history = []
        self.closed = False
        gui = session.client.gui
        self.overlay = gui.add_checkbox('Show green Query mask', initial_value=True)
        self.status = gui.add_markdown('Freeze and add prompts to preview the Query mask.')
        self.undo = gui.add_button('Undo last annotation')
        self.clear = gui.add_button('Clear Prompts')
        self.retry = gui.add_button('Retry Query mask')
        self.worker = LatestPreviewWorker(self._compute, self._publish)
        self.overlay.on_update(lambda _: self.draw())
        self.retry.on_click(lambda _: self.changed())
        self.undo.on_click(lambda _: self.undo_annotation())

    def bind_callbacks(self):
        for name in ('text_prompt', 'object_name', 'api_url'):
            self.session.handles[name].on_update(lambda _: self.changed())

    def remember(self):
        s = self.session
        self.history.append(([p.copy() for p in s.foreground_points],
                             [p.copy() for p in s.background_points],
                             None if s.box is None else s.box.copy()))

    def undo_annotation(self):
        s = self.session
        with s.lock:
            if s.busy or not s.frozen or not self.history:
                return
            s.foreground_points, s.background_points, s.box = self.history.pop()
            self.viewer._publish_annotations_unlocked(s)

    def reset(self):
        self.history.clear()
        self.changed()

    def close(self):
        with self.session.lock:
            self.closed = True
            self.revision += 1
            self.worker.close()

    def changed(self):
        s = self.session
        with s.lock:
            if self.closed or s.busy:
                return
            self.revision += 1
            self.evidence = None
            self.worker.invalidate()
            s.planning.invalidate()
            if s.query_camera is None or s.query_image is None:
                self.status.content = 'Freeze and add prompts to preview the Query mask.'
                return
            try:
                query, config = self.viewer._query_and_config(s)
                query.validate()
            except ValueError as error:
                self.status.content = f'**Mask not ready:** {error}'
                self.draw()
                return
            self.status.content = '**Mask pending:** waiting for the latest SAM response…'
            self.worker.submit((self.revision, s.query_camera, query, s.query_image, config.api_url))
            self.draw()

    def _compute(self, request):
        revision, camera, query, rgb, api_url = request
        with self.session.lock:
            if revision == self.revision and not self.closed:
                self.status.content = '**Mask running:** SAM; you can keep editing prompts.'
        return prepare_query_mask(camera, query, rgb, api_url, self.viewer.output_path)

    def _publish(self, request, result, error):
        with self.session.lock:
            if self.closed or request[0] != self.revision:
                return
            if error is not None:
                self.status.content = f'**Mask failed:** {error}. Use Retry Query mask.'
                return
            self.evidence = result
            score = result.quality.get('predicted_iou', result.quality.get('effective_iou'))
            self.status.content = (f'**Mask ready** ({result.seconds:.2f} s; SAM IoU: {score}). '
                                   'Review the green overlay, then Segment.')
            self.draw()
            self.session.planning.sync()

    def require_ready(self, query, config):
        if self.evidence is None:
            raise ValueError('Wait for a ready Query mask, or retry the failed request.')
        self.evidence.require_match(self.session.query_camera, query,
                                   self.session.query_image, config.api_url)
        return self.evidence

    def draw(self):
        s = self.session
        with s.lock:
            if not s.frozen or s.query_image is None:
                return
            from seg_utils.viser_viewer import _draw_annotations
            image = s.query_image.copy()
            if self.evidence is not None and self.overlay.value:
                selected = self.evidence.mask > 0
                image[selected] = (image[selected] * .65 + np.array([30, 220, 80]) * .35).astype(np.uint8)
            image = _draw_annotations(image, s.foreground_points, s.background_points, s.box)
            s.client.scene.set_background_image(image, format='jpeg',
                                                jpeg_quality=self.viewer.config.final_jpeg_quality)

"""Single-frame SAM evidence and a bounded latest-request preview worker.

Only raw frozen RGB enters SAM. Consumers validate the evidence identity before
lifting; overlays are display copies. The worker never runs model loading or
planning, and discards obsolete results rather than interrupting an HTTP request.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time

import numpy as np


def query_mask_identity(camera, query, rgb, api_url):
    return dict(camera=camera.to_dict(), query=asdict(query), api_url=api_url.rstrip('/'),
                rgb_sha256=hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest())


@dataclass(frozen=True)
class QueryMaskPreview:
    identity: dict
    mask: np.ndarray
    rgb_jpeg: bytes
    quality: dict
    seconds: float

    def require_match(self, camera, query, rgb, api_url):
        if self.identity != query_mask_identity(camera, query, rgb, api_url):
            raise ValueError("Query mask is stale; wait for the latest prompt preview")

    def save(self, query_dir):
        import cv2
        query_dir = Path(query_dir)
        frame_dir = query_dir / 'frames'
        frame_dir.mkdir(exist_ok=True)
        (frame_dir / '00000.jpg').write_bytes(self.rgb_jpeg)
        masks = query_dir / 'cached_masks'
        masks.mkdir()
        if not cv2.imwrite(str(masks / '00000.png'), (self.mask > 0).astype(np.uint8) * 255):
            raise OSError('Could not save confirmed Query mask')
        (query_dir / 'sam_quality.json').write_text(json.dumps({0: self.quality}, indent=2))
        (query_dir / 'mask_preview.json').write_text(json.dumps(
            dict(identity=self.identity, seconds=self.seconds), indent=2))
        return masks


def prepare_query_mask(camera, query, rgb, api_url, scratch_directory):
    from seg_utils.arbitrary_pipeline import _call_sam, _save_rgb
    from seg_utils.general_utils import load_masks_from_folder

    query.validate()
    if rgb.dtype != np.uint8 or rgb.shape != (camera.height, camera.width, 3):
        raise ValueError('Query preview needs the native frozen uint8 RGB image')
    identity = query_mask_identity(camera, query, rgb, api_url)
    started = time.perf_counter()
    # The API may run on another cluster node, so use the shared output directory.
    with tempfile.TemporaryDirectory(prefix='.query-preview-', dir=scratch_directory) as directory:
        frames = Path(directory) / 'frames'
        frames.mkdir()
        _save_rgb(frames / '00000.jpg', rgb)
        folder, quality = _call_sam(frames, query, api_url)
        masks = load_masks_from_folder(str(folder))
        if set(masks) != {0}:
            raise ValueError('Single-frame SAM did not return exactly the Query mask')
        mask = masks[0].copy()
        mask.setflags(write=False)
        return QueryMaskPreview(identity, mask, (frames / '00000.jpg').read_bytes(),
                                quality.get(0, {}), time.perf_counter() - started)


class LatestPreviewWorker:
    """One running request plus one replaceable pending request per browser."""

    def __init__(self, compute, publish, *, delay=0.4):
        self.compute = compute
        self.publish = publish
        self.delay = delay
        self._condition = threading.Condition()
        self._generation = 0
        self._pending = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True, name='vcar-query-preview')
        self._thread.start()

    def submit(self, request):
        with self._condition:
            self._generation += 1
            self._pending = (self._generation, time.monotonic() + self.delay, request)
            self._condition.notify()
            return self._generation

    def invalidate(self):
        with self._condition:
            self._generation += 1
            self._pending = None
            self._condition.notify()

    def close(self):
        with self._condition:
            self._closed = True
            self._generation += 1
            self._pending = None
            self._condition.notify()

    def _run(self):
        while True:
            with self._condition:
                while not self._closed:
                    if self._pending is None:
                        self._condition.wait()
                        continue
                    generation, due, request = self._pending
                    remaining = due - time.monotonic()
                    if remaining > 0:
                        self._condition.wait(remaining)
                        continue
                    self._pending = None
                    break
                if self._closed:
                    return
            result, error = None, None
            try:
                result = self.compute(request)
            except Exception as caught:
                error = caught
            with self._condition:
                current = not self._closed and generation == self._generation
            # Publish outside the condition lock; the UI also checks request identity.
            if current:
                self.publish(request, result, error)

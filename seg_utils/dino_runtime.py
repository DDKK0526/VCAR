"""Viewer-owned frozen DINO weights; every Query gets a fresh classifier head.

Prefetch imports/reads weights on CPU without touching the navigation GPU.
prepare uploads and warms the model during an explicit busy planning/execution
interval. Join preparation before taking the viewer render lock to avoid lock
inversion. No downloads, global cache or retained Query heads.
"""

from contextlib import nullcontext
import threading
import time

import numpy as np
import torch

from seg_utils.dino_gate import DinoLocalPositiveGate, validate_dino_model_path


def format_dino_status(diagnostics):
    """只展示固定字段，避免把字典花括号交给 Viser 的 MDX 解析器。"""
    labels = {
        "not_loaded": "尚未加载", "loading_cpu": "正在加载 CPU 权重",
        "cpu_ready": "CPU 权重已就绪，更新规划时预热 GPU",
        "warming": "正在预热 GPU", "ready": "已就绪", "failed": "准备失败，请重试",
    }
    label = labels.get(diagnostics.get("status"), "状态未知")
    return (f"DINO：{label}。加载 {diagnostics.get('load_seconds', 0):.2f} 秒，"
            f"预热 {diagnostics.get('warmup_seconds', 0):.2f} 秒。")


class DinoModelProvider:
    def __init__(self):
        self._lock = threading.RLock()
        self._key = None
        self._backbone = None
        self._device = None
        self._warm = False
        self.status = 'not_loaded'
        self.error = None
        self.load_seconds = 0.0
        self.warmup_seconds = 0.0
        self.load_count = 0

    def prepare(self, model_path, device='cuda', *, compute_lock=None, prefetch=False):
        with self._lock:
            try:
                path = validate_dino_model_path(model_path)
                files = sorted(p for p in path.iterdir() if p.is_file())
                key = (str(path), tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files))
                device = torch.device('cpu' if prefetch else device)
                if device.type == 'cuda' and device.index is None:
                    device = torch.device('cuda', torch.cuda.current_device())
                if self._key != key or self._backbone is None:
                    self.status, self.error = 'loading_cpu', None
                    self._backbone, self._key, self._warm = None, None, False
                    started = time.perf_counter()
                    gate = DinoLocalPositiveGate(path, 'cpu')
                    self.load_seconds = time.perf_counter() - started
                    self._backbone, self._key, self._device = gate._model, key, torch.device('cpu')
                    self.load_count += 1
                    self.status = 'cpu_ready'
                if prefetch:
                    return path, self._device, self._backbone
                if self._device != device or not self._warm:
                    self.status, self.error = 'warming', None
                    with compute_lock if compute_lock is not None else nullcontext():
                        started = time.perf_counter()
                        self._warm = False
                        self._backbone = self._backbone.to(device)
                        self._device = device
                        gate = DinoLocalPositiveGate(path, device, backbone=self._backbone)
                        gate._extract_features(np.zeros((384,384,3), np.uint8), (0,0,384,384))
                        if device.type == 'cuda':
                            torch.cuda.synchronize(device)
                        self.warmup_seconds = time.perf_counter() - started
                        self._warm = True
                self.status, self.error = 'ready', None
                return path, device, self._backbone
            except Exception as error:
                self.status, self.error = 'failed', str(error)
                raise

    def new_gate(self, model_path, device='cuda'):
        path, device, backbone = self.prepare(model_path, device)
        return DinoLocalPositiveGate(path, device, backbone=backbone)

    def diagnostics(self):
        with self._lock:
            return dict(status=self.status, error=self.error, load_seconds=self.load_seconds,
                        warmup_seconds=self.warmup_seconds, load_count=self.load_count)

    def close(self):
        with self._lock:
            self._backbone, self._key, self._device = None, None, None
            self._warm = False
            self.status = 'not_loaded'

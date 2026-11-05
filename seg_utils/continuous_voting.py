"""连续贡献投票与可核查缓存；不依赖 CUDA，也不加载 SAM/DINO。

输入按粗候选行、Observation 列排列，最后一维为 [原掩码贡献 F, 可见贡献 V,
DINO 保留贡献 G]。Query 必须先在完整场景积分再切片。DINO 撤票不变成负票，
partial 视图不投负票；硬背景否决由调用方传入。score 是贡献占比而非概率。
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


EVIDENCE_FILENAME = "continuous_evidence.npz"
QUERY_EVIDENCE_FILENAME = "rendered_evidence.npz"
EPSILON = 1e-8
METHOD_LABELS = {"three_state": "Three-state voting", "continuous": "Continuous evidence"}


@dataclass(frozen=True)
class ContinuousSelection:
    indices: np.ndarray
    has_evidence: np.ndarray
    positive_mass: np.ndarray
    negative_mass: np.ndarray
    score: np.ndarray


def aggregate(evidence, negative_views, veto, threshold):
    """Accumulate per-view float32 masses in float64, without visibility gating."""
    evidence = np.asarray(evidence)
    negative_views = np.asarray(negative_views, dtype=bool)
    veto = np.asarray(veto, dtype=bool)
    if evidence.ndim != 3 or evidence.shape[2] != 3:
        raise ValueError("Continuous evidence must have shape [candidates, views, 3]")
    if negative_views.shape != (evidence.shape[1],) or veto.shape != (len(evidence),):
        raise ValueError("Continuous evidence metadata is not row/column aligned")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Continuous threshold must be finite and in [0, 1]")
    if not np.isfinite(evidence).all() or (evidence < 0).any():
        raise ValueError("Continuous contributions must be finite and non-negative")
    positive = np.zeros(len(evidence), dtype=np.float64)
    negative = np.zeros(len(evidence), dtype=np.float64)
    for column in range(evidence.shape[1]):
        foreground, visible, gated = evidence[:, column, :].T
        positive += np.minimum(gated, visible)
        if negative_views[column]:
            negative += np.maximum(visible - foreground, 0)
    mass = positive + negative
    valid = mass > EPSILON
    score = np.divide(positive, mass, out=np.zeros_like(mass), where=valid).astype(np.float32)
    indices = np.flatnonzero(valid & (score >= threshold) & ~veto)
    return ContinuousSelection(indices, valid, positive, negative, score)


def array_digest(value):
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str((array.shape, array.dtype.str)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def file_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def query_binding(source_path, indices, observation):
    return dict(source=file_identity(source_path), indices=array_digest(indices),
                camera=observation.camera_spec.to_dict(), mask=array_digest(observation.mask),
                domain="full_scene", render_max_size=1024)


def completion_binding(source_path, coarse_path, indices, observations, masks, dino_signature):
    return dict(source=file_identity(source_path), coarse=file_identity(coarse_path),
                indices=array_digest(indices), dino=dino_signature,
                query_domain="full_scene", completion_domain="coarse", render_max_size=1024,
                observations=[dict(camera=item.camera_spec.to_dict(), mode=item.vote_mode,
                                   mask=array_digest(item.mask),
                                   gated_mask=array_digest(masks.get(item.camera_id, item.mask)))
                              for item in observations])


def save_cache(path, binding, **arrays):
    """Atomic replacement; the binding travels with the numeric evidence."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, version=1, binding=json.dumps(binding, sort_keys=True), **arrays)
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_cache(path, binding):
    """Absent caches can be built; stale or malformed caches must fail explicitly."""
    if not Path(path).exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        if data["version"].item() != 1 or json.loads(data["binding"].item()) != binding:
            raise ValueError("Continuous evidence no longer matches its source, cameras or masks; rerun segmentation")
        return {name: data[name] for name in data.files if name not in {"version", "binding"}}

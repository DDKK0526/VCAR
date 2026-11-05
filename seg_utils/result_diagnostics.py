"""保存各阶段的原模型行号，用独立显示选择查看结果，不为每阶段写 PLY。

Filter 只记录硬性背景否决；SAM/支持点/DINO 改变的是投票证据。
Voting 的 Unknown 表示当前方法没有有效证据，Removed 表示有证据但未达阈值。
连续方式另外保存正负贡献与占比；阶段显示仍使用同一套源行号。
旧实验缺失的阶段记录不能由最终结果反推；export_subset 仅留作显式导出。
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from plyfile import PlyData, PlyElement


def _cpu(value, dtype=np.int64):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def stage_decisions(votes, voting_indices, filter_removed, *, connectivity_applied=True, has_evidence=None):
    """Record actual decisions; vetoed rows must not be called voting Unknown."""
    votes = _cpu(votes, np.int8)
    removed = _cpu(filter_removed, bool)
    if votes.ndim != 2 or removed.shape != (len(votes),):
        raise ValueError('Stage evidence is not aligned with the coarse pool')
    labels = np.full(len(votes), -1, dtype=np.int8)
    valid = np.any(votes != -1, axis=1) if has_evidence is None else _cpu(has_evidence, bool)
    if valid.shape != removed.shape:
        raise ValueError("Voting evidence validity must match coarse rows")
    labels[valid] = 0
    labels[_cpu(voting_indices)] = 1
    if np.any(removed & (labels == 1)):
        raise ValueError('A background-vetoed candidate cannot pass voting')
    labels[removed] = -2
    return dict(filter_removed=removed, voting_labels=labels,
                connectivity_applied=np.asarray(connectivity_applied, dtype=bool))


def save_selection(directory, source_path, coarse_indices, selected_indices, *, stages=None):
    path = Path(source_path).resolve()
    stat = path.stat()
    coarse, selected = _cpu(coarse_indices), _cpu(selected_indices)
    if not np.isin(selected, coarse).all():
        raise ValueError('Final selection must be a subset of the coarse pool')
    if stages is not None:
        removed, labels = stages['filter_removed'], stages['voting_labels']
        if removed.shape != coarse.shape or labels.shape != coarse.shape:
            raise ValueError('Stage decisions do not match coarse rows')
        if not np.isin(selected, coarse[labels == 1]).all():
            raise ValueError('Connectivity cannot add candidates rejected by voting')
    # Readers see either the old complete selection or the new complete selection.
    with tempfile.NamedTemporaryFile(dir=directory, suffix='.npz', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, version=2, coarse_indices=coarse, selected_indices=selected,
                                source_path=str(path), source_size=stat.st_size,
                                source_mtime_ns=stat.st_mtime_ns, **(stages or {}))
            stream.flush()
            temporary.replace(Path(directory) / 'selection.npz')
        finally:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True, eq=False)
class DisplaySelection:
    """Only the viewer consumes this selection; it never changes source parameters."""
    source_path: Path
    indices: np.ndarray | None = None
    invert: bool = False
    pool_indices: np.ndarray | None = None
    description: str = ''

    @property
    def key(self):
        stat = self.source_path.stat()
        digest = hashlib.sha256()
        if self.indices is not None:
            digest.update(self.indices.tobytes())
        return (self.source_path, stat.st_size, stat.st_mtime_ns, self.invert, digest.hexdigest())

    def visible_rows(self, rows):
        if self.indices is None:
            return np.ones(len(rows), dtype=bool)
        inside = np.isin(rows, self.indices)
        return ~inside if self.invert else inside


def load_selection(directory):
    path = Path(directory) / 'selection.npz'
    if not path.exists():
        raise ValueError('This older result has no selection identities; rerun segmentation for stage diagnostics')
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    source = Path(str(arrays['source_path'].item())).resolve()
    stat = source.stat()
    if stat.st_size != arrays['source_size'].item() or stat.st_mtime_ns != arrays['source_mtime_ns'].item():
        raise ValueError('The original PLY changed since segmentation')
    return source, arrays


def diagnostic_selection(directory, kind):
    """Return a compact source-row selection, including empty sets, without PLY IO."""
    source, data = load_selection(directory)
    coarse, final = data['coarse_indices'], data['selected_indices']
    invert = False
    if kind == 'initial':
        indices = coarse
        description = 'Query mask center-projection candidates; the trusted depth band does not crop this pool.'
    elif kind in {'result', 'background'}:
        indices, invert = final, kind == 'background'
        description = 'Original scene minus final foreground; not all excluded points are confirmed background.' if invert else 'Final foreground identities; ABR only changes Gaussian scales.'
    else:
        if 'voting_labels' not in data or 'filter_removed' not in data:
            raise ValueError('No saved stage decisions (older result or query-only run); rerun with completion enabled')
        removed, labels = data['filter_removed'], data['voting_labels']
        if kind in {'filter_saved', 'filter_removed'}:
            indices = coarse[~removed if kind == 'filter_saved' else removed]
            description = 'Hard background veto only. SAM/support checks and DINO alter vote evidence, not whole-Gaussian membership.'
        elif kind in {'voting_saved', 'voting_removed', 'voting_unknown'}:
            label = {'voting_saved': 1, 'voting_removed': 0, 'voting_unknown': -1}[kind]
            indices = coarse[labels == label]
            description = 'After evidence screening: Saved passes the vote threshold; Removed has valid evidence but fails; Unknown has no usable evidence under the applied voting method. Hard vetoes are excluded.'
        elif kind in {'connectivity_saved', 'connectivity_removed'}:
            if not bool(data.get('connectivity_applied', True)):
                raise ValueError('3D connectivity has not been applied to the current voting result; use Update connectivity')
            indices = final if kind == 'connectivity_saved' else np.setdiff1d(coarse[labels == 1], final)
            description = 'Connectivity only processes Voting: Saved; Unknown never enters this stage. Removed means passed voting, then rejected here; zero is valid. Saved matches final identities before ABR.'
        else:
            raise ValueError(f'Unknown diagnostic selection: {kind}')
    return DisplaySelection(source, indices, invert, None if invert else coarse, description)


def saved_filter_removed(directory, coarse_indices, enabled):
    """Recover hard veto identity for retuning, never infer it from all-unknown votes."""
    coarse = _cpu(coarse_indices)
    if not enabled:
        return np.zeros(len(coarse), dtype=bool)
    with np.load(Path(directory) / 'background_evidence/votes.npz', allow_pickle=False) as data:
        if not np.array_equal(data['source_global_indices'], coarse):
            raise ValueError('Background veto evidence does not match coarse rows')
        return data['two_direction_veto'] | data['uncorroborated_veto']


def export_subset(source_path, destination, indices, *, invert=False):
    """Export sorted original rows, preserving every scalar Gaussian attribute."""
    source_path, destination = Path(source_path).resolve(), Path(destination).resolve()
    if source_path == destination:
        raise ValueError('Diagnostic export cannot overwrite its source')
    data = PlyData.read(str(source_path), mmap='r')
    vertices = data.elements[0].data
    if data.elements[0].name != 'vertex' or vertices.dtype.hasobject:
        raise ValueError('Diagnostic export requires scalar Gaussian vertex properties')
    indices = np.unique(np.asarray(indices, dtype=np.int64))
    if indices.size and (indices[0] < 0 or indices[-1] >= len(vertices)):
        raise ValueError('Diagnostic selection is outside the source model')
    count = len(vertices) - len(indices) if invert else len(indices)
    if count == 0:
        raise ValueError('This diagnostic subset is empty; there is no model to display')
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Construct the exact plyfile header, then stream native data in its byte order.
    empty = PlyData([PlyElement.describe(vertices[:0], 'vertex')], text=False, byte_order=data.byte_order)
    header = empty.header.replace('element vertex 0', f'element vertex {count}') + '\n'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.ply', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(header.encode('ascii'))
            for start in range(0, len(vertices), 100_000):
                end = min(start + 100_000, len(vertices))
                lo, hi = np.searchsorted(indices, [start, end])
                local = indices[lo:hi] - start
                if invert:
                    keep = np.ones(end-start, dtype=bool)
                    keep[local] = False
                    block = vertices[start:end][keep]
                else:
                    block = vertices[start:end][local]
                stream.write(block.tobytes())
        temporary.replace(destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return destination


def diagnostic_model(directory, kind):
    directory = Path(directory)
    selection = directory / 'selection.npz'
    if not selection.exists():
        raise ValueError('This older result has no saved selection identities; rerun segmentation for 3D diagnostics')
    with np.load(selection, allow_pickle=False) as data:
        source = Path(str(data['source_path'].item()))
        stat = source.stat()
        if stat.st_size != data['source_size'].item() or stat.st_mtime_ns != data['source_mtime_ns'].item():
            raise ValueError('The original PLY changed since segmentation')
        coarse, selected = data['coarse_indices'], data['selected_indices']
    evidence = selection
    if kind == 'background':
        indices, invert = selected, True
    elif kind == 'rejected':
        indices, invert = np.setdiff1d(coarse, selected), False
    elif kind == 'veto':
        evidence = directory / 'background_evidence/votes.npz'
        if not evidence.exists():
            raise ValueError('No per-Gaussian background veto evidence was saved for this result')
        with np.load(evidence, allow_pickle=False) as data:
            if not np.array_equal(coarse, data['source_global_indices']):
                raise ValueError('Background evidence is not aligned with the candidate pool')
            indices = coarse[data['two_direction_veto'] | data['uncorroborated_veto']]
        invert = False
    else:
        raise ValueError(f'Unknown diagnostic model: {kind}')
    fingerprint = hashlib.sha256(selection.read_bytes() + evidence.read_bytes()).hexdigest()[:16]
    destination = directory / 'diagnostics' / f'{kind}-{fingerprint}.ply'
    if not destination.exists():
        export_subset(source, destination, indices, invert=invert)
    return destination


def load_records(directory, stage):
    base = Path(directory) / stage
    mapping = base / 'frame_mapping.json'
    if not mapping.exists():
        return []
    manifest = json.loads(mapping.read_text())
    quality_path = base / 'mask_quality.json'
    quality = json.loads(quality_path.read_text()) if quality_path.exists() else []
    by_frame = {row['sam_frame_idx']: row for row in quality}
    # Copied historical result directories often contain stale absolute paths.
    folder = Path(manifest.get('mask_folder') or '')
    local = base / folder.parent.name / folder.name
    if local.is_dir():
        folder = local
    records = []
    for frame in manifest['frames']:
        index = frame['sam_frame_idx']
        row = dict(frame, **{k:v for k,v in by_frame.get(index, {}).items() if k not in frame})
        masks = [folder / f'{index:05d}{ext}' for ext in ('.png', '.jpg')]
        row['mask_path'] = next((p for p in masks if p.is_file()), None)
        row['rgb_path'] = base / 'frames' / f'{index:05d}.jpg'
        row['query_rgb_path'] = Path(directory) / 'query/frames/00000.jpg'
        row['patch_path'] = base / 'dino_local_positive' / ('query_patches.npz' if index == 0 else f'patches/{index:05d}.npz')
        row['gated_path'] = base / 'dino_local_positive/masks' / f'{index:05d}.png'
        records.append(row)
    return records


def evidence_image(record, layer):
    path = record['rgb_path']
    if record['sam_frame_idx'] == 0 and layer in ('DINO scores', 'Query training labels'):
        path = record['query_rgb_path']
    rgb = cv2.imread(str(path))
    if rgb is None:
        raise ValueError('Saved RGB frame is unavailable')
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    if layer == 'RGB':
        return rgb
    if layer in ('DINO scores', 'Query training labels'):
        path = record['patch_path']
        if not path.exists():
            raise ValueError('Patch diagnostics unavailable: DINO was disabled, skipped, or this is an older result')
        with np.load(path, allow_pickle=False) as data:
            x0,y0,x1,y1 = data['crop'].astype(int)
            if layer == 'DINO scores':
                if 'scores' not in data:
                    raise ValueError('No classifier scores: Query training was skipped')
                values = data['scores']
                color = cv2.applyColorMap(np.uint8(np.clip(values,0,1)*255), cv2.COLORMAP_TURBO)[...,::-1]
            else:
                if 'labels' not in data:
                    raise ValueError('Training labels are only available for the Query')
                labels = data['labels']
                color = np.full((*labels.shape,3), 140, np.uint8)
                color[labels == 1] = [30,220,80]
                color[labels == 0] = [240,90,60]
        # Preserve RGB outside the crop: it was not evaluated.
        enlarged = cv2.resize(color, (x1-x0,y1-y0), interpolation=cv2.INTER_NEAREST)
        rgb[y0:y1,x0:x1] = (rgb[y0:y1,x0:x1]*.3 + enlarged*.7).astype(np.uint8)
        cv2.rectangle(rgb,(x0,y0),(x1-1,y1-1),(255,255,255),2)
        return rgb
    if record['mask_path'] is None:
        raise ValueError('No saved usable mask for this frame')
    mask = cv2.imread(str(record['mask_path']), cv2.IMREAD_GRAYSCALE) > 128
    color = np.array([30,220,80])
    if layer == 'DINO removed positives':
        if not record['gated_path'].exists():
            raise ValueError('No DINO gated mask for this frame')
        mask &= cv2.imread(str(record['gated_path']), cv2.IMREAD_GRAYSCALE) <= 128
        color = np.array([255,80,60])
    rgb[mask] = (rgb[mask]*.6 + color*.4).astype(np.uint8)
    return rgb

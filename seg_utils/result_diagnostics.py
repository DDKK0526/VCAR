"""Stage-wise source-row diagnostics and zero-copy 3D display selections.

Usage:
    stages = stage_decisions(
        pool_size=len(coarse_indices),
        voting_pool_indices=voting_pool_idx,
        has_evidence=continuous_sel.has_evidence,
        hidden_bg_kept_pool_indices=fg1_pool_idx,
        hidden_bg_applied=True,
    )
    save_selection(
        directory, source_path, coarse_indices, final_fg_indices,
        baseline_indices=fg1_global_indices,
        edge_pruned_indices=pruned_speck_indices,
        stages=stages,
        ownership_indices=ownership_extra,
        contour_prune_indices=contour_pruned,
    )
    selection = diagnostic_selection(directory, "contour_prune_removed")

Persists source-model row indices for every pipeline stage in ``selection.npz``
so the interactive 3D viewer can switch between any stage (coarse pool, voting,
hidden-BG filter, edge refinement pruned specks, exposure cleanup, contour
prune, final foreground, and final background) without writing extra PLY files.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

ACTIVE_VERSION_FILENAME = "active_version.json"


def resolve_active_result_dir(directory: str | Path) -> Path:
    """Return the currently published revision directory, or ``directory`` itself."""
    root = Path(directory).resolve()
    marker = root / ACTIVE_VERSION_FILENAME
    if not marker.is_file():
        return root
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read {ACTIVE_VERSION_FILENAME}: {error}") from error
    rel = payload.get("version") if isinstance(payload, dict) else None
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError(f"Invalid version pointer in {marker}")
    target = (root / rel).resolve()
    try:
        target.relative_to(root)
    except ValueError as error:
        raise ValueError(f"Published version escapes result root: {rel}") from error
    if not target.is_dir():
        raise ValueError(f"Published version directory is missing: {target}")
    return target


def publish_result_version(
    root_dir: str | Path,
    version_dir: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomically switch ``root_dir/active_version.json`` to ``version_dir``."""
    root = Path(root_dir).resolve()
    target = Path(version_dir).resolve()
    if not target.is_dir():
        raise ValueError(f"Staged version directory does not exist: {target}")
    try:
        rel = target.relative_to(root).as_posix()
    except ValueError as error:
        raise ValueError(
            f"Staged version {target} is not inside result root {root}"
        ) from error

    payload: dict[str, Any] = {}
    if metadata:
        payload.update(metadata)
    payload["version"] = rel

    marker = root / ACTIVE_VERSION_FILENAME
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=root,
            prefix=".active_version_",
            suffix=".json",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, marker)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return marker


def load_published_result(root_dir: str | Path) -> dict[str, Any]:
    """Resolve the coherent set of artifacts for the currently active result version."""
    root = Path(root_dir).resolve()
    active = resolve_active_result_dir(root)
    params_path = active / "segmentation_params.json"
    params: dict[str, Any] = {}
    if params_path.is_file():
        params = json.loads(params_path.read_text(encoding="utf-8"))
    bg_path = active / "background.ply"
    return {
        "root_dir": root,
        "active_dir": active,
        "seg_path": active / "segment.ply",
        "background_path": bg_path if bg_path.is_file() else None,
        "selection_path": active / "selection.npz",
        "params_path": params_path,
        "params": params,
    }

import cv2
import numpy as np
from plyfile import PlyData, PlyElement


def _cpu(value: Any, dtype: Any = np.int64) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def stage_decisions(
    pool_size_or_votes: int | np.ndarray | Any,
    voting_indices: Any,
    has_evidence: Any = None,
    *,
    hidden_bg_kept_pool_indices: Any = None,
    hidden_bg_applied: bool = True,
) -> dict[str, np.ndarray]:
    """Record per-coarse-row voting and hidden-background filter decisions."""
    if isinstance(pool_size_or_votes, (int, np.integer)):
        pool_len = int(pool_size_or_votes)
        valid = (
            np.ones(pool_len, dtype=bool)
            if has_evidence is None
            else _cpu(has_evidence, bool)
        )
    else:
        votes_arr = _cpu(pool_size_or_votes, np.int8)
        pool_len = len(votes_arr)
        valid = (
            np.any(votes_arr != -1, axis=1)
            if has_evidence is None
            else _cpu(has_evidence, bool)
        )

    if valid.shape != (pool_len,):
        raise ValueError("Voting evidence validity must match coarse rows")

    labels = np.full(pool_len, -1, dtype=np.int8)
    labels[valid] = 0
    vote_idx = _cpu(voting_indices, np.int64)
    if vote_idx.size and (int(vote_idx.min()) < 0 or int(vote_idx.max()) >= pool_len):
        raise ValueError("Voting indices are outside the coarse pool")
    labels[vote_idx] = 1

    hidden_bg_removed = np.zeros(pool_len, dtype=bool)
    if hidden_bg_kept_pool_indices is not None and hidden_bg_applied:
        kept_idx = _cpu(hidden_bg_kept_pool_indices, np.int64)
        kept_mask = np.zeros(pool_len, dtype=bool)
        if kept_idx.size:
            kept_mask[kept_idx] = True
        if np.any(kept_mask & (labels != 1)):
            raise ValueError(
                "Hidden-BG filter cannot add candidates rejected by continuous voting"
            )
        hidden_bg_removed = (labels == 1) & (~kept_mask)

    return dict(
        voting_labels=labels,
        hidden_bg_removed=hidden_bg_removed,
        hidden_bg_applied=np.asarray(bool(hidden_bg_applied), dtype=bool),
    )


def save_selection(
    directory: str | Path,
    source_path: str | Path,
    coarse_indices: Any,
    selected_indices: Any,
    *,
    baseline_indices: Any = None,
    edge_pruned_indices: Any = (),
    stages: dict[str, Any] | None = None,
    ownership_indices: Any = (),
    contour_prune_indices: Any = (),
) -> None:
    """Atomically write all stage row identities into selection.npz."""
    path = Path(source_path).resolve()
    stat = path.stat()
    coarse = _cpu(coarse_indices)
    selected = _cpu(selected_indices)
    baseline = selected if baseline_indices is None else _cpu(baseline_indices)
    edge_pruned = _cpu(edge_pruned_indices)

    if not np.isin(selected, coarse).all() or not np.isin(baseline, coarse).all():
        raise ValueError("Foreground selections must be subsets of the coarse pool")
    if stages is not None:
        labels = stages["voting_labels"]
        if labels.shape != coarse.shape:
            raise ValueError("Stage decisions do not match coarse rows")
        if not np.isin(baseline, coarse[labels == 1]).all():
            raise ValueError(
                "Hidden-BG filter baseline cannot include rows rejected by voting"
            )

    arrays: dict[str, Any] = dict(
        version=3,
        coarse_indices=coarse,
        selected_indices=selected,
        baseline_indices=baseline,
        edge_pruned_indices=np.unique(edge_pruned),
        source_path=str(path),
        source_size=stat.st_size,
        source_mtime_ns=stat.st_mtime_ns,
        **(stages or {}),
    )
    _set_ownership_rows(arrays, ownership_indices)
    _set_contour_prune_rows(arrays, contour_prune_indices)
    _write_selection(directory, arrays)


def _set_ownership_rows(data: dict[str, Any], indices: Any) -> None:
    indices = _cpu(indices)
    coarse = data["coarse_indices"]
    if not np.isin(indices, coarse).all() or np.isin(
        indices, data["selected_indices"]
    ).any():
        raise ValueError(
            "Exposure cleanup rows must be coarse rows outside the final foreground"
        )
    data["ownership_indices"] = np.unique(indices)


def _set_contour_prune_rows(data: dict[str, Any], indices: Any) -> None:
    indices = _cpu(indices)
    if np.isin(indices, data["selected_indices"]).any():
        raise ValueError("Contour prune rows cannot overlap the final foreground")
    data["contour_prune_indices"] = np.unique(indices)


def _write_selection(directory: str | Path, arrays: dict[str, Any]) -> None:
    directory = Path(directory)
    with tempfile.NamedTemporaryFile(
        dir=directory, suffix=".npz", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            temporary.replace(directory / "selection.npz")
        finally:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True, eq=False)
class DisplaySelection:
    """Only the viewer consumes this selection; it never mutates source parameters."""

    source_path: Path
    indices: np.ndarray | None = None
    invert: bool = False
    pool_indices: np.ndarray | None = None
    description: str = ""

    @property
    def key(self) -> tuple[Any, ...]:
        stat = self.source_path.stat()
        digest = hashlib.sha256()
        if self.indices is not None:
            digest.update(self.indices.tobytes())
        return (
            self.source_path,
            stat.st_size,
            stat.st_mtime_ns,
            self.invert,
            digest.hexdigest(),
        )

    def visible_rows(self, rows: np.ndarray) -> np.ndarray:
        if self.indices is None:
            return np.ones(len(rows), dtype=bool)
        inside = np.isin(rows, self.indices)
        return ~inside if self.invert else inside


def load_selection(
    directory: str | Path, *, resolve_active: bool = True
) -> tuple[Path, dict[str, Any]]:
    """Load validated identities from the active or already pinned result."""
    resolved = resolve_active_result_dir(directory) if resolve_active else Path(directory)
    path = resolved / "selection.npz"
    if not path.exists():
        raise ValueError(
            "This older result has no selection identities; rerun segmentation for stage diagnostics"
        )
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    source = Path(str(arrays["source_path"].item())).resolve()
    stat = source.stat()
    if (
        stat.st_size != arrays["source_size"].item()
        or stat.st_mtime_ns != arrays["source_mtime_ns"].item()
    ):
        raise ValueError("The original PLY changed since segmentation")
    return source, arrays


def update_selection_ownership(
    directory: str | Path,
    data: dict[str, Any],
    ownership_indices: Any,
    contour_prune_indices: Any = None,
) -> None:
    """Update background removal identities while preserving foreground decisions."""
    _set_ownership_rows(data, ownership_indices)
    if contour_prune_indices is not None:
        _set_contour_prune_rows(data, contour_prune_indices)
    _write_selection(directory, data)


def update_selection_refinement(
    directory: str | Path,
    data: dict[str, Any],
    selected_indices: Any,
    edge_pruned_indices: Any = (),
    *,
    ownership_indices: Any = None,
    contour_prune_indices: Any = None,
) -> None:
    """Update final foreground, speck, and optional background-cleanup identities."""
    selected = _cpu(selected_indices)
    coarse = data["coarse_indices"]
    if not np.isin(selected, coarse).all():
        raise ValueError("Refined foreground must be a subset of the coarse pool")
    data["selected_indices"] = selected
    data["edge_pruned_indices"] = np.unique(_cpu(edge_pruned_indices))
    if ownership_indices is not None:
        _set_ownership_rows(data, ownership_indices)
    elif "ownership_indices" in data:
        data["ownership_indices"] = np.setdiff1d(data["ownership_indices"], selected)
    if contour_prune_indices is not None:
        _set_contour_prune_rows(data, contour_prune_indices)
    elif "contour_prune_indices" in data:
        data["contour_prune_indices"] = np.setdiff1d(
            data["contour_prune_indices"], selected
        )
    _write_selection(directory, data)


def removal_indices(
    foreground: Any,
    ownership_indices: Any = (),
    contour_prune_indices: Any = (),
) -> np.ndarray:
    """Source rows removed from the original scene across foreground and 2-stage BG cleanup."""
    removed = _cpu(foreground)
    if len(ownership_indices):
        removed = np.union1d(removed, _cpu(ownership_indices))
    if len(contour_prune_indices):
        removed = np.union1d(removed, _cpu(contour_prune_indices))
    return removed


def diagnostic_selection(directory: str | Path, kind: str) -> DisplaySelection:
    """Return a compact source-row selection without writing diagnostic PLY files."""
    source, data = load_selection(directory)
    coarse = data["coarse_indices"]
    final = data["selected_indices"]
    baseline = data.get("baseline_indices", final)
    edge_pruned = data.get("edge_pruned_indices", np.empty(0, dtype=np.int64))
    ownership = data.get("ownership_indices", np.empty(0, dtype=np.int64))
    contour_pruned = data.get("contour_prune_indices", np.empty(0, dtype=np.int64))
    invert = False
    pool_scope: np.ndarray | None = coarse

    if kind == "initial":
        indices = coarse
        description = (
            "Query mask center-projection candidates; the trusted depth band does not crop this pool."
        )
    elif kind == "result":
        indices = final
        description = (
            "Final foreground identities after edge refinement and collapsed-speck cleanup."
        )
    elif kind == "background":
        indices = removal_indices(final, ownership, contour_pruned)
        invert = True
        pool_scope = None
        description = (
            f"Original scene after removing foreground, {len(ownership):,} exposure-cleanup rows, "
            f"and {len(contour_pruned):,} contour-prune rows."
        )
    elif kind == "ownership_before":
        indices = final
        invert = True
        pool_scope = None
        description = "Original scene after removing the extracted foreground alone."
    elif kind == "ownership_removed":
        indices = ownership
        description = "Stage 1 (Exposure Cleanup): newly exposed coarse remnants removed from background."
    elif kind == "contour_prune_removed":
        indices = contour_pruned
        pool_scope = None
        description = (
            "Stage 2 (Inpaint Contour Prune): boundary contour and shadow Gaussians removed from background."
        )
    elif kind == "edge_pruned":
        indices = edge_pruned
        description = (
            "Collapsed boundary pinpoint specks and faded floaters cleared during edge refinement."
        )
    else:
        if "voting_labels" not in data:
            raise ValueError(
                "No saved stage decisions (older result or query-only run); rerun with completion enabled"
            )
        labels = data["voting_labels"]
        hidden_removed = data.get(
            "hidden_bg_removed", np.zeros(len(coarse), dtype=bool)
        )
        if kind in {"voting_saved", "voting_removed", "voting_unknown"}:
            label = {"voting_saved": 1, "voting_removed": 0, "voting_unknown": -1}[kind]
            indices = coarse[labels == label]
            description = (
                "Three-zone continuous voting: Passed meets the contribution threshold; "
                "Rejected has evidence below threshold; Unseen has no usable evidence."
            )
        elif kind == "hidden_bg_saved":
            indices = coarse[(labels == 1) & (~hidden_removed)]
            description = (
                "Baseline foreground (F1) retained after stripping hidden under-surface background and visual-hull violators."
            )
        elif kind == "hidden_bg_removed":
            indices = coarse[hidden_removed]
            description = (
                "Gaussians that passed continuous voting (F0) but were stripped by the hidden-background and visual-hull filter."
            )
        else:
            raise ValueError(f"Unknown diagnostic selection: {kind}")
    return DisplaySelection(source, indices, invert, pool_scope, description)


def export_subset(
    source_path: str | Path,
    destination: str | Path,
    indices: Any,
    *,
    invert: bool = False,
    allow_empty: bool = False,
) -> Path:
    """Export sorted original rows, preserving every scalar Gaussian attribute."""
    source_path = Path(source_path).resolve()
    destination = Path(destination).resolve()
    if source_path == destination:
        raise ValueError("Diagnostic export cannot overwrite its source")
    data = PlyData.read(str(source_path), mmap="r")
    vertices = data.elements[0].data
    if data.elements[0].name != "vertex" or vertices.dtype.hasobject:
        raise ValueError("Diagnostic export requires scalar Gaussian vertex properties")
    indices = np.unique(np.asarray(indices, dtype=np.int64))
    if indices.size and (indices[0] < 0 or indices[-1] >= len(vertices)):
        raise ValueError("Diagnostic selection is outside the source model")
    count = len(vertices) - len(indices) if invert else len(indices)
    if count == 0 and not allow_empty:
        raise ValueError("This diagnostic subset is empty; there is no model to display")
    destination.parent.mkdir(parents=True, exist_ok=True)
    empty = PlyData(
        [PlyElement.describe(vertices[:0], "vertex")],
        text=False,
        byte_order=data.byte_order,
    )
    header = (
        empty.header.replace("element vertex 0", f"element vertex {count}") + "\n"
    )
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, suffix=".ply", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(header.encode("ascii"))
            for start in range(0, len(vertices), 100_000):
                end = min(start + 100_000, len(vertices))
                lo, hi = np.searchsorted(indices, [start, end])
                local = indices[lo:hi] - start
                if invert:
                    keep = np.ones(end - start, dtype=bool)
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


def diagnostic_model(directory: str | Path, kind: str) -> Path:
    directory = resolve_active_result_dir(directory)
    selection = directory / "selection.npz"
    if not selection.exists():
        raise ValueError(
            "This older result has no saved selection identities; rerun segmentation for 3D diagnostics"
        )
    with np.load(selection, allow_pickle=False) as data:
        source = Path(str(data["source_path"].item()))
        stat = source.stat()
        if (
            stat.st_size != data["source_size"].item()
            or stat.st_mtime_ns != data["source_mtime_ns"].item()
        ):
            raise ValueError("The original PLY changed since segmentation")
        coarse = data["coarse_indices"]
        selected = data["selected_indices"]
        ownership = data.get("ownership_indices", ())
        contour_pruned = data.get("contour_prune_indices", ())
    if kind == "background":
        indices = removal_indices(selected, ownership, contour_pruned)
        invert = True
    elif kind == "rejected":
        indices = np.setdiff1d(coarse, selected)
        invert = False
    else:
        raise ValueError(f"Unknown diagnostic model: {kind}")
    fingerprint = hashlib.sha256(selection.read_bytes()).hexdigest()[:16]
    destination = directory / "diagnostics" / f"{kind}-{fingerprint}.ply"
    if not destination.exists():
        export_subset(source, destination, indices, invert=invert)
    return destination


def load_records(directory: str | Path, stage: str) -> list[dict[str, Any]]:
    base = Path(directory) / stage
    mapping = base / "frame_mapping.json"
    if not mapping.exists():
        return []
    manifest = json.loads(mapping.read_text(encoding="utf-8"))
    quality_path = base / "mask_quality.json"
    quality = (
        json.loads(quality_path.read_text(encoding="utf-8"))
        if quality_path.exists()
        else []
    )
    by_frame = {row["sam_frame_idx"]: row for row in quality}
    folder = Path(manifest.get("mask_folder") or "")
    local = base / folder.parent.name / folder.name
    if local.is_dir():
        folder = local
    records = []
    for frame in manifest["frames"]:
        index = frame["sam_frame_idx"]
        row = dict(
            frame,
            **{k: v for k, v in by_frame.get(index, {}).items() if k not in frame},
        )
        masks = [folder / f"{index:05d}{ext}" for ext in (".png", ".jpg")]
        row["mask_path"] = next((p for p in masks if p.is_file()), None)
        row["rgb_path"] = base / "frames" / f"{index:05d}.jpg"
        row["query_rgb_path"] = Path(directory) / "query/frames/00000.jpg"
        row["patch_path"] = (
            base
            / "dino_local_positive"
            / ("query_patches.npz" if index == 0 else f"patches/{index:05d}.npz")
        )
        row["gated_path"] = base / "dino_local_positive/masks" / f"{index:05d}.png"
        row["exempt_path"] = (
            base / "dino_local_positive/exempt_masks" / f"{index:05d}.png"
        )
        records.append(row)
    return records


def evidence_image(record: dict[str, Any], layer: str) -> np.ndarray:
    path = record["rgb_path"]
    if record["sam_frame_idx"] == 0 and layer in (
        "DINO scores",
        "Query training labels",
    ):
        path = record["query_rgb_path"]
    rgb = cv2.imread(str(path))
    if rgb is None:
        raise ValueError("Saved RGB frame is unavailable")
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    if layer == "RGB":
        return rgb
    if layer in ("DINO scores", "Query training labels"):
        path = record["patch_path"]
        if not path.exists():
            raise ValueError(
                "Patch diagnostics unavailable: DINO was disabled, skipped, or this is an older result"
            )
        with np.load(path, allow_pickle=False) as data:
            x0, y0, x1, y1 = data["crop"].astype(int)
            if layer == "DINO scores":
                if "scores" not in data:
                    raise ValueError("No classifier scores: Query training was skipped")
                values = data["scores"]
                color = cv2.applyColorMap(
                    np.uint8(np.clip(values, 0, 1) * 255), cv2.COLORMAP_TURBO
                )[..., ::-1]
            else:
                if "labels" not in data:
                    raise ValueError("Training labels are only available for the Query")
                labels = data["labels"]
                color = np.full((*labels.shape, 3), 140, np.uint8)
                color[labels == 1] = [30, 220, 80]
                color[labels == 0] = [240, 90, 60]
        enlarged = cv2.resize(
            color, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST
        )
        rgb[y0:y1, x0:x1] = (rgb[y0:y1, x0:x1] * 0.3 + enlarged * 0.7).astype(
            np.uint8
        )
        cv2.rectangle(rgb, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 255), 2)
        return rgb
    if record["mask_path"] is None:
        raise ValueError("No saved usable mask for this frame")
    mask = cv2.imread(str(record["mask_path"]), cv2.IMREAD_GRAYSCALE) > 128
    color = np.array([30, 220, 80])
    if layer == "DINO removed positives":
        if not record["gated_path"].exists():
            raise ValueError("No DINO gated mask for this frame")
        mask &= cv2.imread(str(record["gated_path"]), cv2.IMREAD_GRAYSCALE) <= 128
        color = np.array([255, 80, 60])
    elif layer == "DINO negative exemptions":
        exempt_path = record.get("exempt_path")
        if exempt_path is None or not Path(exempt_path).exists():
            raise ValueError("No DINO negative-exemption mask for this frame")
        mask = cv2.imread(str(exempt_path), cv2.IMREAD_GRAYSCALE) > 128
        color = np.array([40, 190, 255])
    rgb[mask] = (rgb[mask] * 0.6 + color * 0.4).astype(np.uint8)
    return rgb

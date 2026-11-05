"""Run reproducible view-planning ablations on an arbitrary-view result.

This utility deliberately keeps production segmentation unchanged.  It
compares the existing orbit sequence with two six-face camera sequences:

* six faces directly adjacent in the SAM video;
* the same six voting faces with two tracking-only bridge frames per edge.

The output contains cameras, rendered frames, raw SAM diagnostics, selected
PLY files, query-view previews, and a machine-readable summary.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any

import cv2
import numpy as np
import torch

from gaussiansplatting.scene.gaussian_model import GaussianModel

from seg_utils.camera_types import CameraSpec
from seg_utils.ensemble_utils import ensemble, mask_inverse
from seg_utils.general_utils import save_gs
from seg_utils.ply_validation import inspect_3dgs_ply
from seg_utils.render_utils import render_gsplat_camera
from seg_utils.view_planner import _look_at_world_to_camera


FACE_ORDER = ("front", "right", "top", "back", "left", "bottom")
BRIDGE_FRAMES_PER_EDGE = 2


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-dir",
        type=Path,
        required=True,
        help="Existing arbitrary-view output containing coarse.ply and cameras.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New empty directory for generated ablation artifacts.",
    )
    parser.add_argument(
        "--sam-checkpoint",
        type=Path,
        default=Path("sam3/weights/sam3.pt"),
    )
    parser.add_argument(
        "--skip-orbit-rerun",
        action="store_true",
        help="Do not rerun SAM on the existing orbit frames.",
    )
    return parser.parse_args()


def _camera_from_dict(value: dict[str, Any]) -> CameraSpec:
    return CameraSpec(
        camera_id=value["camera_id"],
        width=int(value["width"]),
        height=int(value["height"]),
        intrinsics=np.asarray(value["intrinsics"], dtype=np.float32),
        world_to_camera=np.asarray(value["world_to_camera"], dtype=np.float32),
        source=value["source"],
        source_index=value.get("source_index"),
        image_name=value.get("image_name"),
        znear=float(value.get("znear", 0.01)),
        zfar=float(value.get("zfar", 100.0)),
    )


def _load_sample(sample_dir: Path) -> dict[str, Any]:
    required = (
        "coarse.ply",
        "cameras.json",
        "segmentation_params.json",
        "view_plan.json",
    )
    for name in required:
        if not (sample_dir / name).is_file():
            raise FileNotFoundError(f"Missing {name} in {sample_dir}")

    params = json.loads((sample_dir / "segmentation_params.json").read_text())
    plan = json.loads((sample_dir / "view_plan.json").read_text())
    camera_values = json.loads((sample_dir / "cameras.json").read_text())["cameras"]
    cameras = [_camera_from_dict(item) for item in camera_values]
    query_id = params["query"]["camera_id"]
    query_matches = [item for item in cameras if item.camera_id == query_id]
    if len(query_matches) != 1:
        raise ValueError(f"Expected exactly one query camera, found {len(query_matches)}")
    return {
        "params": params,
        "plan": plan,
        "cameras": cameras,
        "query": query_matches[0],
    }


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        raise ValueError("Cannot normalize a zero vector")
    return (vector / norm).astype(np.float32)


def _object_frame(query: CameraSpec, target: np.ndarray) -> dict[str, np.ndarray]:
    front = _normalize(query.position - target)
    camera_to_world = np.linalg.inv(query.world_to_camera)
    right = camera_to_world[:3, 0].astype(np.float32)
    right = _normalize(right - front * float(np.dot(right, front)))
    top = _normalize(np.cross(front, right))
    return {
        "front": front,
        "right": right,
        "top": top,
        "back": -front,
        "left": -right,
        "bottom": -top,
    }


def _preferred_up(
    direction: np.ndarray,
    frame: dict[str, np.ndarray],
) -> np.ndarray:
    top = frame["top"]
    if abs(float(np.dot(direction, top))) < 0.9:
        return top
    return -frame["front"]


def _fit_face_distance(
    xyz: np.ndarray,
    target: np.ndarray,
    direction: np.ndarray,
    preferred_up: np.ndarray,
    intrinsics: np.ndarray,
    width: int,
    height: int,
    minimum_distance: float,
    planning_radius: float,
) -> float:
    """Fit a robust target subset with 20% image margin."""
    relative = xyz - target[None, :]
    radial = np.linalg.norm(relative, axis=1)
    support = relative[radial <= planning_radius * 1.5]
    if len(support) < 32:
        support = relative

    provisional = _look_at_world_to_camera(
        target + direction * minimum_distance,
        target,
        preferred_up,
    )
    right = provisional[0, :3]
    screen_up = -provisional[1, :3]
    toward_camera = support @ direction
    horizontal = np.abs(support @ right)
    vertical = np.abs(support @ screen_up)
    tan_x = width / (2.0 * float(intrinsics[0, 0]))
    tan_y = height / (2.0 * float(intrinsics[1, 1]))
    horizontal_need = toward_camera + horizontal / max(0.8 * tan_x, 1e-6)
    vertical_need = toward_camera + vertical / max(0.8 * tan_y, 1e-6)
    robust_need = max(
        float(np.quantile(horizontal_need, 0.99)),
        float(np.quantile(vertical_need, 0.99)),
    )
    return max(float(minimum_distance), robust_need * 1.05)


def _make_face_camera(
    name: str,
    direction: np.ndarray,
    distance: float,
    target: np.ndarray,
    query: CameraSpec,
    frame: dict[str, np.ndarray],
    source_index: int,
) -> CameraSpec:
    return CameraSpec(
        camera_id=f"cube_{name}",
        width=query.width,
        height=query.height,
        intrinsics=query.intrinsics,
        world_to_camera=_look_at_world_to_camera(
            target + direction * distance,
            target,
            _preferred_up(direction, frame),
        ),
        source="virtual",
        source_index=source_index,
        image_name=f"cube_{name}",
        znear=query.znear,
        zfar=max(query.zfar, distance + 8.0 * float(distance)),
    )


def _build_six_face_cameras(
    query: CameraSpec,
    target: np.ndarray,
    planning_radius: float,
    safe_distance: float,
    xyz: np.ndarray,
) -> tuple[list[CameraSpec], dict[str, np.ndarray], dict[str, float]]:
    frame = _object_frame(query, target)
    directions = {name: frame[name] for name in FACE_ORDER}
    distances: dict[str, float] = {"front": float(np.linalg.norm(query.position - target))}
    anchors = [query]
    for index, name in enumerate(FACE_ORDER[1:], start=1):
        distances[name] = _fit_face_distance(
            xyz=xyz,
            target=target,
            direction=directions[name],
            preferred_up=_preferred_up(directions[name], frame),
            intrinsics=query.intrinsics,
            width=query.width,
            height=query.height,
            minimum_distance=safe_distance,
            planning_radius=planning_radius,
        )
        anchors.append(
            _make_face_camera(
                name=name,
                direction=directions[name],
                distance=distances[name],
                target=target,
                query=query,
                frame=frame,
                source_index=index,
            )
        )
    return anchors, directions, distances


def _slerp(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
    cosine = float(np.clip(np.dot(first, second), -1.0, 1.0))
    angle = math.acos(cosine)
    if angle < 1e-7:
        return first.copy()
    return _normalize(
        math.sin((1.0 - fraction) * angle) / math.sin(angle) * first
        + math.sin(fraction * angle) / math.sin(angle) * second
    )


def _build_bridge_sequence(
    anchors: list[CameraSpec],
    directions: dict[str, np.ndarray],
    distances: dict[str, float],
    target: np.ndarray,
    query: CameraSpec,
) -> tuple[list[CameraSpec], list[int]]:
    frame = _object_frame(query, target)
    sequence = [anchors[0]]
    anchor_indices = [0]
    source_index = 0
    for edge_index in range(len(FACE_ORDER) - 1):
        first_name = FACE_ORDER[edge_index]
        second_name = FACE_ORDER[edge_index + 1]
        for bridge_index in range(BRIDGE_FRAMES_PER_EDGE):
            fraction = (bridge_index + 1) / (BRIDGE_FRAMES_PER_EDGE + 1)
            direction = _slerp(
                directions[first_name], directions[second_name], fraction
            )
            distance = (
                distances[first_name] * (1.0 - fraction)
                + distances[second_name] * fraction
            )
            source_index += 1
            sequence.append(
                _make_face_camera(
                    name=f"bridge_{first_name}_{second_name}_{bridge_index}",
                    direction=direction,
                    distance=distance,
                    target=target,
                    query=query,
                    frame=frame,
                    source_index=source_index,
                )
            )
        source_index += 1
        next_anchor = anchors[edge_index + 1]
        sequence.append(
            CameraSpec(
                camera_id=next_anchor.camera_id,
                width=next_anchor.width,
                height=next_anchor.height,
                intrinsics=next_anchor.intrinsics,
                world_to_camera=next_anchor.world_to_camera,
                source=next_anchor.source,
                source_index=source_index,
                image_name=next_anchor.image_name,
                znear=next_anchor.znear,
                zfar=next_anchor.zfar,
            )
        )
        anchor_indices.append(len(sequence) - 1)
    return sequence, anchor_indices


def _save_cameras(
    path: Path,
    cameras: list[CameraSpec],
    anchor_indices: list[int],
) -> None:
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "anchor_indices": anchor_indices,
                "cameras": [item.to_dict() for item in cameras],
            },
            indent=2,
        )
    )


def _render_sequence(
    gaussians: GaussianModel,
    cameras: list[CameraSpec],
    output_dir: Path,
) -> dict[str, Any]:
    frame_dir = output_dir / "frames"
    frame_dir.mkdir(parents=True)
    background = torch.ones(3, dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    started = time.perf_counter()
    alpha_coverage = []
    for index, spec in enumerate(cameras):
        camera = spec.to_render_camera()
        image, alphas, _ = render_gsplat_camera(
            gaussians,
            camera,
            spec.width,
            spec.height,
            znear=spec.znear,
            zfar=spec.zfar,
            backgrounds=background,
        )
        alpha_coverage.append(float((alphas > 0.01).float().mean().detach().cpu()))
        cv2.imwrite(
            str(frame_dir / f"{index:05d}.jpg"),
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
        )
        del camera, alphas
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return {
        "seconds": elapsed,
        "milliseconds_per_frame": elapsed * 1000.0 / len(cameras),
        "alpha_coverage": alpha_coverage,
    }


def _tensor_scalar(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return float(value.detach().float().mean().cpu())
    return float(value)


def _mask_diagnostics(mask: np.ndarray, logits: np.ndarray) -> dict[str, Any]:
    components, _, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    component_areas = stats[1:, cv2.CC_STAT_AREA]
    foreground_area = int(mask.sum())
    largest_share = (
        float(component_areas.max() / foreground_area)
        if foreground_area and len(component_areas)
        else 0.0
    )
    stable_high = logits > 0.05
    stable_low = logits > -0.05
    stability = float(stable_high.sum() / max(int(stable_low.sum()), 1))
    return {
        "mask_area_ratio": float(mask.mean()),
        "component_count": int(components - 1),
        "largest_component_share": largest_share,
        "logit_stability_0_05": stability,
    }


def _run_tracker(
    tracker: Any,
    frame_dir: Path,
    query_config: dict[str, Any],
    output_dir: Path,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    mask_dir = output_dir / "masks"
    seg_dir = output_dir / "segframes"
    mask_dir.mkdir(parents=True)
    seg_dir.mkdir(parents=True)
    first_frame = cv2.imread(str(frame_dir / "00000.jpg"))
    if first_frame is None:
        raise FileNotFoundError(frame_dir / "00000.jpg")
    height, width = first_frame.shape[:2]

    inference_state = tracker.init_state(video_path=str(frame_dir))
    points = query_config.get("foreground_points", []) + query_config.get(
        "background_points", []
    )
    labels = [1] * len(query_config.get("foreground_points", [])) + [0] * len(
        query_config.get("background_points", [])
    )
    points_rel = None
    labels_tensor = None
    if points:
        points_rel = torch.tensor(
            [[x / width, y / height] for x, y in points], dtype=torch.float32
        )
        labels_tensor = torch.tensor(labels, dtype=torch.int32)
    box_rel = None
    if query_config.get("box"):
        x1, y1, x2, y2 = query_config["box"]
        box_rel = np.asarray(
            [[x1 / width, y1 / height, x2 / width, y2 / height]],
            dtype=np.float32,
        )
    tracker.add_new_points_or_box(
        inference_state=inference_state,
        frame_idx=0,
        obj_id=1,
        points=points_rel,
        labels=labels_tensor,
        box=box_rel,
    )

    frame_count = len(list(frame_dir.glob("*.jpg")))
    masks: dict[int, np.ndarray] = {}
    records = []
    torch.cuda.synchronize()
    started = time.perf_counter()
    for frame_index, _, _, video_masks, object_scores in tracker.propagate_in_video(
        inference_state,
        start_frame_idx=0,
        max_frame_num_to_track=frame_count,
        reverse=False,
        propagate_preflight=True,
    ):
        logits = video_masks[0].detach().float().cpu().numpy().squeeze()
        mask = logits > 0
        masks[int(frame_index)] = mask
        storage_key = (
            "cond_frame_outputs"
            if frame_index in inference_state["output_dict"]["cond_frame_outputs"]
            else "non_cond_frame_outputs"
        )
        current = inference_state["output_dict"][storage_key][frame_index]
        record = {
            "frame_index": int(frame_index),
            "object_probability": float(
                torch.sigmoid(object_scores.detach().float()).mean().cpu()
            ),
            "predicted_iou": _tensor_scalar(current.get("iou_score")),
            "effective_iou": _tensor_scalar(current.get("eff_iou_score")),
            **_mask_diagnostics(mask, logits),
        }
        records.append(record)
        cv2.imwrite(str(mask_dir / f"{frame_index:05d}.png"), mask * 255)
        frame = cv2.imread(str(frame_dir / f"{frame_index:05d}.jpg"))
        segmented = frame.copy()
        segmented[~mask] = 255
        cv2.imwrite(str(seg_dir / f"{frame_index:05d}.jpg"), segmented)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    tracker.clear_all_points_in_video(inference_state)
    del inference_state
    gc.collect()
    torch.cuda.empty_cache()
    records.sort(key=lambda item: item["frame_index"])
    return masks, {
        "seconds": elapsed,
        "milliseconds_per_frame": elapsed * 1000.0 / max(frame_count, 1),
        "frames": records,
    }


def _select_gaussians(
    gaussians: GaussianModel,
    cameras: list[CameraSpec],
    masks: dict[int, np.ndarray],
    selected_frames: list[int],
    threshold: float,
) -> torch.Tensor:
    votes = []
    for frame_index in selected_frames:
        camera = cameras[frame_index].to_render_camera()
        mask = torch.from_numpy(masks[frame_index]).to(gaussians.get_xyz.device)
        point_vote, _ = mask_inverse(gaussians.get_xyz, camera, mask)
        votes.append(point_vote.unsqueeze(1))
        del camera
    _, selected = ensemble(votes, threshold=threshold)
    return selected


def _render_selected_preview(
    ply_path: Path,
    sh_degree: int,
    query: CameraSpec,
    output_path: Path,
) -> None:
    selected = GaussianModel(sh_degree)
    selected.load_ply(str(ply_path))
    camera = query.to_render_camera()
    image, alphas, _ = render_gsplat_camera(
        selected,
        camera,
        query.width,
        query.height,
        znear=query.znear,
        zfar=query.zfar,
        backgrounds=torch.ones(3, device="cuda"),
    )
    cv2.imwrite(str(output_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    del selected, camera, alphas
    torch.cuda.empty_cache()


def _evaluate_selection(
    name: str,
    gaussians: GaussianModel,
    cameras: list[CameraSpec],
    masks: dict[int, np.ndarray],
    selected_frames: list[int],
    threshold: float,
    query_reference: torch.Tensor,
    query: CameraSpec,
    output_dir: Path,
    sh_degree: int,
) -> dict[str, Any]:
    torch.cuda.synchronize()
    started = time.perf_counter()
    selected = _select_gaussians(
        gaussians, cameras, masks, selected_frames, threshold
    )
    torch.cuda.synchronize()
    vote_seconds = time.perf_counter() - started
    ply_path = output_dir / f"{name}.ply"
    save_gs(gaussians, selected, str(ply_path))
    _render_selected_preview(
        ply_path,
        sh_degree,
        query,
        output_dir / f"{name}_query.jpg",
    )
    selected_device = selected.to(query_reference.device)
    query_positive = torch.where(query_reference == 1)[0]
    retained = torch.isin(query_positive, selected_device).sum()
    return {
        "selected_gaussians": int(selected.numel()),
        "query_positive_gaussians": int(query_positive.numel()),
        "query_positive_retained": int(retained),
        "query_positive_retention": float(retained / max(query_positive.numel(), 1)),
        "vote_seconds": vote_seconds,
        "voting_frames": selected_frames,
        "ply": str(ply_path),
        "query_preview": str(output_dir / f"{name}_query.jpg"),
    }


def _mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    intersection = np.logical_and(first, second).sum()
    union = np.logical_or(first, second).sum()
    return float(intersection / max(int(union), 1))


def main() -> None:
    args = _parse_args()
    sample_dir = args.sample_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    checkpoint = args.sam_checkpoint.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output_dir.mkdir(parents=True)

    sample = _load_sample(sample_dir)
    params = sample["params"]
    plan = sample["plan"]
    query: CameraSpec = sample["query"]
    target = np.asarray(plan["target"], dtype=np.float32)
    sh_degree = inspect_3dgs_ply(sample_dir / "coarse.ply").sh_degree
    gaussians = GaussianModel(sh_degree)
    gaussians.load_ply(str(sample_dir / "coarse.ply"))
    xyz = gaussians.get_xyz.detach().cpu().numpy()

    anchors, directions, distances = _build_six_face_cameras(
        query=query,
        target=target,
        planning_radius=float(plan["planning_radius"]),
        safe_distance=float(plan["safe_distance"]),
        xyz=xyz,
    )
    direct_dir = output_dir / "cube6_direct"
    bridge_dir = output_dir / "cube6_bridge16"
    direct_dir.mkdir()
    bridge_dir.mkdir()
    _save_cameras(direct_dir / "cameras.json", anchors, list(range(6)))
    direct_render = _render_sequence(gaussians, anchors, direct_dir)

    bridge_cameras, bridge_anchor_indices = _build_bridge_sequence(
        anchors, directions, distances, target, query
    )
    _save_cameras(
        bridge_dir / "cameras.json", bridge_cameras, bridge_anchor_indices
    )
    bridge_render = _render_sequence(gaussians, bridge_cameras, bridge_dir)

    from sam3.model_builder import build_sam3_video_model

    model_started = time.perf_counter()
    sam3_model = build_sam3_video_model(
        checkpoint_path=str(checkpoint),
        device="cuda",
    )
    tracker = sam3_model.tracker
    tracker.backbone = sam3_model.detector.backbone
    model_load_seconds = time.perf_counter() - model_started

    query_config = params["query"]
    direct_masks, direct_sam = _run_tracker(
        tracker, direct_dir / "frames", query_config, direct_dir
    )
    bridge_masks, bridge_sam = _run_tracker(
        tracker, bridge_dir / "frames", query_config, bridge_dir
    )

    original_mask_path = (
        sample_dir / "completion" / params["object_name"]
        / f"{params['object_name']}_mask" / "00000.jpg"
    )
    original_mask = cv2.imread(str(original_mask_path), cv2.IMREAD_GRAYSCALE)
    if original_mask is None:
        raise FileNotFoundError(original_mask_path)
    original_mask = original_mask > 128
    query_camera = query.to_render_camera()
    query_reference, _ = mask_inverse(
        gaussians.get_xyz,
        query_camera,
        torch.from_numpy(original_mask).to(gaussians.get_xyz.device),
    )
    del query_camera

    voting_threshold = float(params["config"]["voting_threshold"])
    selections = {
        "cube6_direct": _evaluate_selection(
            "cube6_direct",
            gaussians,
            anchors,
            direct_masks,
            list(range(6)),
            voting_threshold,
            query_reference,
            query,
            output_dir,
            sh_degree,
        ),
        "cube6_bridge_anchors": _evaluate_selection(
            "cube6_bridge_anchors",
            gaussians,
            bridge_cameras,
            bridge_masks,
            bridge_anchor_indices,
            voting_threshold,
            query_reference,
            query,
            output_dir,
            sh_degree,
        ),
        "cube6_bridge_all": _evaluate_selection(
            "cube6_bridge_all",
            gaussians,
            bridge_cameras,
            bridge_masks,
            list(range(len(bridge_cameras))),
            voting_threshold,
            query_reference,
            query,
            output_dir,
            sh_degree,
        ),
    }

    orbit_result = None
    if not args.skip_orbit_rerun:
        orbit_dir = output_dir / "orbit17_rerun"
        orbit_dir.mkdir()
        source_frames = sample_dir / "completion" / "frames"
        (orbit_dir / "frames").symlink_to(source_frames, target_is_directory=True)
        orbit_masks, orbit_sam = _run_tracker(
            tracker, orbit_dir / "frames", query_config, orbit_dir
        )
        orbit_cameras = sample["cameras"]
        selections["orbit17_rerun"] = _evaluate_selection(
            "orbit17_rerun",
            gaussians,
            orbit_cameras,
            orbit_masks,
            list(range(len(orbit_cameras))),
            voting_threshold,
            query_reference,
            query,
            output_dir,
            sh_degree,
        )
        orbit_result = orbit_sam

    face_iou = {
        name: _mask_iou(direct_masks[index], bridge_masks[bridge_anchor_indices[index]])
        for index, name in enumerate(FACE_ORDER)
    }
    summary = {
        "sample_dir": str(sample_dir),
        "output_dir": str(output_dir),
        "checkpoint": str(checkpoint),
        "model_load_seconds": model_load_seconds,
        "coarse_gaussians": int(gaussians.get_xyz.shape[0]),
        "voting_threshold": voting_threshold,
        "face_order": FACE_ORDER,
        "face_distances": distances,
        "bridge_anchor_indices": bridge_anchor_indices,
        "render": {
            "cube6_direct": direct_render,
            "cube6_bridge16": bridge_render,
        },
        "sam": {
            "cube6_direct": direct_sam,
            "cube6_bridge16": bridge_sam,
            "orbit17_rerun": orbit_result,
        },
        "direct_vs_bridge_anchor_mask_iou": face_iou,
        "selections": selections,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))

    del tracker, sam3_model, gaussians
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

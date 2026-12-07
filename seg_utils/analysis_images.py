"""Convert saved screening evidence into per-frame comparison galleries on CPU.

frame_gallery returns the 6-panel view comparison (raw SAM, IoU gate, support
projection, DINO three-zone score map, retained three-zone mask, and withdrawn
or negative-exempted regions).
"""

import json
from pathlib import Path

import cv2
import numpy as np

from seg_utils.result_diagnostics import load_records, resolve_active_result_dir


GREEN = np.array([45, 210, 90])
RED = np.array([235, 65, 65])
CYAN = np.array([40, 190, 255])


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_snapshot(directory, selected=None):
    directory = Path(directory)
    if selected is not None:
        path = (directory / selected).resolve()
        path.relative_to(directory.resolve())
        return read_json(path), path
    manifest = directory / "experiment.json"
    if manifest.is_file():
        name = read_json(manifest).get("selected_preview")
        if name:
            return load_snapshot(directory, name)
    path = directory / "planning_preview.json"
    if path.is_file():
        return read_json(path), path
    required = ["query/object_support.json", "view_plan.json", "cameras.json"]
    if not all((directory / name).is_file() for name in required):
        raise ValueError("该实验未保存空间规划。请查看完成的分割目录。")
    params_path = resolve_active_result_dir(directory) / "segmentation_params.json"
    params = read_json(params_path) if params_path.is_file() else {}
    return (
        dict(
            support=read_json(directory / required[0]),
            view_plan=read_json(directory / required[1]),
            cameras=read_json(directory / required[2])["cameras"],
            config=params.get("config", {}),
        ),
        directory / "view_plan.json",
    )


def records_for_stage(directory, stage):
    directory = Path(directory)
    rows = load_records(directory, stage)
    cameras_path = directory / "cameras.json"
    cameras = {}
    if cameras_path.is_file():
        cameras = {
            row["camera_id"]: row
            for row in read_json(cameras_path)["cameras"]
        }
    for row in rows:
        row["camera"] = cameras.get(row["camera_id"])
        row["support_path"] = directory / "query/support_points.npz"
        if (
            row.get("vote_mode") == "query_anchor"
            and row["query_rgb_path"].is_file()
        ):
            row["rgb_path"] = row["query_rgb_path"]
        if not row["rgb_path"].is_file():
            for branch in ("left", "right"):
                base = directory / stage / branch
                mapping = base / "frame_mapping.json"
                if not mapping.is_file():
                    continue
                match = next(
                    (
                        frame
                        for frame in read_json(mapping)["frames"]
                        if frame["camera_id"] == row["camera_id"]
                    ),
                    None,
                )
                if match is not None:
                    candidate = (
                        base / "frames" / f"{match['sam_frame_idx']:05d}.jpg"
                    )
                    if candidate.is_file():
                        row["rgb_path"] = candidate
                        break
    return rows


def overlay(rgb, mask, color=GREEN):
    result = rgb.copy()
    result[mask] = np.round(result[mask] * 0.55 + color * 0.45).astype(
        np.uint8
    )
    return result


def frame_decision(row):
    if row.get("accepted") is False:
        return "整帧拒绝"
    if row.get("vote_mode") == "query_anchor":
        return "Query 锚点"
    if row.get("vote_mode") == "rendered_positive_only":
        return "仅正票"
    if row.get("accepted") is True:
        return "参与投票"
    return "缺少判定记录"


def decision_details(row):
    names = {
        "sam_predicted_iou_below_threshold": "SAM 预测 IoU 低于阈值",
        "mask_covers_almost_entire_frame": "掩码几乎覆盖全图",
        "mask_misses_trusted_target": "掩码与可信支持点及范围均不相交",
        "mask_is_severely_cropped": "掩码严重触边",
        "trusted_target_severely_cropped": "可信支持点出画较多",
        "mask_partially_covers_trusted_target": "掩码对支持点覆盖不足",
        "mask_extends_beyond_trusted_target": "掩码超出支持范围较多",
        "bottom_or_steep_upward_view": "底视角或大仰角视角剔除",
        "target_core_occluded_in_full_scene": "目标核心在原场景被重度遮挡",
        "coarse_artifact_occludes_target_core": "粗池彩色伪影遮挡目标核心",
        "sightline_blocked_by_3d_artifact_cone": "视线被 3D 伪影锥阻挡",
        "mask_dominated_by_colorful_artifacts": "掩码被粗池彩色伪影主导",
        "low_visibility_without_clean_core_support": "低可见率且缺少干净核心支持",
    }
    reasons = row.get("rejection_reasons", []) + row.get(
        "partial_reasons", []
    )
    metrics = [("最终资格", frame_decision(row))]
    for reason in reasons:
        metrics.append(("判定原因", names.get(reason, reason)))
    for key, title in [
        ("predicted_iou", "SAM 预测 IoU"),
        ("predicted_iou_threshold", "IoU 阈值"),
        ("anchor_in_frame_ratio", "支持点入画比例"),
        ("anchor_mask_coverage", "支持点被掩码覆盖比例"),
        ("mask_inside_target_region_ratio", "掩码落在宽松范围内比例"),
    ]:
        value = row.get(key)
        metrics.append(
            (title, "未记录" if value is None else f"{value:.3f}")
        )
    curation = row.get("view_curation")
    if isinstance(curation, dict):
        for key, title in [
            ("quality_score", "视角方向质量分 Q_v"),
            ("coarse_core_vis", "粗池核心可见率 cv"),
            ("mask_art_dom", "掩码内伪影主导率 dom"),
            ("core_art_occ", "核心被伪影遮挡率 occ_art"),
            ("spatial_dir_score", "3D 空间无阻挡分 D(d_v)"),
            ("elevation_deg", "相对仰角 (deg)"),
        ]:
            val = curation.get(key)
            if val is not None:
                metrics.append((title, f"{float(val):.3f}"))
        if "selected_for_fit" in curation:
            metrics.append(
                (
                    "选入精修主力视角",
                    "是" if curation.get("selected_for_fit") else "否",
                )
            )
    return metrics


def support_overlay(rgb, mask, row):
    path = row["support_path"]
    camera = row.get("camera")
    if not path.is_file() or camera is None:
        return rgb.copy(), "支持点：未保存精确点集，不能恢复检查图"
    with np.load(path, allow_pickle=False) as data:
        xyz = data["xyz"]
    world_to_camera = np.asarray(camera["world_to_camera"])
    points = xyz @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    pixels = points @ np.asarray(camera["intrinsics"]).T
    uv = pixels[:, :2] / np.maximum(points[:, 2:3], 1e-8)
    height, width = rgb.shape[:2]
    inside = (
        (points[:, 2] > camera.get("znear", 0.01))
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < height)
    )
    result = overlay(rgb, mask)
    if inside.any():
        low, high = np.quantile(uv[inside], [0.01, 0.99], axis=0)
        margin = np.maximum((high - low) * 0.35, 4.0)
        low = np.maximum(np.floor(low - margin), 0).astype(int)
        high = np.minimum(
            np.ceil(high + margin) + 1, [width, height]
        ).astype(int)
        cv2.rectangle(
            result, tuple(low), tuple(high - 1), (255, 190, 40), 2
        )
        for x, y in np.unique(np.floor(uv[inside]).astype(int), axis=0):
            color = (50, 210, 255) if mask[y, x] else (255, 75, 75)
            cv2.circle(result, (int(x), int(y)), 2, color, -1)
    return (
        result,
        "支持检查：蓝点在掩码内，红点在外，黄框为宽松范围；不裁剪掩码",
    )


def frame_gallery(row):
    raw = cv2.imread(str(row["rgb_path"]))
    if raw is None:
        raise ValueError("此帧 RGB 未保存或路径失效。")
    rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    mask_path = row.get("mask_path")
    raw_mask = (
        cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask_path
        else None
    )
    if raw_mask is None:
        return [(rgb, "原始视图：没有保存可用 SAM 掩码")]
    mask = raw_mask > 128
    sam = overlay(rgb, mask)
    is_query = row.get("vote_mode") == "query_anchor"
    score, threshold = row.get("predicted_iou"), row.get(
        "predicted_iou_threshold"
    )
    if is_query:
        iou_label = "Query 锚点：不执行补全帧 IoU 拒绝"
    elif score is None or threshold is None:
        iou_label = "IoU：未保存判定分数或阈值"
    else:
        action = "拒绝整帧" if score < threshold else "通过"
        iou_label = (
            f"IoU {score:.3f} / 阈值 {threshold:.3f}：{action}，掩码形状不变"
        )
    support, support_label = support_overlay(rgb, mask, row)
    if is_query and row["support_path"].is_file():
        support_label = "Query 支持点参考：不执行补全帧的支持点拒绝"
    gallery = [
        (sam, "原始 SAM：绿色为前景"),
        (sam, iou_label),
        (support, support_label),
    ]
    patch_path, gated_path = row["patch_path"], row["gated_path"]
    exempt_path = row.get("exempt_path")
    if is_query or row.get("accepted") is False or not patch_path.is_file():
        reason = (
            "Query 只训练分类头"
            if is_query
            else (
                "该帧已拒绝，未运行 DINO"
                if row.get("accepted") is False
                else "DINO 未启用、跳过或诊断未保存"
            )
        )
        return gallery + [
            (rgb, f"DINO：{reason}"),
            (sam, "联合掩码：未执行 DINO，图中保留原 SAM 供对照"),
            (rgb, "DINO 撤回/豁免区域：无已保存的筛查结果"),
        ]
    with np.load(patch_path, allow_pickle=False) as data:
        if "scores" not in data:
            return gallery + [(rgb, "DINO：没有保存预测分数")]
        x0, y0, x1, y1 = data["crop"].astype(int)
        scores = cv2.resize(
            data["scores"].astype(np.float32),
            (x1 - x0, y1 - y0),
            interpolation=cv2.INTER_LINEAR,
        )
        threshold = float(data["threshold"])
        exempt_thresh = (
            float(data["exempt_threshold"])
            if "exempt_threshold" in data
            else 0.85
        )
    dino = rgb.copy()
    crop = rgb[y0:y1, x0:x1]
    foreground = scores > threshold
    exempt_crop = (~mask[y0:y1, x0:x1]) & (scores >= exempt_thresh)
    painted = overlay(crop, foreground)
    painted = overlay(painted, ~foreground & ~exempt_crop, RED)
    painted = overlay(painted, exempt_crop, CYAN)
    dino[y0:y1, x0:x1] = painted
    cv2.rectangle(dino, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 255), 2)
    gallery.append(
        (
            dino,
            f"DINO 三区判断：绿=前景(>{threshold:g})，青=负票豁免(>={exempt_thresh:g})，红=背景；白框外未评估",
        )
    )
    gated = (
        cv2.imread(str(gated_path), cv2.IMREAD_GRAYSCALE)
        if gated_path.is_file()
        else None
    )
    if gated is None:
        return gallery + [(rgb, "联合掩码：未保存"), (rgb, "撤回区域：未保存")]
    kept = gated > 128
    exempt_full = np.zeros_like(kept)
    if exempt_path is not None and Path(exempt_path).is_file():
        exempt_img = cv2.imread(str(exempt_path), cv2.IMREAD_GRAYSCALE)
        if exempt_img is not None and exempt_img.shape == kept.shape:
            exempt_full = (exempt_img > 128) & (~mask)
    else:
        exempt_full[y0:y1, x0:x1] = exempt_crop

    combined_vis = overlay(rgb, kept, GREEN)
    if exempt_full.any():
        combined_vis = overlay(combined_vis, exempt_full, CYAN)
    removed = mask & ~kept
    delta_vis = overlay(rgb, removed, RED)
    if exempt_full.any():
        delta_vis = overlay(delta_vis, exempt_full, CYAN)
    gallery.extend(
        [
            (
                combined_vis,
                "SAM＋DINO 三区：绿=正票区，青=负票豁免区，框外沿用 SAM",
            ),
            (
                delta_vis,
                f"红=撤回假阳 {removed.sum():,} px；青=豁免漏检 {int(exempt_full.sum()):,} px",
            ),
        ]
    )
    return gallery

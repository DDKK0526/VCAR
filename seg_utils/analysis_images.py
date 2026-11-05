"""将已保存的筛查证据转换为逐帧对照图，仅使用 CPU，不调用分割模型。

frame_gallery 返回同一帧的 SAM、IoU、支持点、DINO、联合结果与撤回区域。
缺失证据明确标注不可用；整帧拒绝不伪装成掩码裁剪，DINO 未评估区保持原图。
"""

import json
from pathlib import Path

import cv2
import numpy as np

from seg_utils.result_diagnostics import load_records


GREEN = np.array([45, 210, 90])
RED = np.array([235, 65, 65])


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_snapshot(directory, selected=None):
    directory = Path(directory)
    if selected is not None:
        path = (directory / selected).resolve()
        path.relative_to(directory.resolve())
        return read_json(path), path
    manifest = directory / 'experiment.json'
    if manifest.is_file():
        name = read_json(manifest).get('selected_preview')
        if name:
            return load_snapshot(directory, name)
    path = directory / 'planning_preview.json'
    if path.is_file():
        return read_json(path), path
    required = ['query/object_support.json', 'view_plan.json', 'cameras.json']
    if not all((directory / name).is_file() for name in required):
        raise ValueError('该实验未保存空间规划。请查看完成的分割目录。')
    params_path = directory / 'segmentation_params.json'
    params = read_json(params_path) if params_path.is_file() else {}
    return dict(support=read_json(directory / required[0]),
                view_plan=read_json(directory / required[1]),
                cameras=read_json(directory / required[2])['cameras'],
                config=params.get('config', {})), directory / 'view_plan.json'


def records_for_stage(directory, stage):
    directory = Path(directory)
    rows = load_records(directory, stage)
    cameras_path = directory / 'cameras.json'
    cameras = {}
    if cameras_path.is_file():
        cameras = {row['camera_id']: row for row in read_json(cameras_path)['cameras']}
    for row in rows:
        row['camera'] = cameras.get(row['camera_id'])
        row['support_path'] = directory / 'query/support_points.npz'
        # Query 的原掩码被还原为锚点，必须与原始 Query RGB 配对。
        if row.get('vote_mode') == 'query_anchor' and row['query_rgb_path'].is_file():
            row['rgb_path'] = row['query_rgb_path']
        if not row['rgb_path'].is_file():
            for branch in ('left', 'right'):
                base = directory / stage / branch
                mapping = base / 'frame_mapping.json'
                if not mapping.is_file():
                    continue
                match = next((frame for frame in read_json(mapping)['frames']
                              if frame['camera_id'] == row['camera_id']), None)
                if match is not None:
                    candidate = base / 'frames' / f"{match['sam_frame_idx']:05d}.jpg"
                    if candidate.is_file():
                        row['rgb_path'] = candidate
                        break
    return rows


def overlay(rgb, mask, color=GREEN):
    result = rgb.copy()
    result[mask] = np.round(result[mask] * .55 + color * .45).astype(np.uint8)
    return result


def frame_decision(row):
    if row.get('accepted') is False:
        return '整帧拒绝'
    if row.get('vote_mode') == 'query_anchor':
        return 'Query 锚点'
    if row.get('vote_mode') == 'rendered_positive_only':
        return '仅正票'
    if row.get('accepted') is True:
        return '参与投票'
    return '缺少判定记录'


def decision_details(row):
    names = {
        'sam_predicted_iou_below_threshold': 'SAM 预测 IoU 低于阈值',
        'mask_covers_almost_entire_frame': '掩码几乎覆盖全图',
        'mask_misses_trusted_target': '掩码与可信支持点及范围均不相交',
        'mask_is_severely_cropped': '掩码严重触边',
        'trusted_target_severely_cropped': '可信支持点出画较多',
        'mask_partially_covers_trusted_target': '掩码对支持点覆盖不足',
        'mask_extends_beyond_trusted_target': '掩码超出支持范围较多',
    }
    reasons = row.get('rejection_reasons', []) + row.get('partial_reasons', [])
    metrics = [('最终资格', frame_decision(row))]
    for reason in reasons:
        metrics.append(('判定原因', names.get(reason, reason)))
    for key, title in [('predicted_iou', 'SAM 预测 IoU'),
                       ('predicted_iou_threshold', 'IoU 阈值'),
                       ('anchor_in_frame_ratio', '支持点入画比例'),
                       ('anchor_mask_coverage', '支持点被掩码覆盖比例'),
                       ('mask_inside_target_region_ratio', '掩码落在宽松范围内比例')]:
        value = row.get(key)
        metrics.append((title, '未记录' if value is None else f'{value:.3f}'))
    return metrics


def support_overlay(rgb, mask, row):
    path = row['support_path']
    camera = row.get('camera')
    if not path.is_file() or camera is None:
        return rgb.copy(), '支持点：未保存精确点集，不能恢复检查图'
    with np.load(path, allow_pickle=False) as data:
        xyz = data['xyz']
    world_to_camera = np.asarray(camera['world_to_camera'])
    points = xyz @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    pixels = points @ np.asarray(camera['intrinsics']).T
    uv = pixels[:, :2] / np.maximum(points[:, 2:3], 1e-8)
    height, width = rgb.shape[:2]
    inside = ((points[:, 2] > camera.get('znear', .01)) &
              (uv[:, 0] >= 0) & (uv[:, 0] < width) &
              (uv[:, 1] >= 0) & (uv[:, 1] < height))
    result = overlay(rgb, mask)
    if inside.any():
        # 与质量检查相同的 1%/99% 范围及 35% / 至少 4 像素边距。
        low, high = np.quantile(uv[inside], [.01, .99], axis=0)
        margin = np.maximum((high - low) * .35, 4.)
        low = np.maximum(np.floor(low - margin), 0).astype(int)
        high = np.minimum(np.ceil(high + margin) + 1, [width, height]).astype(int)
        cv2.rectangle(result, tuple(low), tuple(high - 1), (255, 190, 40), 2)
        for x, y in np.unique(np.floor(uv[inside]).astype(int), axis=0):
            color = (50, 210, 255) if mask[y, x] else (255, 75, 75)
            cv2.circle(result, (int(x), int(y)), 2, color, -1)
    return result, '支持检查：蓝点在掩码内，红点在外，黄框为宽松范围；不裁剪掩码'


def frame_gallery(row):
    raw = cv2.imread(str(row['rgb_path']))
    if raw is None:
        raise ValueError('此帧 RGB 未保存或路径失效。')
    rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    mask_path = row.get('mask_path')
    raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path else None
    if raw_mask is None:
        return [(rgb, '原始视图：没有保存可用 SAM 掩码')]
    mask = raw_mask > 128
    sam = overlay(rgb, mask)
    is_query = row.get('vote_mode') == 'query_anchor'
    score, threshold = row.get('predicted_iou'), row.get('predicted_iou_threshold')
    if is_query:
        iou_label = 'Query 锚点：不执行补全帧 IoU 拒绝'
    elif score is None or threshold is None:
        iou_label = 'IoU：未保存判定分数或阈值'
    else:
        action = '拒绝整帧' if score < threshold else '通过'
        iou_label = f'IoU {score:.3f} / 阈值 {threshold:.3f}：{action}，掩码形状不变'
    support, support_label = support_overlay(rgb, mask, row)
    if is_query and row['support_path'].is_file():
        support_label = 'Query 支持点参考：不执行补全帧的支持点拒绝'
    gallery = [(sam, '原始 SAM：绿色为前景'), (sam, iou_label), (support, support_label)]
    patch_path, gated_path = row['patch_path'], row['gated_path']
    if is_query or row.get('accepted') is False or not patch_path.is_file():
        reason = 'Query 只训练分类头' if is_query else ('该帧已拒绝，未运行 DINO' if row.get('accepted') is False else 'DINO 未启用、跳过或诊断未保存')
        return gallery + [(rgb, f'DINO：{reason}'), (sam, '联合掩码：未执行 DINO，图中保留原 SAM 供对照'),
                          (rgb, 'DINO 撤回区域：无已保存的筛查结果')]
    with np.load(patch_path, allow_pickle=False) as data:
        if 'scores' not in data:
            return gallery + [(rgb, 'DINO：没有保存预测分数')]
        x0, y0, x1, y1 = data['crop'].astype(int)
        scores = cv2.resize(data['scores'].astype(np.float32), (x1-x0, y1-y0), interpolation=cv2.INTER_LINEAR)
        threshold = float(data['threshold'])
    dino = rgb.copy()
    crop = rgb[y0:y1, x0:x1]
    foreground = scores > threshold
    painted = overlay(crop, foreground)
    painted = overlay(painted, ~foreground, RED)
    dino[y0:y1, x0:x1] = painted
    cv2.rectangle(dino, (x0, y0), (x1-1, y1-1), (255,255,255), 2)
    gallery.append((dino, f'DINO 独立判断：绿=前景，红=背景；阈值 {threshold:g}，白框外未评估'))
    gated = cv2.imread(str(gated_path), cv2.IMREAD_GRAYSCALE) if gated_path.is_file() else None
    if gated is None:
        return gallery + [(rgb, '联合掩码：未保存'), (rgb, '撤回区域：未保存')]
    kept = gated > 128
    removed = mask & ~kept
    gallery.extend([(overlay(rgb, kept), 'SAM＋DINO：实际保存的保留掩码，框外沿用 SAM'),
                    (overlay(rgb, removed, RED), f'撤回的 SAM 前景：{removed.sum():,} 像素；不等于背景否决')])
    return gallery

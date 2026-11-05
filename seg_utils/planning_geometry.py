"""只读空间图元：从保存的规划快照生成线段，不加载模型或改变相机。

坐标及长度沿用原始 PLY；球体表示范围，不表示相机轨道。
"""

import numpy as np


def _sphere(center, radius):
    theta = np.linspace(0, 2*np.pi, 65)
    circles = []
    for axis in range(3):
        points = np.zeros((len(theta), 3))
        points[:, (axis+1) % 3] = np.cos(theta)
        points[:, (axis+2) % 3] = np.sin(theta)
        points = np.asarray(center) + points * radius
        circles.append(np.stack([points[:-1], points[1:]], axis=1))
    return np.concatenate(circles)


def overlay_segments(snapshot, display):
    """Pure geometry in PLY coordinates; no scene renderer or camera mutation."""
    support, plan = snapshot["support"], snapshot["view_plan"]
    c, t = np.asarray(support["center"]), np.asarray(plan.get("adjusted_target", plan["target"]))
    radius = max(support["radius"], plan["planning_radius"])
    enabled = lambda key: bool(display[key].value)
    if enabled("centers"):
        cross = np.eye(3) * radius * .08
        yield "C", np.stack([c-cross, c+cross], axis=1), (255, 165, 50)
        if "adjusted_target" in plan:
            yield "T", np.stack([t-cross, t+cross], axis=1), (80, 140, 255)
    for key, center, size, color in (
        ("support", c, support["radius"], (255, 165, 50)),
        ("adjusted", t, plan.get("adjusted_radius"), (80, 140, 255)),
        ("selected", plan["target"], plan["planning_radius"], (70, 225, 110)),
    ):
        if enabled(key) and size is not None:
            yield key, _sphere(center, size), color
    if enabled("box"):
        from itertools import product
        corners = np.array(list(product(*zip(support["bbox_min"], support["bbox_max"]))))
        edges = [(i, i ^ (1 << axis)) for i in range(8) for axis in range(3) if i < (i ^ (1 << axis))]
        yield "box", corners[np.array(edges)], (255, 165, 50)
    poses = [np.linalg.inv(np.asarray(cam["world_to_camera"])) for cam in snapshot["cameras"]]
    if enabled("cameras") and len(poses) > 1:
        segments = []
        for cam, pose in zip(snapshot["cameras"][1:], poses[1:]):
            k = np.asarray(cam["intrinsics"])
            pixels = np.array([[0, 0, 1], [cam["width"], 0, 1],
                               [cam["width"], cam["height"], 1], [0, cam["height"], 1]])
            corners = pixels @ np.linalg.inv(k).T * radius * .18
            corners = corners @ pose[:3, :3].T + pose[:3, 3]
            for i in range(4):
                segments.extend([[pose[:3, 3], corners[i]], [corners[i], corners[(i+1) % 4]]])
            segments.append([pose[:3, 3], pose[:3, 3] + pose[:3, 2]*radius*.3])
        yield "cameras", np.asarray(segments), (60, 215, 225)
    if enabled("path") and len(poses) > 1:
        positions = np.array([pose[:3, 3] for pose in poses])
        if plan.get("model_up_axis") and len(positions) == 25:
            # Two Query-to-back paths; never bridge the two back-facing SAM branches.
            indices = [list(range(13)), [0, *range(13, 25)]]
        else:
            indices = [list(range(len(positions))) ]
        paths = [np.stack([positions[idx[:-1]], positions[idx[1:]]], axis=1) for idx in indices]
        yield "path", np.concatenate(paths), (60, 215, 225)

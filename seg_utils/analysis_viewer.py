"""Standalone experiment analysis viewer: Gradio per-frame screening and Viser 3D planning.

Launched on demand by the main interactive viewer or standalone via
seg_analysis_viewer.py. Reads saved RGB frames, masks, arrays, and planning
JSON snapshots without loading SAM, DINO, or 3DGS models.
"""

from html import escape
import os
from pathlib import Path
import socket
import threading
from urllib.parse import parse_qs, urlencode, urlsplit

import gradio as gr
import numpy as np
from plyfile import PlyData
import viser

from seg_utils.analysis_images import (
    decision_details,
    frame_decision,
    frame_gallery,
    load_snapshot,
    read_json,
    records_for_stage,
)
from seg_utils.planning_geometry import overlay_segments


STAGES = {"主补全视图": "completion", "完整场景背景证据": "background_evidence"}
FILTERS = [
    "全部",
    "IoU 拒绝",
    "伪影/底视角剔除",
    "支持检查异常",
    "整帧拒绝",
    "仅正票",
    "选入精修主力视角",
    "参与投票",
]
_CURATION_REASONS = {
    "bottom_or_steep_upward_view",
    "target_core_occluded_in_full_scene",
    "coarse_artifact_occludes_target_core",
    "sightline_blocked_by_3d_artifact_cone",
    "mask_dominated_by_colorful_artifacts",
    "low_visibility_without_clean_core_support",
}

ANALYSIS_CSS = """
.gradio-container {max-width: 1600px !important;}
#screening-gallery .grid-wrap {max-height: none; overflow-y: visible;}
#screening-gallery .thumbnail-item {aspect-ratio: 4 / 3;}
#screening-gallery .caption-label {white-space: normal; max-width: 100%;}
"""


def resolve_directory(output_root, value):
    root = Path(output_root).resolve()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_relative_to(root) or not path.is_dir():
        raise ValueError("请选择输出根目录内已存在的实验目录。")
    return path


def select_rows(rows, choice):
    selected = []
    for row in rows:
        reasons = row.get("rejection_reasons", []) + row.get(
            "partial_reasons", []
        )
        curation = row.get("view_curation") or {}
        keep = choice == "全部"
        if choice == "IoU 拒绝":
            keep = "sam_predicted_iou_below_threshold" in reasons
        elif choice == "伪影/底视角剔除":
            keep = bool(curation.get("curation_dropped")) or any(
                r in _CURATION_REASONS for r in reasons
            )
        elif choice == "支持检查异常":
            keep = any("trusted_target" in reason for reason in reasons)
        elif choice == "整帧拒绝":
            keep = row.get("accepted") is False
        elif choice == "仅正票":
            keep = (
                row.get("accepted") is True
                and row.get("vote_mode") == "rendered_positive_only"
            )
        elif choice == "选入精修主力视角":
            keep = bool(curation.get("selected_for_fit"))
        elif choice == "参与投票":
            keep = row.get("accepted") is True
        if keep:
            selected.append(row)
    return selected


def require_available_port(host, port):
    """Fail explicitly when a fixed port is unavailable."""
    if not 1 <= port <= 65535:
        raise ValueError("服务端口必须在 1–65535 之间。")
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError as error:
            raise RuntimeError(
                f"端口 {port} 不可用，请停止占用服务或显式指定其他端口。"
            ) from error


def spatial_address(scheme, hostname, port, directory):
    """Bind the experiment directory to the WebSocket query string."""
    if ":" in hostname:
        hostname = "[" + hostname + "]"
    address = f"{scheme}://{hostname}:{port}"
    websocket = f'{"wss" if scheme == "https" else "ws"}://{hostname}:{port}/'
    websocket += "?" + urlencode({"directory": str(directory)})
    return address + "/?" + urlencode({"websocket": websocket})


class SpatialViewer:
    """Shared spatial planning server reading each client's URL-bound experiment directory."""

    def __init__(self, output_root, host, port=8082):
        self.output_root = Path(output_root).resolve()
        require_available_port(host, port)
        self.server = viser.ViserServer(
            host=host, port=port, label="VCAR 空间规划", verbose=False
        )
        self.port = self.server.get_port()
        if self.port != port:
            self.close()
            raise RuntimeError(
                f"空间端口 {port} 不可用，已停止自动分配的端口 {self.port}。"
            )
        if not hasattr(self.server._websock_server, "_live_connections"):
            self.close()
            raise RuntimeError(
                "当前 Viser 不提供连接请求信息，无法隔离空间实验。"
            )
        self.server.on_client_connect(self.connect)

    def directory_for_client(self, client):
        connection = self.server._websock_server._live_connections[
            client.client_id
        ]
        values = parse_qs(urlsplit(connection.request.path).query)
        directory = values.get("directory", [""])[0]
        if not directory:
            raise ValueError("请从分析页打开空间规划，以指定实验目录。")
        return resolve_directory(self.output_root, directory)

    def close(self):
        self.server.stop()

    def connect(self, client):
        try:
            directory = self.directory_for_client(client)
        except Exception as error:
            client.gui.add_markdown(
                "无法打开实验，请从分析页重新打开空间规划。"
            )
            client.add_notification("读取失败", str(error), color="red")
            return
        client.gui.add_text(
            "实验目录", initial_value=str(directory), disabled=True
        )
        visible = {}
        for key, label in [
            ("centers", "中心 C / T"),
            ("support", "支持球 C + R"),
            ("adjusted", "派生球 T + r"),
            ("selected", "选定规划范围"),
            ("box", "支持包围盒"),
            ("cameras", "虚拟相机"),
            ("path", "采样路径"),
            ("points", "可信支持点"),
            ("artifact", "伪影尾巴参考点"),
            ("coarse", "粗候选参考点"),
        ]:
            visible[key] = client.gui.add_checkbox(
                label,
                initial_value=key
                in {
                    "centers",
                    "selected",
                    "cameras",
                    "path",
                    "points",
                    "artifact",
                    "coarse",
                },
            )
        client.gui.add_markdown(
            "橙：支持范围与核心点；品红：伪影尾巴；蓝：派生范围；绿：选定范围；青：相机与路径。\n\n"
            "球体不是相机轨道；单位为原始 PLY 坐标单位。"
        )
        details = client.gui.add_markdown("")
        nodes = []
        point_cache = {}

        def draw(reset_camera=False):
            try:
                snapshot, path = load_snapshot(directory)
                for node in nodes:
                    node.remove()
                nodes.clear()
                plan, support = snapshot["view_plan"], snapshot["support"]
                center = np.asarray(plan["target"])
                positions = np.array(
                    [
                        np.linalg.inv(np.asarray(cam["world_to_camera"]))[:3, 3]
                        for cam in snapshot["cameras"]
                    ]
                )
                scale = max(
                    float(support["radius"]),
                    float(plan["planning_radius"]),
                    1e-4,
                )
                for name, points, color in overlay_segments(snapshot, visible):
                    nodes.append(
                        client.scene.add_line_segments(
                            "/analysis/" + name,
                            points=(points - center) / scale,
                            colors=color,
                            line_width=2.0,
                        )
                    )
                point_path = path.parent / "support_points.npz"
                if not point_path.is_file() and path.parent == directory:
                    point_path = directory / "query/support_points.npz"
                visible["points"].disabled = not point_path.is_file()
                if visible["points"].value and point_path.is_file():
                    with np.load(point_path, allow_pickle=False) as data:
                        xyz = data["xyz"]
                    xyz = (
                        xyz[
                            np.linspace(
                                0,
                                len(xyz) - 1,
                                min(len(xyz), 4096),
                                dtype=int,
                            )
                        ]
                        if len(xyz)
                        else xyz
                    )
                    nodes.append(
                        client.scene.add_point_cloud(
                            "/analysis/support-points",
                            points=(xyz - center) / scale,
                            colors=(255, 170, 50),
                            point_size=0.015,
                        )
                    )
                artifact_path = directory / "query/artifact_points.npz"
                visible["artifact"].disabled = not artifact_path.is_file()
                if visible["artifact"].value and artifact_path.is_file():
                    with np.load(artifact_path, allow_pickle=False) as data:
                        art_xyz = data["xyz"]
                    art_xyz = (
                        art_xyz[
                            np.linspace(
                                0,
                                len(art_xyz) - 1,
                                min(len(art_xyz), 4096),
                                dtype=int,
                            )
                        ]
                        if len(art_xyz)
                        else art_xyz
                    )
                    if len(art_xyz):
                        nodes.append(
                            client.scene.add_point_cloud(
                                "/analysis/artifact-points",
                                points=(art_xyz - center) / scale,
                                colors=(235, 65, 150),
                                point_size=0.012,
                            )
                        )
                if visible["coarse"].value:
                    coarse_path = directory / "coarse.ply"
                    evidence_path = path.parent / "evidence.json"
                    if evidence_path.is_file():
                        evidence_directory = (
                            path.parent / read_json(evidence_path)["directory"]
                        ).resolve()
                        evidence_directory.relative_to(directory.resolve())
                        coarse_path = evidence_directory / "coarse.ply"
                    if coarse_path is not None and coarse_path.is_file():
                        if coarse_path not in point_cache:
                            vertices = PlyData.read(str(coarse_path), mmap="r")[
                                "vertex"
                            ].data
                            sample = vertices[
                                np.linspace(
                                    0,
                                    len(vertices) - 1,
                                    min(len(vertices), 8000),
                                    dtype=int,
                                )
                            ]
                            point_cache[coarse_path] = np.column_stack(
                                [sample[key] for key in ("x", "y", "z")]
                            )
                        nodes.append(
                            client.scene.add_point_cloud(
                                "/analysis/coarse",
                                points=(point_cache[coarse_path] - center)
                                / scale,
                                colors=(165, 175, 185),
                                point_size=0.008,
                            )
                        )
                up_axis = (
                    snapshot.get("config", {}).get("model_up_axis")
                    or plan.get("model_up_axis")
                    or "+z"
                )
                up = np.zeros(3)
                up["xyz".index(up_axis[-1])] = (
                    -1 if up_axis.startswith("-") else 1
                )
                client.scene.set_up_direction(tuple(up))
                if reset_camera:
                    reach = max(
                        2.0,
                        float(
                            np.linalg.norm(
                                (positions - center) / scale, axis=1
                            ).max()
                        )
                        * 1.3,
                    )
                    side = np.roll(up, 1)
                    client.camera.up_direction = tuple(up)
                    client.camera.look_at = (0.0, 0.0, 0.0)
                    client.camera.position = tuple(
                        (side + up * 0.65 + np.cross(up, side) * 0.5) * reach
                    )
                    client.camera.far = max(1000.0, reach * 20)
                r = plan.get("adjusted_radius")
                target_text = (
                    np.asarray(plan["adjusted_target"]).round(4).tolist()
                    if "adjusted_target" in plan
                    else "未单独记录"
                )
                lines = [
                    f"C: {np.asarray(support['center']).round(4).tolist()}",
                    f"R: {support['radius']:.4g}",
                    f"T: {target_text}",
                    "r: " + (f"{r:.4g}" if r is not None else "未单独记录"),
                    f"Query distance: {plan['query_distance']:.4g}",
                    f"Virtual views: {len(snapshot['cameras'])-1}",
                    "Support points: "
                    + ("saved" if point_path.is_file() else "unavailable"),
                ]
                details.content = "```text\n" + "\n".join(lines) + "\n```"
            except Exception as error:
                details.content = (
                    "无法读取该规划。请检查所选实验的保存文件。"
                )
                client.add_notification("读取失败", str(error), color="red")

        for handle in visible.values():
            handle.on_update(lambda _: draw())
        draw(True)


class AnalysisServer:
    def __init__(
        self,
        output_root,
        host="0.0.0.0",
        port=8081,
        result_dir=None,
        spatial_port=8082,
    ):
        self.output_root = Path(output_root).resolve()
        self.host = host
        if port == spatial_port:
            raise ValueError("分析与空间服务必须使用不同端口。")
        self.port = port
        self.spatial_port = spatial_port
        self.spatial = None
        self.lock = threading.Lock()
        self.app = self.build(result_dir)

    def close(self):
        self.app.close()
        if self.spatial is not None:
            self.spatial.close()

    def build(self, result_dir=None):
        with gr.Blocks(title="VCAR 实验分析") as app:
            gr.Markdown(
                "# VCAR 实验分析\n读取已有证据，不重新分割。输入历史实验目录可回看其筛查过程和空间规划。"
            )
            with gr.Row():
                directory = gr.Textbox(
                    label="实验目录", value=str(result_dir or ""), scale=5
                )
                reload_button = gr.Button("加载 / 刷新", scale=1)
            summary = gr.HTML()
            with gr.Tab("逐帧筛查"):
                with gr.Row():
                    stage = gr.Dropdown(
                        list(STAGES), value="主补全视图", label="证据来源"
                    )
                    category = gr.Dropdown(
                        FILTERS, value="全部", label="只看这些视图"
                    )
                with gr.Row():
                    previous_frame = gr.Button(
                        "上一帧", scale=0, interactive=False
                    )
                    frame = gr.Slider(
                        0,
                        1,
                        value=0,
                        step=1,
                        label="采样视图",
                        interactive=False,
                        scale=5,
                    )
                    next_frame = gr.Button(
                        "下一帧", scale=0, interactive=False
                    )
                frame_info = gr.HTML()
                rows = gr.State([])
                gallery = gr.Gallery(
                    label="同一视图的筛查过程",
                    columns=3,
                    rows=2,
                    height="auto",
                    object_fit="contain",
                    interactive=False,
                    format="png",
                    elem_id="screening-gallery",
                )
                metrics = gr.Dataframe(
                    headers=["指标", "结果"], interactive=False, wrap=True
                )
                gr.Markdown(
                    "IoU、支持点检查与去伪影方向筛查决定整帧资格，不裁剪轮廓。DINO 三区掩码对低置信正票撤回、对高置信外溢豁免负票。"
                )
            with gr.Tab("空间规划"):
                gr.Markdown(
                    "查看 C/T、R/r、包围盒、核心/伪影点云和实际采样轨迹。该场景独立于主页面，不加载 Gaussian 模型。"
                )
                spatial_button = gr.Button("打开 / 刷新空间规划")
                spatial_html = gr.HTML()

            def show(index, records):
                if index is None or not records:
                    return [], [], "<p>没有匹配的采样视图。</p>"
                index = max(0, min(int(index), len(records) - 1))
                row = records[index]
                info = (
                    f"<p>{index + 1} / {len(records)} · 帧 {row['sam_frame_idx']} · "
                    f"{escape(frame_decision(row))} · {escape(row['camera_id'])}</p>"
                )
                try:
                    return frame_gallery(row), decision_details(row), info
                except Exception as error:
                    return [], [("无法展示", str(error))], info

            def frame_buttons(index, records):
                index = int(index or 0)
                return (
                    gr.update(interactive=bool(records) and index > 0),
                    gr.update(
                        interactive=bool(records) and index < len(records) - 1
                    ),
                )

            def display_frame(index, records):
                return (*show(index, records), *frame_buttons(index, records))

            def previous(index, records):
                index = max(0, min(int(index or 0) - 1, len(records) - 1))
                return index, *display_frame(index, records)

            def next_view(index, records):
                index = max(0, min(int(index or 0) + 1, len(records) - 1))
                return index, *display_frame(index, records)

            def load(value, source, selection, request: gr.Request):
                if not value and request is not None:
                    value = request.query_params.get("directory", "")
                if not value:
                    return (
                        "",
                        "<p>输入实验目录后加载。</p>",
                        [],
                        gr.update(maximum=1, value=0, interactive=False),
                        [],
                        [],
                        "",
                        *frame_buttons(0, []),
                    )
                try:
                    path = resolve_directory(self.output_root, value)
                    all_rows = records_for_stage(path, STAGES[source])
                    records = select_rows(all_rows, selection)
                    images, details, frame_text = show(0, records)
                    slider = gr.update(
                        maximum=max(1, len(records) - 1),
                        value=0,
                        interactive=len(records) > 1,
                    )
                    status_path = path / "experiment.json"
                    status = (
                        read_json(status_path).get("status")
                        if status_path.is_file()
                        else "历史结果"
                    )
                    rejected = sum(
                        row.get("accepted") is False for row in all_rows
                    )
                    info = (
                        f"<p><b>{escape(path.name)}</b> · {escape(str(status))} · "
                        f"保存 {len(all_rows)} 帧 · 拒绝 {rejected} 帧</p>"
                    )
                    if not all_rows:
                        info += "<p>此阶段未执行或未保存逐帧证据。空间规划仍可单独查看。</p>"
                    return (
                        str(path),
                        info,
                        records,
                        slider,
                        images,
                        details,
                        frame_text,
                        *frame_buttons(0, records),
                    )
                except Exception as error:
                    return (
                        value,
                        "<p>" + escape(str(error)) + "</p>",
                        [],
                        gr.update(maximum=1, value=0, interactive=False),
                        [],
                        [],
                        "",
                        *frame_buttons(0, []),
                    )

            def spatial(value, request: gr.Request):
                try:
                    path = resolve_directory(self.output_root, value)
                    load_snapshot(path)
                    with self.lock:
                        if self.spatial is None:
                            self.spatial = SpatialViewer(
                                self.output_root, self.host, self.spatial_port
                            )
                        port = self.spatial.port
                    url = (
                        urlsplit(str(request.url))
                        if request
                        else urlsplit("http://localhost")
                    )
                    hostname = url.hostname or "localhost"
                    address = spatial_address(
                        url.scheme or "http", hostname, port, path
                    )
                    return (
                        f'<p><a href="{escape(address)}" target="_blank" rel="noopener">新窗口查看空间规划</a>（端口 {port}）</p>'
                        f'<iframe src="{escape(address)}" title="空间规划" style="width:100%;height:720px;border:0"></iframe>'
                    )
                except Exception as error:
                    return "<p>" + escape(str(error)) + "</p>"

            inputs = [directory, stage, category]
            outputs = [
                directory,
                summary,
                rows,
                frame,
                gallery,
                metrics,
                frame_info,
                previous_frame,
                next_frame,
            ]
            reload_button.click(load, inputs, outputs)
            stage.change(load, inputs, outputs)
            category.change(load, inputs, outputs)
            app.load(load, inputs, outputs)
            display_outputs = [
                gallery,
                metrics,
                frame_info,
                previous_frame,
                next_frame,
            ]
            frame.input(
                display_frame,
                [frame, rows],
                display_outputs,
                trigger_mode="always_last",
            )
            previous_frame.click(
                previous, [frame, rows], [frame, *display_outputs]
            )
            next_frame.click(
                next_view, [frame, rows], [frame, *display_outputs]
            )
            directory.input(lambda: "", outputs=spatial_html)
            spatial_button.click(spatial, [directory], spatial_html)
        return app


def start_analysis_server(
    output_root,
    host="0.0.0.0",
    port=8081,
    result_dir=None,
    spatial_port=8082,
):
    for key in ("NO_PROXY", "no_proxy"):
        entries = [
            item for item in os.environ.get(key, "").split(",") if item
        ]
        for local in ("127.0.0.1", "localhost", "::1"):
            if local not in entries:
                entries.append(local)
        os.environ[key] = ",".join(entries)
    require_available_port(host, port)
    server = AnalysisServer(output_root, host, port, result_dir, spatial_port)
    try:
        server.app.launch(
            server_name=host,
            server_port=server.port,
            prevent_thread_lock=True,
            inbrowser=False,
            share=False,
            quiet=True,
            show_error=True,
            css=ANALYSIS_CSS,
        )
    except Exception:
        server.close()
        raise
    return server

"""VCAR-specific integration with Viser's browser camera controls.

Viser 1.1 exposes camera poses to Python, but not the movement and rotation
rates owned by its browser-side ``camera-controls`` instance. Correcting every
pose after it reaches Python creates a visible client/server feedback loop.
This module instead prepares an isolated, process-local copy of Viser's bundled
client whose native controls read two VCAR speed variables, rotate around a
fixed eye position, and move the keyboard in the camera's current local frame.
Mouse input is reserved for yaw/pitch rotation. The installed Viser package is
never modified.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import re
import tempfile
import threading
from typing import Literal

import numpy as np
import viser
import viser._viser as viser_impl
from viser import _messages as viser_messages
import zstandard


UpAxis = Literal["+x", "-x", "+y", "-y", "+z", "-z"]
UP_AXIS_CHOICES: tuple[UpAxis, ...] = (
    "+x",
    "-x",
    "+y",
    "-y",
    "+z",
    "-z",
)
_UP_AXIS_VECTORS: dict[UpAxis, tuple[float, float, float]] = {
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}
_MODEL_TO_VIEWER_ROTATIONS: dict[
    UpAxis,
    tuple[tuple[float, float, float], ...],
] = {
    # R_viewer_model maps the selected signed model axis to viewer +Z. The
    # remaining quarter-turn convention preserves model +X for Y/Z-up scenes
    # and model +Y for X-up scenes, avoiding an arbitrary extra yaw.
    "+x": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
    "-x": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)),
    "+y": ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    "-y": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
    "+z": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "-z": ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
}

_CLIENT_PAYLOAD_PATTERN = re.compile(
    r'data-c="(?P<payload>[A-Za-z0-9+/=]+)" '
    r'data-cs="(?P<size>[0-9]+)"'
)
_IDENTIFIER = r"[$A-Za-z_][$A-Za-z0-9_]*"
_CAMERA_LOOP_PATTERN = re.compile(
    rf"(?P<hook>{_IDENTIFIER})\(\("
    rf"(?P<frame>{_IDENTIFIER}),(?P<delta>{_IDENTIFIER})\)=>\{{"
    rf"let (?P<controls>{_IDENTIFIER})="
    rf"(?P<viewer>{_IDENTIFIER})\.cameraControl,"
    rf"(?P<held>{_IDENTIFIER})=(?P<held_ref>{_IDENTIFIER})\.current;"
    rf"if\((?P=controls)===null\|\|(?P=held)\.size===0\|\|"
    rf"!(?P=controls)\.enabled\)return;"
    rf"let (?P<linear>{_IDENTIFIER})=2\*(?P=delta),"
    rf"(?P<angular>{_IDENTIFIER})=50\*(?P<math>{_IDENTIFIER})"
    rf"\.DEG2RAD\*(?P=delta);"
    rf"(?P=held)\.has\(`KeyA`\)&&(?P=controls)\.truck\(-(?P=linear),0,!1\),"
    rf"(?P=held)\.has\(`KeyD`\)&&(?P=controls)\.truck\((?P=linear),0,!1\),"
    rf"(?P=held)\.has\(`KeyW`\)&&(?P=controls)\.forward\((?P=linear),!1\),"
    rf"(?P=held)\.has\(`KeyS`\)&&(?P=controls)\.forward\(-(?P=linear),!1\),"
    rf"(?P=held)\.has\(`KeyQ`\)&&(?P=controls)\.elevate\(-(?P=linear),!1\),"
    rf"(?P=held)\.has\(`KeyE`\)&&(?P=controls)\.elevate\((?P=linear),!1\),"
    rf"(?P=held)\.has\(`ArrowLeft`\)&&(?P=controls)\.rotate\(-(?P=angular),0,!0\),"
    rf"(?P=held)\.has\(`ArrowRight`\)&&(?P=controls)\.rotate\((?P=angular),0,!0\),"
    rf"(?P=held)\.has\(`ArrowUp`\)&&(?P=controls)\.rotate\(0,-(?P=angular),!0\),"
    rf"(?P=held)\.has\(`ArrowDown`\)&&(?P=controls)\.rotate\(0,(?P=angular),!0\)"
    rf"\}}\)"
)
_CAMERA_CONTROL_ANCHOR = ".cameraControl,"
_NAVIGATION_SCRIPT = Path(__file__).with_name("viser_navigation.js")
_VISER_MODULE_LOCK = threading.Lock()


def up_axis_vector(axis: str) -> tuple[float, float, float]:
    """Return one validated signed axis in model coordinates."""
    try:
        return _UP_AXIS_VECTORS[axis]  # type: ignore[index]
    except KeyError as error:
        raise ValueError(
            f"up_axis must be one of {', '.join(UP_AXIS_CHOICES)}"
        ) from error


def model_to_viewer_rotation(axis: str) -> np.ndarray:
    """Return R_viewer_model for one selected signed model-up axis."""
    try:
        values = _MODEL_TO_VIEWER_ROTATIONS[axis]  # type: ignore[index]
    except KeyError as error:
        raise ValueError(
            f"up_axis must be one of {', '.join(UP_AXIS_CHOICES)}"
        ) from error
    rotation = np.asarray(values, dtype=np.float32).copy()
    selected_up = np.asarray(up_axis_vector(axis), dtype=np.float32)
    if not (
        np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        and np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6)
        and np.allclose(rotation @ selected_up, (0.0, 0.0, 1.0))
    ):
        raise RuntimeError(f"Invalid model-to-viewer rotation for {axis}")
    return rotation


def _patch_camera_loop(match: re.Match[str]) -> str:
    groups = match.groupdict()
    return (
        f"{groups['hook']}(({groups['frame']},{groups['delta']})=>{{"
        f"__vcarUpdateNavigation({groups['viewer']}.cameraControl,"
        f"{groups['held_ref']}.current,{groups['delta']})"
        f"}})"
    )


def patch_viser_client_html(stock_html: str) -> str:
    """Patch one bundled Viser HTML document for native speed control."""
    payload_match = _CLIENT_PAYLOAD_PATTERN.search(stock_html)
    if payload_match is None:
        raise RuntimeError(
            "The installed Viser client bundle has an unsupported format"
        )
    expected_size = int(payload_match.group("size"))
    try:
        compressed = base64.b64decode(payload_match.group("payload"), validate=True)
        javascript_bytes = zstandard.ZstdDecompressor().decompress(
            compressed,
            max_output_size=expected_size,
        )
    except (ValueError, zstandard.ZstdError) as error:
        raise RuntimeError("Could not decode the installed Viser client") from error
    if len(javascript_bytes) != expected_size:
        raise RuntimeError("The installed Viser client size is inconsistent")

    javascript = javascript_bytes.decode("utf-8")
    matches: dict[tuple[int, int], re.Match[str]] = {}
    anchor_offset = javascript.find(_CAMERA_CONTROL_ANCHOR)
    while anchor_offset >= 0:
        # Restrict the structural regex to a small region around each
        # camera-control reference. Searching an unsupported multi-megabyte
        # minified bundle directly can otherwise trigger excessive regex
        # backtracking before we report the version mismatch.
        window_start = max(0, anchor_offset - 512)
        window_end = min(len(javascript), anchor_offset + 1024)
        match = _CAMERA_LOOP_PATTERN.search(
            javascript,
            window_start,
            window_end,
        )
        if match is not None and match.start() <= anchor_offset <= match.end():
            matches[(match.start(), match.end())] = match
        anchor_offset = javascript.find(
            _CAMERA_CONTROL_ANCHOR,
            anchor_offset + len(_CAMERA_CONTROL_ANCHOR),
        )

    if len(matches) != 1:
        raise RuntimeError(
            "The installed Viser client camera controls are incompatible "
            f"with VCAR (matched {len(matches)} control loops)"
        )
    match = next(iter(matches.values()))
    patched_javascript = (
        _NAVIGATION_SCRIPT.read_text(encoding="utf-8")
        + "\n"
        + javascript[: match.start()]
        + _patch_camera_loop(match)
        + javascript[match.end() :]
    )
    patched_bytes = patched_javascript.encode("utf-8")
    patched_payload = base64.b64encode(
        zstandard.ZstdCompressor(level=1).compress(patched_bytes)
    ).decode("ascii")
    attributes = f'data-c="{patched_payload}" data-cs="{len(patched_bytes)}"'
    return (
        stock_html[: payload_match.start()]
        + attributes
        + stock_html[payload_match.end() :]
    )


def create_vcar_viser_server(
    *,
    host: str,
    port: int,
    label: str,
) -> tuple[viser.ViserServer, tempfile.TemporaryDirectory[str]]:
    """Create a Viser server backed by an isolated patched client bundle."""
    stock_build = Path(viser_impl.__file__).resolve().parent / "client" / "build"
    stock_index = stock_build / "index.html"
    if not stock_index.is_file():
        raise RuntimeError(f"Viser client bundle is missing: {stock_index}")

    temporary = tempfile.TemporaryDirectory(prefix="vcar-viser-client-")
    temporary_root = Path(temporary.name)
    patched_build = temporary_root / "client" / "build"
    try:
        patched_build.mkdir(parents=True)
        patched_html = patch_viser_client_html(stock_index.read_text(encoding="utf-8"))
        (patched_build / "index.html").write_text(
            patched_html,
            encoding="utf-8",
        )

        # Viser currently derives its HTTP root from its module path and does
        # not expose a custom-client argument. Redirect that lookup only while
        # this one server is constructed; the installed module and files stay
        # untouched, and the server thread retains the resolved temporary path.
        with _VISER_MODULE_LOCK:
            original_module_path = viser_impl.__file__
            viser_impl.__file__ = str(temporary_root / "_viser.py")
            try:
                server = viser.ViserServer(host=host, port=port, label=label)
            finally:
                viser_impl.__file__ = original_module_path
    except Exception:
        temporary.cleanup()
        raise
    return server, temporary


def set_client_navigation_speeds(
    client: viser.ClientHandle,
    movement_speed: float,
    rotation_speed: float,
) -> None:
    """Update browser-native camera speeds without rewriting its pose."""
    movement = float(movement_speed)
    rotation = float(rotation_speed)
    if not 0.1 <= movement <= 5.0:
        raise ValueError("movement_speed must be between 0.1 and 5.0")
    if not 0.1 <= rotation <= 3.0:
        raise ValueError("rotation_speed must be between 0.1 and 3.0")
    client._websock_connection.queue_message(  # type: ignore[attr-defined]
        viser_messages.RunJavascriptMessage(
            source=(
                f"window.__VCAR_MOVEMENT_SPEED__={movement!r};"
                f"window.__VCAR_ROTATION_SPEED__={rotation!r};"
            )
        )
    )


def open_analysis_page(client, port, directory):
    """沿用浏览器主机名打开独立页面；弹窗被拦截时保留可点击链接。"""
    script = """
    (() => {
      const url = new URL(window.location.href);
      url.port = PORT;
      url.pathname = '/';
      url.search = new URLSearchParams({directory: DIRECTORY}).toString();
      url.hash = '';
      let link = document.getElementById('vcar-analysis-link');
      if (!link) {
        link = document.createElement('a');
        link.id = 'vcar-analysis-link';
        link.target = '_blank';
        link.rel = 'noopener';
        link.textContent = '打开分析页面';
        link.style.cssText = 'position:fixed;bottom:20px;left:20px;z-index:9999;padding:10px;background:white;color:#1763ad;border-radius:6px';
        document.body.appendChild(link);
      }
      link.href = url.href;
      window.open(url.href, '_blank', 'noopener');
    })();
    """
    script = script.replace('PORT', json.dumps(str(int(port))))
    script = script.replace('DIRECTORY', json.dumps(directory))
    client._websock_connection.queue_message(viser_messages.RunJavascriptMessage(source=script))

"""Launch the independent VCAR interactive 3DGS viewer.

Usage:
    conda activate VCAR
    python seg_interactive_viewer.py --ply_path /path/to/point_cloud.ply

Start the SAM service separately before running segmentation.  The viewer uses
port 8080 by default. Outputs are written beside the input PLY unless
``--output_path`` is provided. The Gradio application remains independent.
Optional DINO foreground checking uses a local checkpoint configured through
``--dino-model-path`` or ``VCAR_DINOV3_MODEL_PATH`` and is enabled in the UI.
"""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import importlib.util
import os
from pathlib import Path
import re
import socket
import sys


# Gaussian Splatting uses top-level imports such as ``utils.*`` internally.
# Add the vendored repository exactly as the project's documented PYTHONPATH
# setup does, so this standalone entry point works without extra shell state.
PROJECT_ROOT = Path(__file__).resolve().parent
GAUSSIAN_SPLATTING_ROOT = PROJECT_ROOT / "gaussiansplatting"
if str(GAUSSIAN_SPLATTING_ROOT) not in sys.path:
    sys.path.insert(0, str(GAUSSIAN_SPLATTING_ROOT))


def _validate_runtime_dependencies() -> None:
    """Report the complete missing dependency set before importing the viewer."""
    required_modules = {
        "cv2": "opencv-python-headless",
        "gsplat": "gsplat",
        "numpy": "numpy",
        "plyfile": "plyfile",
        "requests": "requests",
        "torch": "a CUDA-enabled PyTorch build (see Install.md)",
        "viser": "viser>=1.1.0,<2",
        "zstandard": "zstandard>=0.20,<1",
    }
    missing = [
        package
        for module, package in required_modules.items()
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        raise RuntimeError(
            "Missing VCAR runtime dependencies: "
            f"{', '.join(missing)}. Install requirements.txt and the CUDA "
            "dependencies described in Install.md."
        )
    try:
        viser_version = version("viser")
    except PackageNotFoundError as error:
        raise RuntimeError("Cannot determine the installed Viser version") from error
    release_match = re.match(r"^(\d+)\.(\d+)\.(\d+)", viser_version)
    if release_match is None:
        raise RuntimeError(f"Unsupported Viser version string: {viser_version}")
    release = tuple(int(component) for component in release_match.groups())
    if release < (1, 1, 0) or release >= (2, 0, 0):
        raise RuntimeError(
            f"Unsupported Viser version {viser_version}; VCAR requires "
            "viser>=1.1.0,<2"
        )
    if not GAUSSIAN_SPLATTING_ROOT.is_dir():
        raise RuntimeError(
            "Missing vendored Gaussian Splatting repository: "
            f"{GAUSSIAN_SPLATTING_ROOT}. Follow Install.md."
        )


def parse_args() -> argparse.Namespace:
    """Parse the standalone viewer command line."""
    parser = argparse.ArgumentParser(
        description="Explore and segment a trained 3DGS scene with Viser."
    )
    parser.add_argument(
        "--ply-path",
        "--ply_path",
        dest="ply_path",
        default=os.environ.get("VCAR_DEFAULT_PLY_PATH", ""),
        help="Input 3DGS .ply file.",
    )
    parser.add_argument(
        "--output-path",
        "--output_path",
        dest="output_path",
        default=os.environ.get("VCAR_DEFAULT_OUTPUT_PATH", ""),
        help="Output root. Defaults to the input PLY directory.",
    )
    parser.add_argument(
        "--source-path",
        default=os.environ.get("VCAR_DEFAULT_SOURCE_PATH", ""),
        help="Optional original training-data path.",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--analysis-port", type=int, default=8081)
    parser.add_argument("--spatial-port", type=int, default=8082)
    parser.add_argument(
        "--navigation-renderer",
        choices=("hybrid", "browser", "server"),
        default="hybrid",
        help=(
            "Navigation renderer: hybrid uses local WebGL while moving and "
            "a high-quality full-SH server refinement when still; browser is "
            "local-only; server streams every CUDA-rendered JPEG frame."
        ),
    )
    parser.add_argument(
        "--up-axis",
        choices=("+x", "-x", "+y", "-y", "+z", "-z"),
        default=os.environ.get("VCAR_UP_AXIS", "+z").lower(),
        help=(
            "Signed model axis rotated onto the Viewer's fixed +Z direction. "
            "It can also be changed while navigating (default: +z). For a "
            "negative axis, use the --up-axis=-y form."
        ),
    )
    parser.add_argument(
        "--browser-max-gaussians",
        type=int,
        default=1_000_000,
        help=(
            "Maximum splats in the browser navigation proxy; 0 disables the "
            "limit. Frozen query images always use the complete model."
        ),
    )
    parser.add_argument(
        "--sam-api-url",
        default="http://localhost:8000",
        help="Base URL of the running SAM segmentation service.",
    )
    parser.add_argument(
        "--dino-model-path",
        default="",
        help=(
            "Optional local DINOv3 Transformers checkpoint directory. "
            "Otherwise use VCAR_DINOV3_MODEL_PATH or an existing local checkpoint. "
            "Foreground checking is enabled by default at threshold 0.5."
        ),
    )
    parser.add_argument(
        "--preview-resolution",
        type=int,
        default=640,
        help="Maximum preview image dimension while navigating.",
    )
    parser.add_argument(
        "--render-resolution",
        type=int,
        default=1920,
        help=(
            "Maximum full-SH image dimension after movement stops and when "
            "frozen (default: 1920)."
        ),
    )
    args = parser.parse_args()
    if not args.ply_path:
        parser.error(
            "--ply_path is required unless VCAR_DEFAULT_PLY_PATH is set"
        )
    ports = (args.port, args.analysis_port, args.spatial_port)
    if any(port < 1 or port > 65535 for port in ports) or len(set(ports)) != 3:
        parser.error("Viewer, analysis and spatial ports must be distinct values in 1–65535")
    if args.browser_max_gaussians < 0:
        parser.error("--browser-max-gaussians cannot be negative")
    if args.preview_resolution < 64:
        parser.error("--preview-resolution must be at least 64")
    if args.render_resolution < args.preview_resolution:
        parser.error(
            "--render-resolution cannot be smaller than --preview-resolution"
        )
    ply_path = Path(args.ply_path).expanduser().resolve()
    if not ply_path.is_file() or ply_path.suffix.lower() != ".ply":
        parser.error(f"--ply_path must point to an existing .ply file: {ply_path}")
    args.ply_path = str(ply_path)
    if args.output_path:
        args.output_path = str(Path(args.output_path).expanduser().resolve())
    else:
        args.output_path = str(ply_path.parent)
    return args


def check_service_ports(host: str, ports: dict[str, int]) -> None:
    """启动前一次检查三个服务端口；此检查不占用 GPU，也不长期预留端口。"""
    errors = []
    for option, port in ports.items():
        family = socket.AF_INET6 if ':' in host else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
            except OSError as error:
                errors.append(f'{option} {port}: {error}')
    if errors:
        raise RuntimeError('Service ports are unavailable. Choose unused ports with '
                           '--port, --analysis-port and --spatial-port:\n' + '\n'.join(errors))


def main() -> None:
    """Load one scene and serve its independent interactive viewer."""
    args = parse_args()
    check_service_ports(args.host, {
        '--port': args.port,
        '--analysis-port': args.analysis_port,
        '--spatial-port': args.spatial_port,
    })

    # PLY validation has no third-party imports, so malformed input is reported
    # even when the heavy rendering environment is incomplete.
    from seg_utils.ply_validation import inspect_3dgs_ply

    inspect_3dgs_ply(args.ply_path)
    _validate_runtime_dependencies()

    from seg_utils.pipeline import create_ply_segmentation_context
    from seg_utils.viser_rendering import InteractiveViewerConfig
    from seg_utils.viser_viewer import InteractiveSegmentationViewer

    ctx = create_ply_segmentation_context(
        ply_path=args.ply_path,
        source_path=args.source_path or None,
    )
    viewer_config = InteractiveViewerConfig(
        navigation_renderer=args.navigation_renderer,
        up_axis=args.up_axis,
        browser_max_gaussians=args.browser_max_gaussians,
        preview_max_dimension=args.preview_resolution,
        final_max_dimension=args.render_resolution,
    )
    viewer = InteractiveSegmentationViewer(
        ctx=ctx,
        host=args.host,
        port=args.port,
        sam_api_url=args.sam_api_url,
        output_path=args.output_path,
        viewer_config=viewer_config,
        dino_model_path=args.dino_model_path,
        analysis_port=args.analysis_port,
        spatial_port=args.spatial_port,
    )
    # Another process can bind after preflight while the model loads. Do not
    # silently move the main viewer onto an analysis/spatial port in that race.
    actual_port = int(viewer.server.get_port())
    if actual_port != args.port:
        viewer.server.stop()
        raise RuntimeError(f'Viewer port {args.port} became unavailable during startup; '
                           'choose another --port and restart')
    browser_host = "localhost" if args.host in {"0.0.0.0", "::"} else args.host
    print(f"VCAR interactive viewer: http://{browser_host}:{actual_port}")
    print(f"Analysis: {args.analysis_port}; spatial planning: {args.spatial_port} (started on demand)")
    if args.host in {"0.0.0.0", "::"}:
        print(
            "Remote access: forward this exact port directly; the forwarding "
            "path must preserve the WebSocket Sec-WebSocket-Protocol header."
        )
    viewer.run()


if __name__ == "__main__":
    main()

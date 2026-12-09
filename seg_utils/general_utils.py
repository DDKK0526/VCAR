import os
from pathlib import Path
import threading
from typing import Iterable, Sequence
from urllib.parse import urlparse

import cv2
import torch
import requests
import numpy as np
from tqdm import tqdm
from argparse import ArgumentParser, Namespace
from plyfile import PlyData, PlyElement
from gaussiansplatting.scene.gaussian_model import GaussianModel
from seg_utils.render_utils import render_gsplat_camera


SAM_CONNECT_TIMEOUT_SECONDS = 5.0
SAM_READ_TIMEOUT_SECONDS = 1800.0
_SAM_REQUEST_LOCKS = {}
_SAM_LOCKS_GUARD = threading.Lock()


def _sam_http_session(api_url):
    """Create a session that cannot proxy loopback SAM requests."""
    session = requests.Session()
    hostname = urlparse(api_url).hostname
    if hostname in {"localhost", "127.0.0.1", "::1"}:
        session.trust_env = False
    return session


def validate_sam_service(
    api_url,
    timeout=SAM_CONNECT_TIMEOUT_SECONDS,
    required_capabilities=(),
):
    """Check the SAM API contract before rendering a segmentation batch."""
    health_url = f"{api_url.rstrip('/')}/"
    try:
        with _sam_http_session(health_url) as session:
            response = session.get(health_url, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(
            f"SAM service is unavailable at {health_url}. Start "
            "sam3_segment_api.py before segmentation."
        ) from error
    try:
        payload = response.json()
    except requests.exceptions.JSONDecodeError as error:
        raise RuntimeError(
            f"SAM health endpoint returned non-JSON content: {health_url}"
        ) from error
    if not isinstance(payload, dict) or payload.get("status") != "running":
        raise RuntimeError(
            f"Unexpected SAM health response from {health_url}: {payload!r}"
        )
    capabilities = payload.get("capabilities", [])
    if not isinstance(capabilities, list):
        capabilities = []
    missing = sorted(set(required_capabilities) - set(capabilities))
    if missing:
        raise RuntimeError(
            "The running SAM service is missing required capabilities "
            f"{missing}. Stop the old service and restart the repository-root "
            "sam3_segment_api.py."
        )
    return payload


def get_combined_args(parser : ArgumentParser, model_path):
    # cmdlne_string = sys.argv[1:]
    # cfgfile_string = "Namespace()"
    cmdlne_string = ['--model_path', model_path]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)


    try:
        cfgfilepath = os.path.join(model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v is not None:
            merged_dict[k] = v
    return Namespace(**merged_dict)


_DEFAULT_PLY_EXPORT_CHUNK_SIZE = 262144


def write_gaussian_ply(
    save_path: str | os.PathLike[str],
    attr_names: Sequence[str],
    row_blocks: Iterable[np.ndarray],
    total_rows: int,
) -> Path:
    """Write vertex attributes as a binary little-endian float32 PLY file."""
    path = Path(save_path)
    if path.parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {int(total_rows)}",
        *[f"property float {name}" for name in attr_names],
        "end_header",
    ]
    header_bytes = ("\n".join(header_lines) + "\n").encode("ascii")
    expected_cols = len(attr_names)
    written_rows = 0
    with open(path, "wb", buffering=8 * 1024 * 1024) as handle:
        handle.write(header_bytes)
        for block in row_blocks:
            arr = np.asarray(block, dtype="<f4")
            if arr.size == 0:
                continue
            if arr.ndim != 2 or arr.shape[1] != expected_cols:
                raise ValueError(
                    f"Expected block shape (N, {expected_cols}), got {arr.shape}"
                )
            arr = np.ascontiguousarray(arr, dtype="<f4")
            handle.write(arr)
            written_rows += int(arr.shape[0])
    if written_rows != int(total_rows):
        raise ValueError(
            f"Expected {int(total_rows)} PLY vertices, wrote {written_rows}"
        )
    return path


def _normalize_selection_indices(indices_mask, device: torch.device) -> torch.Tensor:
    """Convert boolean masks or integer indices into a 1D long tensor on device."""
    if isinstance(indices_mask, torch.Tensor):
        if indices_mask.dtype == torch.bool:
            return torch.nonzero(
                indices_mask.to(device=device).reshape(-1), as_tuple=False
            ).squeeze(-1)
        return indices_mask.to(device=device, dtype=torch.long).reshape(-1)
    arr = np.asarray(indices_mask)
    if arr.dtype == np.bool_:
        return torch.as_tensor(
            np.flatnonzero(arr.reshape(-1)), dtype=torch.long, device=device
        )
    return torch.as_tensor(arr.reshape(-1), dtype=torch.long, device=device)


def _iter_gaussian_attribute_blocks(
    pc,
    indices_t: torch.Tensor,
    chunk_size: int,
):
    xyz_t = pc._xyz.detach()
    f_dc_t = pc._features_dc.detach()
    f_rest_t = pc._features_rest.detach()
    opacity_t = pc._opacity.detach()
    scaling_t = pc._scaling.detach()
    rotation_t = pc._rotation.detach()
    total_rows = int(indices_t.numel())
    for start in range(0, total_rows, chunk_size):
        chunk_idx = indices_t[start : start + chunk_size]
        xyz = xyz_t[chunk_idx].cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = (
            f_dc_t[chunk_idx]
            .transpose(1, 2)
            .flatten(start_dim=1)
            .contiguous()
            .cpu()
            .numpy()
        )
        f_rest = (
            f_rest_t[chunk_idx]
            .transpose(1, 2)
            .flatten(start_dim=1)
            .contiguous()
            .cpu()
            .numpy()
        )
        opacities = opacity_t[chunk_idx].cpu().numpy()
        scale = scaling_t[chunk_idx].cpu().numpy()
        rotation = rotation_t[chunk_idx].cpu().numpy()
        yield np.concatenate(
            (xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1
        )


def save_gs(pc, indices_mask, save_path, chunk_size: int = _DEFAULT_PLY_EXPORT_CHUNK_SIZE):
    src_device = pc._xyz.device
    indices_t = _normalize_selection_indices(indices_mask, src_device)
    total_rows = int(indices_t.numel())
    step = max(int(chunk_size), 1)
    attr_names = list(pc.construct_list_of_attributes())
    write_gaussian_ply(
        save_path,
        attr_names,
        _iter_gaussian_attribute_blocks(pc, indices_t, step),
        total_rows,
    )


def save_background_gs(pc, foreground_indices_mask, save_path):
    """Save background GS (remove foreground points)"""
    total_points = pc._xyz.shape[0]
    all_indices = torch.arange(total_points)

    # Background contains every point outside the foreground mask.
    background_mask = torch.ones(total_points, dtype=torch.bool)
    if isinstance(foreground_indices_mask, torch.Tensor):
        if foreground_indices_mask.device != torch.device('cpu'):
            foreground_indices_mask = foreground_indices_mask.cpu()
    else:
        foreground_indices_mask = torch.tensor(foreground_indices_mask)

    background_mask[foreground_indices_mask] = False
    background_indices = all_indices[background_mask]

    save_gs(pc, background_indices, save_path)


def load_masks_from_folder(mask_folder):
    """Load numbered JPEG/PNG masks without ambiguous frame identities."""
    mask_files = [f for f in os.listdir(mask_folder)
                  if os.path.splitext(f)[1].lower() in {'.jpg', '.png'}]
    masks_dict = {}

    for mask_file in mask_files:
        # Extract frame index from file name, e.g. 00005.jpg -> 5
        frame_idx = int(os.path.splitext(mask_file)[0])
        if frame_idx in masks_dict:
            raise ValueError(f"Duplicate mask frame index: {frame_idx}")
        mask_path = os.path.join(mask_folder, mask_file)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Could not read mask: {mask_path}")
        mask = (mask > 128).astype(np.uint8)
        masks_dict[frame_idx] = mask

    return masks_dict


def call_sam_video_segment(frame_folder, first_frame_idx, points, boxes, text=None, object_name=None,
                           background_color=[255, 255, 255], api_url="http://localhost:8000/segment",
                           connect_timeout=SAM_CONNECT_TIMEOUT_SECONDS,
                           read_timeout=SAM_READ_TIMEOUT_SECONDS,
                           save_segframes=True):
    """Call SAM video segmentation API"""
    if object_name is None:
        object_name = "object"

    annotations = []
    annotation = {
        "object_name": object_name,
        "frame_idx": first_frame_idx,
        "text": text
    }

    # Multiple prompt points
    if points is not None and len(points) > 0:
        annotation["points"] = [{"x": int(p[0]), "y": int(p[1]), "label": int(p[2])}
                                for p in points]
    # Only support single box
    if boxes is not None and len(boxes) > 0:
        box = boxes[0]
        annotation["box"] = {"x1": int(box[0]), "y1": int(box[1]),
                             "x2": int(box[2]), "y2": int(box[3])}

    annotations.append(annotation)

    data = {
        "frame_folder": frame_folder,
        "annotations": annotations,
        "background_color": background_color,
        "save_segframes": bool(save_segframes),
    }

    # Some managed environments configure HTTP proxies without adding
    # loopback addresses to NO_PROXY. In that case requests silently sends a
    # localhost call to the proxy, and the SAM service never sees it.
    with _SAM_LOCKS_GUARD:
        request_lock = _SAM_REQUEST_LOCKS.setdefault(api_url.rstrip('/'), threading.Lock())
    # A shared predictor must not receive overlapping preview/completion sessions.
    with request_lock, _sam_http_session(api_url) as session:
        try:
            response = session.post(
                api_url,
                json=data,
                timeout=(connect_timeout, read_timeout),
            )
        except requests.RequestException as error:
            raise RuntimeError(
                f"SAM API request failed before a response was received from "
                f"{api_url}: {error}"
            ) from error

    response_preview = response.text[:500].strip()
    try:
        response.raise_for_status()
    except requests.RequestException as error:
        detail = response_preview or "empty response body"
        raise RuntimeError(
            f"SAM API returned HTTP {response.status_code} from {api_url}: "
            f"{detail}"
        ) from error

    try:
        return response.json()
    except requests.exceptions.JSONDecodeError as error:
        detail = response_preview or "empty response body"
        content_type = response.headers.get("content-type", "unknown")
        raise RuntimeError(
            f"SAM API returned a non-JSON response from {api_url} "
            f"(content-type: {content_type}): {detail}"
        ) from error


def render_segmented_results(ply_path, cameras, save_dir, pipeline, background, sh_degree, 
                                save_mask=True, show_previews=True, show_start_frame=0, show_frames=6):
    """Render segmented 3DGS results, optional save mask"""
    seg_gaussians = GaussianModel(sh_degree)
    seg_gaussians.load_ply(ply_path)

    # An empty PLY can trigger an uncatchable SIGFPE in the gsplat CUDA kernel.
    if len(seg_gaussians.get_xyz) == 0:
        print(f"[WARN] PLY contains no Gaussians; skipping render: {ply_path}")
        del seg_gaussians
        torch.cuda.empty_cache()
        return None, [], None

    base_name = os.path.basename(ply_path).split('.')[0]
    render_seg_dir = os.path.join(save_dir, 'render_' + base_name)
    os.makedirs(render_seg_dir, exist_ok=True)

    # If save mask, create mask directory
    render_mask_dir = None
    if save_mask:
        render_mask_dir = os.path.join(save_dir, 'render_mask_' + base_name)
        os.makedirs(render_mask_dir, exist_ok=True)

    rendered_images = []
    for idx, view in enumerate(
        tqdm(cameras, desc=f"Rendering {os.path.basename(ply_path)}")
    ):
        image_name = f"{view.image_name}"
        render_image_gsplat, alphas, meta = render_gsplat_camera(
            seg_gaussians, view, view.image_width, view.image_height, backgrounds=background
        )
        render_image_bgr = cv2.cvtColor(render_image_gsplat, cv2.COLOR_RGB2BGR)
        save_path = os.path.join(render_seg_dir, f'{image_name}.jpg')
        cv2.imwrite(save_path, render_image_bgr)

        # If save mask, create mask directory
        mask = None
        if save_mask:
            # Generate mask: foreground (colored region) is white, background (black region) is black
            # Judgement criterion: RGB three channels are all close to 0 are background
            mask_path = os.path.join(render_mask_dir, f'{image_name}_mask.jpg')
            mask = (alphas[0].detach().cpu().numpy() > 0.1).astype(np.uint8) * 255
            cv2.imwrite(mask_path, mask)

        # Save 6 images for preview
        if show_previews and idx >= show_start_frame and idx < show_start_frame + show_frames:
            rendered_images.append(render_image_gsplat)
            if mask is not None:
                rendered_images.append(mask.squeeze())

    # Release GaussianModel GPU memory after rendering.
    del seg_gaussians
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    return render_seg_dir, rendered_images, render_mask_dir

import weakref
import torch
import collections
import numpy as np
from gsplat import rasterization
from gaussiansplatting.utils.graphics_utils import getWorld2View, getProjectionMatrix

RenderConfig = collections.namedtuple(
    "RenderConfig", ["white_background", "debug", "compute_cov3D_python", "convert_SHs_python"])

class VirtualCamera:
    def __init__(self, custom_id, R, T, FoVx, FoVy, image_width, image_height,
                 znear=0.01, zfar=100.0, trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device = "cuda"
                 ):
        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device" )
            self.data_device = torch.device("cuda")
        self.uid = custom_id
        self.colmap_id = custom_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_width = image_width
        self.image_height = image_height

        self.znear = znear
        self.zfar = zfar

        self.trans = trans
        self.scale = scale

        self.world_view_transform = torch.tensor(getWorld2View(R, T)).transpose(0, 1).cuda()
        self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0,1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

def create_pinhole_intrinsics(width, height, fov_degrees=45):
    """
    Create a pinhole camera intrinsic matrix from image size and field of view.
    """
    fov_rad = np.radians(fov_degrees)

    # Use the smaller dimension so the effective field of view is stable across aspect ratios.
    min_dim = min(width, height)
    focal_length = min_dim / (2 * np.tan(fov_rad / 2))

    # Set principal point to image center
    cx = width / 2.0
    cy = height / 2.0

    intrinsics = torch.tensor([
        [focal_length, 0., cx],
        [0., focal_length, cy],
        [0., 0., 1.]
    ], dtype=torch.float32)
    return intrinsics

def create_look_at_view_matrix(position, target, up=None, device=None):
    """
    Create camera transformation matrix (extrinsic matrix/view matrix) based on observation point and target point
    :param position: Camera position [x, y, z]
    :param target: Target point [x, y, z]
    :param up: Up direction vector, default is [0, 1, 0]
    :param device: Specify device (optional)
    :return:
    """
    position = torch.as_tensor(position, dtype=torch.float32, device=device)
    target = torch.as_tensor(target, dtype=torch.float32, device=position.device)

    # Default to y-axis as vertical direction
    if up is None:
        up = torch.tensor([0., 1., 0.], dtype=torch.float32, device=position.device)
    else:
        up = torch.as_tensor(up, dtype=torch.float32, device=position.device)

    # Calculate forward vector and normalize
    forward = target - position
    forward = forward / torch.linalg.norm(forward)

    # Calculate right vector
    right = torch.cross(forward, up, dim=0)
    right_norm = torch.linalg.norm(right)

    # Handle special case: forward and up direction are parallel
    if right_norm < 1e-6:
        if abs(forward[0]) > 1e-6 or abs(forward[2]) > 1e-6:
            alt_up = torch.tensor([0., 1., 0.], device=position.device)
        else:
            alt_up = torch.tensor([0., 0., 1.], device=position.device)
        right = torch.cross(forward, alt_up)
        right_norm = torch.linalg.norm(right)
    right = right / right_norm

    # Recalculate up direction to ensure orthogonality
    up_new = torch.cross(right, forward, dim=0)

    # Build rotation matrix and translation vector
    R = torch.stack([right, up_new, forward], dim=0)
    t = -torch.matmul(R, position)

    viewmat = torch.eye(4, dtype=torch.float32, device=position.device)
    viewmat[:3, :3] = R
    viewmat[:3, 3] = t
    return viewmat

def _ensure_float32(*tensors):
    """
    Ensure all tensors are float32 type
    """
    return tuple(t.float() if t.dtype != torch.float32 else t for t in tensors)

def _render_gsplat_from_matrices(
    gaussians,
    intrinsics,
    world_to_camera,
    width,
    height,
    znear=0.01,
    zfar=100,
    device="cuda",
    backgrounds=None,
):
    """
    Render image from explicit camera intrinsic and extrinsic matrices.
    
    Parameters:
        backgrounds: Background color tensor, shape is (3,), RGB format. If None, use transparent background
    """
    # Get Gaussian attributes for rendering, and ensure data type is correct
    means = gaussians.get_xyz.to(device)
    quats = gaussians.get_rotation.to(device)
    scales = gaussians.get_scaling.to(device)
    opacities = gaussians.get_opacity.to(device).reshape(-1)
    colors = gaussians.get_features

    means, quats, scales, opacities, colors = _ensure_float32(means, quats, scales, opacities, colors)
    
    # If background color is provided, ensure format is correct
    if backgrounds is not None:
        backgrounds = backgrounds.to(device).float()
    
    render_image, alphas, meta = rasterization(means, quats, scales, opacities, colors,
                                               world_to_camera, intrinsics, width, height,
                                               sh_degree=gaussians.max_sh_degree, near_plane=znear, far_plane=zfar,
                                               backgrounds=backgrounds)
    render_image = render_image[0].detach().cpu().numpy()
    render_image = (255 * np.clip(render_image, 0, 1)).astype(np.uint8)
    return render_image, alphas, meta

def render_gsplat_camera(gaussians, camera, width, height,
                         znear=0.01, zfar=100, device="cuda", backgrounds=None):
    """
    Render using gsplat with a dataset camera or VirtualCamera.
    
    Parameters:
        gaussians: Gaussian model
        camera: Camera-like object with R, T, FoVx, and FoVy
        width: Rendered image width
        height: Rendered image height
        znear: Near plane
        zfar: Far plane
        device: Calculation device
        backgrounds: Background color tensor, shape is (3,)
    
    Returns:
        render_image: Rendered image (H, W, 3) numpy array
        alphas: alpha channel (used to generate mask)
        meta: Meta information dictionary
    """
    # Camera.R is camera-to-world rotation; transpose it to get world-to-camera.
    R_w2c = torch.tensor(camera.R, dtype=torch.float32, device=device).T  # [3, 3]
    t_w2c = torch.tensor(camera.T, dtype=torch.float32, device=device)  # [3]

    world_to_camera = torch.eye(4, dtype=torch.float32, device=device)
    world_to_camera[:3, :3] = R_w2c
    world_to_camera[:3, 3] = t_w2c
    world_to_camera = world_to_camera.unsqueeze(0)  # [1, 4, 4]
    
    fx = width / (2.0 * np.tan(camera.FoVx / 2.0))
    fy = height / (2.0 * np.tan(camera.FoVy / 2.0))
    cx = width / 2.0
    cy = height / 2.0
    
    intrinsics = torch.tensor([
        [fx, 0., cx],
        [0., fy, cy],
        [0., 0., 1.]
    ], dtype=torch.float32, device=device).unsqueeze(0)  # [1, 3, 3]

    render_image, alphas, meta = _render_gsplat_from_matrices(
        gaussians, intrinsics, world_to_camera, width, height,
        znear=znear, zfar=zfar, device=device, backgrounds=backgrounds
    )
    
    return render_image, alphas, meta


def query_render_contributions(
    gaussians, camera_spec, mask, foreground_points=(), max_dimension=1024,
):
    """Integrate occlusion-aware Gaussian contributions under a trusted mask.

    Color derivatives yield sum(T * alpha), including each splat's footprint.
    Only synthetic colors require gradients; model/training gradients are never
    touched. A second channel gives equally weighted positive-point evidence.
    The bounded resolution avoids another full-resolution scene backward pass.
    Returns an [N, 2] tensor: mask contribution and positive-point contribution.
    """
    import cv2

    scale = min(1.0, max_dimension / max(camera_spec.width, camera_spec.height))
    width = max(1, round(camera_spec.width * scale))
    height = max(1, round(camera_spec.height * scale))
    foreground = cv2.resize(
        (np.asarray(mask) > 0).astype(np.uint8), (width, height),
        interpolation=cv2.INTER_NEAREST,
    )
    if not foreground.any():
        raise ValueError("The query mask is too small to estimate visible target support")
    point_mask = np.zeros((height, width), dtype=np.float32)
    radius = max(2, round(min(width, height) * 0.005))
    for x, y in foreground_points:
        patch = np.zeros_like(point_mask)
        center = (
            round(x * width / camera_spec.width),
            round(y * height / camera_spec.height),
        )
        cv2.circle(patch, center, radius, 1.0, -1)
        patch *= foreground
        if patch.sum() > 0:
            point_mask += patch / patch.sum()

    return _render_pixel_contributions(
        gaussians, camera_spec, np.stack([foreground, point_mask], axis=-1)
    )


def mask_render_evidence(gaussians, camera_spec, mask, max_dimension=1024):
    """Return mask and total visible T*alpha mass per Gaussian, in render pixels.

    Visibility is relative to the coarse model shown to SAM. This measures
    actual splat footprints, not just projected centers; near-zero mass is
    insufficient evidence for either a positive or a negative vote.
    """
    import cv2

    scale = min(1.0, max_dimension / max(camera_spec.width, camera_spec.height))
    width = max(1, round(camera_spec.width * scale))
    height = max(1, round(camera_spec.height * scale))
    foreground = cv2.resize(
        (np.asarray(mask) > 0).astype(np.float32), (width, height),
        interpolation=cv2.INTER_NEAREST,
    )
    return _render_pixel_contributions(
        gaussians, camera_spec,
        np.stack([foreground, np.ones_like(foreground)], axis=-1),
    )


FRUSTUM_CULL_MIN_GAUSSIANS = 65536
FRUSTUM_CULL_MAX_KEEP_RATIO = 0.45
_PREPARED_SCENE_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


class PreparedSceneArrays:
    """Precomputed detached float32 Gaussian arrays to avoid repeated activation overhead.

    Accessing ``model.get_scaling``, ``model.get_rotation``, and ``model.get_opacity``
    re-evaluates ``exp``/``normalize``/``sigmoid`` over all scene Gaussians on every call.
    Create one ``PreparedSceneArrays.from_model(model)`` outside per-view loops and pass it
    to rendering and occlusion helpers.
    """

    __slots__ = ("xyz", "rot", "scales", "scales_max", "opacity", "alive", "max_sh_degree")

    def __init__(
        self,
        xyz: torch.Tensor,
        rot: torch.Tensor,
        scales: torch.Tensor,
        scales_max: torch.Tensor,
        opacity: torch.Tensor,
        max_sh_degree: int = 0,
    ) -> None:
        self.xyz = xyz
        self.rot = rot
        self.scales = scales
        self.scales_max = scales_max
        self.opacity = opacity
        self.alive = opacity > 0.0
        self.max_sh_degree = max_sh_degree

    @property
    def get_xyz(self) -> torch.Tensor:
        return self.xyz

    @property
    def get_rotation(self) -> torch.Tensor:
        return self.rot

    @property
    def get_scaling(self) -> torch.Tensor:
        return self.scales

    @property
    def get_opacity(self) -> torch.Tensor:
        return self.opacity.unsqueeze(-1)

    @staticmethod
    def _cache_key(model):
        raw_xyz = getattr(model, "_xyz", None)
        raw_rot = getattr(model, "_rotation", None)
        raw_scl = getattr(model, "_scaling", None)
        raw_opa = getattr(model, "_opacity", None)
        if not (
            isinstance(raw_xyz, torch.Tensor)
            and isinstance(raw_rot, torch.Tensor)
            and isinstance(raw_scl, torch.Tensor)
            and isinstance(raw_opa, torch.Tensor)
        ):
            return None
        return (
            raw_xyz.data_ptr(),
            raw_xyz._version,
            raw_rot.data_ptr(),
            raw_rot._version,
            raw_scl.data_ptr(),
            raw_scl._version,
            raw_opa.data_ptr(),
            raw_opa._version,
            int(getattr(model, "max_sh_degree", 0)),
        )

    @classmethod
    def from_model(cls, model) -> "PreparedSceneArrays":
        if isinstance(model, cls):
            return model

        key = cls._cache_key(model)
        if key is not None:
            try:
                cached = _PREPARED_SCENE_CACHE.get(model)
                if cached is not None and cached[0] == key:
                    return cached[1]
            except TypeError:
                key = None

        def _det(tensor: torch.Tensor) -> torch.Tensor:
            out = tensor.detach().float()
            return out.clone() if torch.is_inference(out) else out

        with torch.no_grad():
            xyz = _det(model.get_xyz)
            rot = _det(model.get_rotation)
            scales = _det(model.get_scaling)
            scales_max = scales.max(dim=-1).values
            opacity = _det(model.get_opacity).reshape(-1)
        result = cls(
            xyz,
            rot,
            scales,
            scales_max,
            opacity,
            int(getattr(model, "max_sh_degree", 0)),
        )
        if key is not None:
            try:
                _PREPARED_SCENE_CACHE[model] = (key, result)
            except TypeError:
                pass
        return result

    def with_hidden_indices(self, hidden_indices) -> "PreparedSceneArrays":
        """Share geometry/scales/rotations while zeroing opacity on hidden rows."""
        opacity = self.opacity.clone()
        if len(hidden_indices) > 0:
            idx_t = torch.as_tensor(hidden_indices, dtype=torch.long, device=opacity.device)
            opacity[idx_t] = 0.0
        return PreparedSceneArrays(
            self.xyz,
            self.rot,
            self.scales,
            self.scales_max,
            opacity,
            self.max_sh_degree,
        )


@torch.no_grad()
def frustum_visible_mask(
    xyz: torch.Tensor,
    scales_max: torch.Tensor,
    w2c: torch.Tensor,
    K: torch.Tensor,
    width: int,
    height: int,
    znear: float,
    zfar: float,
    margin: float = 32.0,
) -> torch.Tensor:
    """Conservative 3D frustum test accounting for projected 3.5-sigma Gaussian extent."""
    R = w2c[:3, :3]
    t = w2c[:3, 3]
    p_cam = xyz @ R.T + t
    z = p_cam[:, 2]
    fx = float(K[0, 0].item())
    fy = float(K[1, 1].item())
    cx = float(K[0, 2].item())
    cy = float(K[1, 2].item())
    z_safe = z.clamp(min=1e-4)
    u = fx * (p_cam[:, 0] / z_safe) + cx
    v = fy * (p_cam[:, 1] / z_safe) + cy
    rad = (3.5 * scales_max * max(fx, fy) / z_safe).clamp(min=24.0, max=512.0) + margin
    return (
        (z > float(znear))
        & (z < float(zfar))
        & (u >= -rad)
        & (u <= float(width) + rad)
        & (v >= -rad)
        & (v <= float(height) + rad)
    )


def _render_pixel_contributions(
    gaussians,
    camera_spec,
    pixel_weights,
    *,
    prepared: PreparedSceneArrays | None = None,
):
    """Integrate fixed image channels without modifying any model gradients."""
    if prepared is None and isinstance(gaussians, PreparedSceneArrays):
        prepared = gaussians
    height, width, channels = pixel_weights.shape
    device = gaussians.get_xyz.device if prepared is None else prepared.xyz.device
    # Some callers run inference_mode; saved tensors for the color backward
    # must be normal tensors even when the model was loaded in that context.
    with torch.inference_mode(False), torch.enable_grad():
        def fixed(tensor):
            tensor = tensor.detach()
            return tensor.clone() if torch.is_inference(tensor) else tensor

        if prepared is not None:
            means = fixed(prepared.xyz)
            rot = fixed(prepared.rot)
            scales = fixed(prepared.scales)
            scales_max = fixed(prepared.scales_max)
            opacity = fixed(prepared.opacity)
            alive = prepared.alive
        else:
            means = fixed(gaussians.get_xyz).float()
            rot = fixed(gaussians.get_rotation).float()
            scales = fixed(gaussians.get_scaling).float()
            scales_max = scales.max(dim=-1).values
            opacity = fixed(gaussians.get_opacity).reshape(-1).float()
            alive = opacity > 0.0

        n_total = len(means)
        intrinsics = np.array(camera_spec.intrinsics, dtype=np.float32, copy=True)
        intrinsics[0] *= width / camera_spec.width
        intrinsics[1] *= height / camera_spec.height
        W = torch.as_tensor(camera_spec.world_to_camera, dtype=torch.float32, device=device)
        K = torch.as_tensor(intrinsics, dtype=torch.float32, device=device)

        if n_total > FRUSTUM_CULL_MIN_GAUSSIANS:
            vis_mask = alive & frustum_visible_mask(
                means, scales_max, W, K, width, height, camera_spec.znear, camera_spec.zfar
            )
            vis_idx = torch.nonzero(vis_mask, as_tuple=False).reshape(-1)
            if len(vis_idx) == 0:
                return torch.zeros((n_total, channels), dtype=torch.float32, device=device)
            if len(vis_idx) < int(n_total * FRUSTUM_CULL_MAX_KEEP_RATIO):
                colors = torch.zeros(
                    (len(vis_idx), channels), dtype=torch.float32, device=device, requires_grad=True
                )
                pixels, _, _ = rasterization(
                    means[vis_idx], rot[vis_idx], scales[vis_idx], opacity[vis_idx], colors,
                    W[None], K[None], width, height,
                    near_plane=camera_spec.znear, far_plane=camera_spec.zfar,
                    packed=True,
                )
                objective = (pixels[0] * torch.as_tensor(pixel_weights, dtype=colors.dtype, device=device)).sum()
                sub_contrib, = torch.autograd.grad(objective, colors)
                out = torch.zeros((n_total, channels), dtype=torch.float32, device=device)
                out[vis_idx] = sub_contrib.detach().clamp_min_(0)
                return out

        colors = torch.zeros((n_total, channels), dtype=torch.float32, device=device, requires_grad=True)
        pixels, _, _ = rasterization(
            means, rot, scales, opacity, colors,
            W[None], K[None], width, height,
            near_plane=camera_spec.znear, far_plane=camera_spec.zfar,
            packed=True,
        )
        objective = (pixels[0] * torch.as_tensor(pixel_weights, dtype=colors.dtype, device=device)).sum()
        contributions, = torch.autograd.grad(objective, colors)
    return contributions.detach().clamp_min_(0)


def build_virtual_camera(intrinsics, world_to_camera, image_width, image_height, znear, zfar, custom_id=None, device="cuda"):
    """
    Build a VirtualCamera from camera intrinsic and world-to-camera matrices.
    """
    # Ensure tensor format and correct device
    if isinstance(world_to_camera, np.ndarray):
        world_to_camera = torch.from_numpy(world_to_camera).float().to(device)
    if isinstance(intrinsics, np.ndarray):
        intrinsics = torch.from_numpy(intrinsics).float().to(device)

    world_to_camera = world_to_camera.to(device)
    intrinsics = intrinsics.to(device)

    # Handle batch dimension
    if world_to_camera.dim() == 3 and world_to_camera.shape[0] == 1:
        world_to_camera = world_to_camera.squeeze(0)
    if intrinsics.dim() == 3 and intrinsics.shape[0] == 1:
        intrinsics = intrinsics.squeeze(0)

    # Extract rotation matrix R and translation vector T from extrinsic matrix
    # In the original Camera class, the R passed in through getWorld2View is the rotation matrix from camera to world, so it needs to be transposed
    R = world_to_camera[:3, :3].detach().cpu().numpy().T
    T = world_to_camera[:3, 3].detach().cpu().numpy()

    # Extract focal length from intrinsic matrix
    fx = intrinsics[0, 0]
    fy = intrinsics[1, 1]

    # Calculate field of view angle based on focal length and image size, FoV = 2 * arctan(image_size / (2 * focal_length))
    FoVx = float(2.0 * torch.atan(torch.tensor(float(image_width)) / (2.0 * fx)).detach().cpu())
    FoVy = float(2.0 * torch.atan(torch.tensor(float(image_height)) / (2.0 * fy)).detach().cpu())
    return VirtualCamera(
        custom_id=custom_id,
        R=R, T=T, FoVx=FoVx, FoVy=FoVy,
        image_width=image_width, image_height=image_height,
        znear=znear, zfar=zfar,data_device=device
    )

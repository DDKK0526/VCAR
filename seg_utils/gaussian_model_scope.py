"""Own one inference-only Gaussian model for a bounded pipeline stage.

Use ``with GaussianModelScope(sh_degree, path) as scope`` and pass scope.model
to rendering and voting helpers. Borrowers must not retain models or parameter
views beyond the scope. Exit invalidates the owned model, including on failure;
there is no process-wide cache and no CPU offload or automatic retry policy.

Viewer 原模型使用 BorrowedGaussianModel 传递：只绑定来源，不转移所有权，
不要把借用模型放入 GaussianModelScope，也不要保存到长期会话状态。
"""

from dataclasses import dataclass
from pathlib import Path

import torch

from gaussiansplatting.scene.gaussian_model import GaussianModel


@dataclass(frozen=True)
class BorrowedGaussianModel:
    """原模型的只读借用及文件身份；不拥有参数，也不负责释放。

    Viewer 在持有渲染锁时签发，调用方仅在该锁的作用域内使用。
    不得存入 Session、规划快照或后处理状态。
    """

    model: GaussianModel
    path: Path
    fingerprint: tuple[int, int]

    def require_match(self, path, sh_degree, device):
        source = Path(path).resolve()
        stat = source.stat()
        if source != self.path or (stat.st_size, stat.st_mtime_ns) != self.fingerprint:
            raise ValueError("Borrowed Gaussian model no longer matches the source PLY")
        if self.model.max_sh_degree != sh_degree or self.model.get_xyz.device != device:
            raise ValueError("Borrowed Gaussian model has a different SH degree or device")


class GaussianModelScope:
    def __init__(self, sh_degree: int, path: str | Path):
        self.sh_degree = sh_degree
        self.path = Path(path)
        self._model: GaussianModel | None = None

    @property
    def model(self) -> GaussianModel:
        if self._model is None:
            raise RuntimeError("Gaussian model scope is not active")
        return self._model

    def __enter__(self):
        if self._model is not None:
            raise RuntimeError("Gaussian model scope is already active")
        self._model = GaussianModel(self.sh_degree)
        try:
            self._model.load_ply(str(self.path))
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self) -> None:
        if self._model is None:
            return
        # A borrower (or an exception traceback) may still reference the model
        # object. Invalidate its owned buffers rather than just our reference.
        # This scope never owns trained models, optimizers, or renderer caches.
        for name in ("_xyz", "_features_dc", "_features_rest", "_opacity",
                     "_scaling", "_rotation"):
            setattr(self._model, name, torch.empty(0))
        self._model = None
        torch.cuda.empty_cache()

"""管理一次分割的输出目录，规划与执行共用同一个 arbitrary 目录。

首次规划调用 create_run；执行前绑定确认快照并标记 running，结束后记录状态。
已执行或失败的目录不复用，重试必须新建目录，避免覆盖已有实验数据。
本模块只管理磁盘记录，不触发渲染、模型加载或分割。
"""

from datetime import datetime
import json
from pathlib import Path
import re


MANIFEST = "experiment.json"


def create_run(output_root, object_name):
    name = re.sub(r"[^\w.-]+", "-", object_name).strip(".-") or "object"
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S-%f")
    directory = Path(output_root) / f"{name}-arbitrary-{timestamp}"
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "planning").mkdir()
    write_run_state(directory, "planning")
    return directory


def read_run_state(directory):
    return json.loads((Path(directory) / MANIFEST).read_text(encoding="utf-8"))


def write_run_state(directory, status, *, preview=None, error=None):
    directory = Path(directory)
    path = directory / MANIFEST
    record = read_run_state(directory) if path.exists() else {"version": 1}
    record["status"] = status
    record["updated_at"] = datetime.now().astimezone().isoformat()
    if preview is not None:
        record["selected_preview"] = str(Path(preview).resolve().relative_to(directory.resolve()))
    record["error"] = str(error) if error is not None else None
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def validate_execution_directory(directory, preview=None):
    """只允许空目录，或绑定当前预览且尚无执行产物的实验目录。"""
    directory = Path(directory)
    if not directory.exists() or not any(directory.iterdir()):
        return
    allowed = {"planning", MANIFEST}
    entries = list(directory.iterdir())
    if preview is not None and all(p.name in allowed and not p.is_symlink() for p in entries):
        try:
            record = read_run_state(directory)
            snapshot = Path(preview.snapshot_path).resolve()
            snapshot.relative_to((directory / "planning").resolve())
            Path(preview.directory).resolve().relative_to((directory / "planning").resolve())
            selected = (directory / record["selected_preview"]).resolve()
            if (record.get("version") == 1 and record.get("status") == "running"
                    and selected == snapshot and snapshot.is_file()):
                return
        except (OSError, ValueError, KeyError):
            pass
    raise FileExistsError(f"Output contains existing results or unconfirmed planning data: {directory}")

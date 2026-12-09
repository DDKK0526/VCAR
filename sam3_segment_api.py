"""Serve SAM video segmentation with repository-local code and assets.

Run ``python sam3_segment_api.py`` from the VCAR environment. Package and
vocabulary paths are resolved from this file, without requiring PYTHONPATH.
Predictors remain lazy and are cached after their first successful request.
"""

import os
import gc
import sys
import uvicorn
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from typing import List, Optional, Dict
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Put the actual Python package ahead of the outer SAM checkout directory.
# Otherwise an editable install can expose sam3 as a namespace with __file__=None.
PROJECT_ROOT = Path(__file__).resolve().parent
SAM3_ROOT = PROJECT_ROOT / "sam3"
if str(SAM3_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM3_ROOT))

# SAM3 builders
from sam3.model_builder import (
    build_sam3_video_predictor,
    build_sam3_video_model,
)

# ====================Device Settings ====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

# ==================== Lazy Loading ====================
VIDEO_CKPT_PATH = str(
    SAM3_ROOT / "weights" / "sam3.pt"
)

BPE_PATH = str(SAM3_ROOT / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz")

_video_predictor = None  # Global cache: text prompt predictor
_tracker_predictor = None  # Global cache: point/box predictor

def get_video_predictor():
    """Return (or create) a video_predictor with text prompt support"""
    global _video_predictor
    if _video_predictor is None:
        _video_predictor = build_sam3_video_predictor(
            checkpoint_path=VIDEO_CKPT_PATH,
            bpe_path=BPE_PATH,
        )
    return _video_predictor

def get_tracker_predictor():
    """Return (or create) a tracker_predictor with point/box prompt support"""
    global _tracker_predictor
    if _tracker_predictor is None:
        sam3_model = build_sam3_video_model(
            checkpoint_path=VIDEO_CKPT_PATH,
            bpe_path=BPE_PATH,
            device=device,
        )
        _tracker_predictor = sam3_model.tracker
        _tracker_predictor.backbone = sam3_model.detector.backbone
    return _tracker_predictor


# ==================== Data Models ====================
class Point(BaseModel):
    x: float = Field(..., description="X coordinate")
    y: float = Field(..., description="Y coordinate")
    label: int = Field(..., description="Label: 1=foreground, 0=background")

class BoundingBox(BaseModel):
    x1: float = Field(..., description="Top-left X coordinate")
    y1: float = Field(..., description="Top-left Y coordinate")
    x2: float = Field(..., description="Bottom-right X coordinate")
    y2: float = Field(..., description="Bottom-right Y coordinate")

class ObjectAnnotation(BaseModel):
    object_name: str = Field(..., description="Object name")
    frame_idx: int = Field(..., description="Frame index of the annotation")
    points: Optional[List[Point]] = Field(None, description="Point annotation list")
    box: Optional[BoundingBox] = Field(None, description="Bounding box")
    text: Optional[str] = Field(None, description="Text prompt")

class SegmentRequest(BaseModel):
    frame_folder: str
    annotations: List[ObjectAnnotation]
    output_dir: Optional[str] = None
    background_color: Optional[List[int]] = Field([0, 0, 0])
    save_segframes: bool = Field(
        True,
        description="Whether to composite and save colored segframe overlays alongside masks",
    )


class FrameQuality(BaseModel):
    frame_idx: int
    predicted_iou: Optional[float] = None
    effective_iou: Optional[float] = None
    object_probability: Optional[float] = None


class SegmentResponse(BaseModel):
    success: bool
    message: str
    frame_count: int
    objects: List[str]
    result_paths: Dict[str, Dict[str, str]]
    frame_quality: Dict[str, List[FrameQuality]] = Field(default_factory=dict)


# ==================== FastAPI Application ====================
app = FastAPI(
    title="SAM 3 Video Segmentation API",
    description="SAM 3 Video Segmentation API - Supports text, point, and box annotations",
    docs_url="/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "name": "SAM 3 Video Segmentation API",
        "status": "running",
        "device": str(device),
        "docs": "/docs",
        "api_version": 2,
        "capabilities": ["frame_quality.predicted_iou"],
    }


# ==================== Process Functions ====================

def _score_values(value, count: int, sigmoid: bool = False) -> List[Optional[float]]:
    """Convert a SAM score tensor/array into one scalar per object."""
    if value is None:
        return [None] * count
    values = torch.as_tensor(value).detach().float().reshape(-1)
    if sigmoid:
        values = torch.sigmoid(values)
    if values.numel() == 1 and count > 1:
        values = values.repeat(count)
    if values.numel() < count:
        raise ValueError(
            f"SAM returned {values.numel()} scores for {count} objects"
        )
    return [float(item) for item in values[:count].cpu()]


def _frame_quality(
    obj_ids,
    predicted_iou=None,
    effective_iou=None,
    object_probability=None,
    probability_is_logit: bool = False,
) -> Dict[int, Dict[str, Optional[float]]]:
    object_ids = [int(item) for item in obj_ids]
    predicted = _score_values(predicted_iou, len(object_ids))
    effective = _score_values(effective_iou, len(object_ids))
    probabilities = _score_values(
        object_probability,
        len(object_ids),
        sigmoid=probability_is_logit,
    )
    return {
        object_id: {
            "predicted_iou": predicted[index],
            "effective_iou": effective[index],
            "object_probability": probabilities[index],
        }
        for index, object_id in enumerate(object_ids)
    }

def process_text_prompts(request: SegmentRequest, frame_names: List[str], annotation_to_obj_ids: Dict):
    """Process text annotations"""
    vp = get_video_predictor()

    # 1) Start session
    session_id = vp.handle_request(
        request={
            "type": "start_session",
            "resource_path": request.frame_folder,
        }
    )["session_id"]

    # 2) Add text prompt
    for idx, ann in enumerate(request.annotations):
        if ann.text:
            resp = vp.handle_request(
                request={
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": ann.frame_idx,
                    "text": ann.text,
                }
            )
            annotation_to_obj_ids[idx] = resp["outputs"]["out_obj_ids"].tolist()

    # 3) Propagate
    video_segments: Dict[int, Dict] = {}
    for resp in vp.handle_stream_request(
        request={"type": "propagate_in_video", "session_id": session_id}
    ):
        fidx = resp["frame_index"]
        out = resp["outputs"]

        masks = out["out_binary_masks"]
        if masks.ndim == 3:
            masks = np.array([m.squeeze() for m in masks])

        video_segments[fidx] = {
            "obj_ids": out["out_obj_ids"],
            "masks": masks,
            "boxes": out["out_boxes_xywh"],
            "scores": out["out_probs"],
            "quality": _frame_quality(
                out["out_obj_ids"],
                object_probability=out["out_probs"],
            ),
        }

    # 4) Close session and clean up GPU memory
    vp.handle_request(
        request={"type": "close_session", "session_id": session_id}
    )
    return video_segments


def process_visual_prompts(
    request: SegmentRequest,
    frame_names: List[str],
    img_w: int,
    img_h: int,
    annotation_to_obj_ids: Dict,
):
    """Process point/box annotations"""
    tp = get_tracker_predictor()
    infer_state = tp.init_state(video_path=request.frame_folder)

    next_obj_id = 1
    for idx, ann in enumerate(request.annotations):
        obj_id = next_obj_id
        next_obj_id += 1

        # Points
        points_rel = None
        labels_tensor = None
        if ann.points:
            pts = np.array([[p.x / img_w, p.y / img_h] for p in ann.points], dtype=np.float32)
            points_rel = torch.tensor(pts)
            labels_tensor = torch.tensor([p.label for p in ann.points], dtype=torch.int32)

        # Box
        box_rel = None
        if ann.box:
            box_rel = np.array(
                [[
                    ann.box.x1 / img_w,
                    ann.box.y1 / img_h,
                    ann.box.x2 / img_w,
                    ann.box.y2 / img_h,
                ]],
                dtype=np.float32,
            )

        # Call the appropriate function based on the provided prompt type
        tp.add_new_points_or_box(
            inference_state=infer_state,
            frame_idx=ann.frame_idx,
            obj_id=obj_id,
            points=points_rel,
            labels=labels_tensor,
            box=box_rel,
        )

        annotation_to_obj_ids[idx] = [obj_id]

    # Propagate
    video_segments: Dict[int, Dict] = {}
    for fidx, obj_ids, _, res_masks, object_scores in tp.propagate_in_video(
        infer_state,
        start_frame_idx=0,
        max_frame_num_to_track=len(frame_names),
        reverse=False,
        propagate_preflight=True,
    ):
        masks = [(m > 0).cpu().numpy().squeeze() for m in res_masks]
        storage_key = (
            "cond_frame_outputs"
            if fidx in infer_state["output_dict"]["cond_frame_outputs"]
            else "non_cond_frame_outputs"
        )
        frame_output = infer_state["output_dict"][storage_key][fidx]
        video_segments[fidx] = {
            "obj_ids": np.array(obj_ids),
            "masks": np.array(masks),
            "boxes": None,
            "scores": None,
            "quality": _frame_quality(
                obj_ids,
                predicted_iou=frame_output.get("iou_score"),
                effective_iou=frame_output.get("eff_iou_score"),
                object_probability=object_scores,
                probability_is_logit=True,
            ),
        }

    # Clear state and GPU memory
    tp.clear_all_points_in_video(infer_state)
    del infer_state
    return video_segments


# ==================== Main Interface ====================
@app.post("/segment", response_model=SegmentResponse)
async def segment_video(request: SegmentRequest):
    # ---------- Basic Validation ----------
    assert os.path.exists(request.frame_folder), f"Video frame folder does not exist: {request.frame_folder}"
    assert request.annotations, "At least one object needs to be annotated"

    frame_names = sorted(
        [f for f in os.listdir(request.frame_folder) if f.lower().endswith((".jpg", ".png", ".jpeg"))],
        key=lambda p: int(os.path.splitext(p)[0]) if os.path.splitext(p)[0].isdigit() else p,
    )   
    assert frame_names, "No frame images found"

    img_w, img_h = Image.open(os.path.join(request.frame_folder, frame_names[0])).size

    has_text = any(a.text for a in request.annotations)
    has_visual = any(a.points or a.box for a in request.annotations)

    ann2obj: Dict[int, List[int]] = {}

    if has_text and not has_visual:
        video_segments = process_text_prompts(request, frame_names, ann2obj)
    elif has_visual and not has_text:
        video_segments = process_visual_prompts(request, frame_names, img_w, img_h, ann2obj)
    else:
        raise NotImplementedError("Currently not supported to mix text and visual prompts in the same request, please call separately")

    # ---------- Save results ----------
    out_dir = request.output_dir or os.path.dirname(os.path.abspath(request.frame_folder))
    bg_color = request.background_color or [0, 0, 0]
    assert len(bg_color) == 3 and all(0 <= c <= 255 for c in bg_color)

    result_paths = save_segmentation_results(
        frame_folder=request.frame_folder,
        frame_names=frame_names,
        video_segments=video_segments,
        output_dir=out_dir,
        annotations=request.annotations,
        annotation_to_obj_ids=ann2obj,
        background_color=bg_color,
        save_segframes=request.save_segframes,
    )
    frame_quality = collect_frame_quality(
        video_segments,
        request.annotations,
        ann2obj,
    )

    del video_segments
    torch.cuda.empty_cache()

    return SegmentResponse(
        success=True,
        message="Segmentation completed",
        frame_count=len(frame_names),
        objects=list(result_paths.keys()),
        result_paths=result_paths,
        frame_quality=frame_quality,
    )


# ==================== Helper Functions ====================

def collect_frame_quality(
    video_segments: Dict[int, Dict],
    annotations: List[ObjectAnnotation],
    annotation_to_obj_ids: Dict[int, List[int]],
) -> Dict[str, List[Dict[str, Optional[float]]]]:
    """Return per-object SAM scores without relying on object list position."""
    result: Dict[str, List[Dict[str, Optional[float]]]] = {}
    for annotation_index, annotation in enumerate(annotations):
        object_ids = annotation_to_obj_ids.get(annotation_index, [])
        if len(object_ids) != 1:
            continue
        object_id = int(object_ids[0])
        records = []
        for frame_idx in sorted(video_segments):
            metrics = video_segments[frame_idx].get("quality", {}).get(object_id)
            if metrics is None:
                continue
            records.append({"frame_idx": int(frame_idx), **metrics})
        result[annotation.object_name] = records
    return result

def save_segmentation_results(
    frame_folder: str,
    frame_names: List[str],
    video_segments: Dict[int, Dict],
    output_dir: str,
    annotations: List[ObjectAnnotation],
    annotation_to_obj_ids: Dict[int, List[int]],
    background_color: List[int],
    save_segframes: bool = True,
) -> Dict[str, Dict[str, str]]:
    """Save segmentation results to disk, return path indices"""
    res: Dict[str, Dict[str, str]] = {}

    for ann_idx, ann in enumerate(annotations):
        obj_ids = annotation_to_obj_ids.get(ann_idx, [])
        if not obj_ids:
            continue

        # Text prompt may produce multiple instances, so we limit it to one for segmentation
        assert len(obj_ids) == 1, "Text prompt should produce only one instance for segmentation"
        name = ann.object_name
        save_single_object(
            name,
            obj_ids[0],
            frame_folder,
            frame_names,
            video_segments,
            output_dir,
            background_color,
            res,
            save_segframes=save_segframes,
        )
    return res


def save_single_object(
    obj_name: str,
    obj_id: int,
    frame_folder: str,
    frame_names: List[str],
    video_segments: Dict[int, Dict],
    output_dir: str,
    background_color: List[int],
    res_dict: Dict,
    save_segframes: bool = True,
):
    obj_dir = os.path.join(output_dir, obj_name)
    mask_dir = os.path.join(obj_dir, f"{obj_name}_mask")
    seg_dir = os.path.join(obj_dir, f"{obj_name}_segframe")
    os.makedirs(mask_dir, exist_ok=True)
    if save_segframes:
        os.makedirs(seg_dir, exist_ok=True)

    bg_bgr = np.array([background_color[2], background_color[1], background_color[0]], dtype=np.uint8)
    for idx, fname in tqdm(list(enumerate(frame_names)), desc=f"Saving {obj_name}"):
        if idx not in video_segments:
            continue
        data = video_segments[idx]
        if obj_id not in data["obj_ids"]:
            continue
        loc = list(data["obj_ids"]).index(obj_id)
        mask = data["masks"][loc]
        stem = os.path.splitext(fname)[0]

        # Save binary mask with fast OpenCV encoder
        cv2.imwrite(
            os.path.join(mask_dir, f"{stem}.jpg"),
            (mask.astype(np.uint8) * 255),
        )

        # Composite RGB segframe only when requested (e.g. legacy Gradio viewer)
        if save_segframes:
            frame_bgr = cv2.imread(os.path.join(frame_folder, fname), cv2.IMREAD_COLOR)
            if frame_bgr is not None:
                frame_bgr[~mask] = bg_bgr
                cv2.imwrite(os.path.join(seg_dir, f"{stem}.jpg"), frame_bgr)

    res_dict[obj_name] = {
        "object_folder": obj_dir,
        "mask_folder": mask_dir,
        "segframe_folder": seg_dir,
    }


# ==================== Start Script ====================
if __name__ == "__main__":

    print("=" * 60)
    print("SAM 3 Video Segmentation API")
    print("=" * 60)
    print(f"Device: {device}")
    print("=" * 60)
    print("Start service: http://localhost:8000/docs")
    print("=" * 60)

    uvicorn.run(
        # Avoid reimporting the same-named legacy script in the SAM checkout.
        app,
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
        workers=1,
    )

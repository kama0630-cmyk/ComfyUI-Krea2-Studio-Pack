"""Shared face / portrait crop helpers."""

from __future__ import annotations

import logging
import os

import torch
import torch.nn.functional as F

import comfy.utils
import folder_paths

LOGGER = logging.getLogger("Krea2StudioPack")

_MP_DET = None
_MP_MODE = None  # "solutions" | "tasks"
_MP_FAILED = False
_CV_CASCADE = None
_YOLO_DET = None
_YOLO_FAILED = False

_MP_MODEL_URLS = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite",
    "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
)


REGION_BOX = {
    "full": (0.00, 0.00, 1.00, 1.00),
    "portrait": (0.18, 0.00, 0.82, 0.40),
    "face": (0.30, 0.00, 0.70, 0.24),
}


def _as_uint8_rgb(image: torch.Tensor):
    rgb = image[0, :, :, :3].detach().float().clamp(0, 1)
    return (rgb * 255.0).round().to(torch.uint8).cpu().numpy()


def _pad_rel(x0, y0, x1, y1, left=0.18, top=0.38, right=0.18, bottom=0.22):
    bw, bh = max(x1 - x0, 1e-4), max(y1 - y0, 1e-4)
    return (
        max(0.0, x0 - left * bw),
        max(0.0, y0 - top * bh),
        min(1.0, x1 + right * bw),
        min(1.0, y1 + bottom * bh),
    )


def _resolve_yolo_face_model() -> str | None:
    """Resolve face_yolov8m.pt using ComfyUI standard folder_paths without hardcoded OS paths."""
    try:
        hit = folder_paths.get_full_path("ultralytics_bbox", "face_yolov8m.pt")
        if hit and os.path.isfile(hit):
            return hit
    except Exception:
        pass
    try:
        hit = folder_paths.get_full_path("ultralytics", "bbox/face_yolov8m.pt")
        if hit and os.path.isfile(hit):
            return hit
    except Exception:
        pass
    models_dir = getattr(folder_paths, "models_dir", "")
    if models_dir:
        for rel in (
            os.path.join("ultralytics", "bbox", "face_yolov8m.pt"),
            os.path.join("ultralytics", "face_yolov8m.pt"),
        ):
            cand = os.path.join(models_dir, rel)
            if os.path.isfile(cand):
                return cand
    return None


def _mp_model_path() -> str | None:
    from pathlib import Path
    dest_dir = Path(__file__).resolve().parent / "models"
    dest_dir.mkdir(exist_ok=True)
    for url in _MP_MODEL_URLS:
        dest = dest_dir / url.rsplit("/", 1)[-1]
        if dest.is_file() and dest.stat().st_size > 1000:
            return str(dest)
        try:
            import urllib.request
            LOGGER.info("Krea2 downloading MediaPipe face model -> %s", dest)
            urllib.request.urlretrieve(url, dest)
            if dest.is_file() and dest.stat().st_size > 1000:
                return str(dest)
        except Exception as exc:
            LOGGER.warning("Krea2 MediaPipe model download failed: %s", exc)
    return None


def _init_mediapipe():
    global _MP_DET, _MP_MODE, _MP_FAILED
    if _MP_DET is not None or _MP_FAILED:
        return
    try:
        import mediapipe as mp
    except Exception as exc:
        LOGGER.warning("mediapipe import failed: %s", exc)
        _MP_FAILED = True
        return

    if hasattr(mp, "solutions"):
        try:
            _MP_DET = mp.solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=0.35
            )
            _MP_MODE = "solutions"
            LOGGER.info("Krea2 face detect: MediaPipe solutions API")
            return
        except Exception as exc:
            LOGGER.warning("MediaPipe solutions init failed: %s", exc)

    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        model = _mp_model_path()
        if not model:
            raise RuntimeError("no blaze_face tflite on disk")
        opts = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model),
            min_detection_confidence=0.35,
        )
        _MP_DET = vision.FaceDetector.create_from_options(opts)
        _MP_MODE = "tasks"
        LOGGER.info("Krea2 face detect: MediaPipe tasks API (%s)", model)
        return
    except Exception as exc:
        LOGGER.warning("MediaPipe tasks init failed: %s", exc)
        _MP_FAILED = True


def _mediapipe_box(image: torch.Tensor):
    _init_mediapipe()
    if _MP_DET is None:
        return None
    img = _as_uint8_rgb(image)
    h, w = img.shape[0], img.shape[1]
    try:
        if _MP_MODE == "solutions":
            res = _MP_DET.process(img)
            if res is None or not res.detections:
                return None
            best = max(
                res.detections,
                key=lambda d: d.location_data.relative_bounding_box.width
                * d.location_data.relative_bounding_box.height,
            )
            bb = best.location_data.relative_bounding_box
            x0, y0 = float(bb.xmin), float(bb.ymin)
            return _pad_rel(x0, y0, x0 + float(bb.width), y0 + float(bb.height))

        import mediapipe as mp
        import numpy as np
        arr = np.ascontiguousarray(img)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
        res = _MP_DET.detect(mp_img)
        if res is None or not res.detections:
            return None
        best = max(
            res.detections,
            key=lambda d: d.bounding_box.width * d.bounding_box.height,
        )
        bb = best.bounding_box
        return _pad_rel(
            bb.origin_x / w,
            bb.origin_y / h,
            (bb.origin_x + bb.width) / w,
            (bb.origin_y + bb.height) / h,
        )
    except Exception as exc:
        LOGGER.warning("MediaPipe detect failed: %s", exc)
        return None


def _opencv_box(image: torch.Tensor):
    global _CV_CASCADE
    try:
        import cv2
        if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
            _CV_CASCADE = False
            return None
        if _CV_CASCADE is None:
            path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            _CV_CASCADE = cv2.CascadeClassifier(path)
            if _CV_CASCADE.empty():
                _CV_CASCADE = False
                return None
        if _CV_CASCADE is False:
            return None
        img = _as_uint8_rgb(image)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape[:2]
        faces = _CV_CASCADE.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(32, 32))
        if faces is None or len(faces) == 0:
            return None
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        return _pad_rel(x / w, y / h, (x + fw) / w, (y + fh) / h)
    except Exception:
        _CV_CASCADE = False
        return None


def _init_yolo():
    global _YOLO_DET, _YOLO_FAILED
    if _YOLO_DET is not None or _YOLO_FAILED:
        return
    try:
        model_path = _resolve_yolo_face_model()
        if not model_path:
            LOGGER.info("Krea2 face detect: face_yolov8m.pt not found in models/ultralytics/bbox; falling back to MediaPipe.")
            _YOLO_FAILED = True
            return
        from ultralytics import YOLO
        _YOLO_DET = YOLO(model_path)
        LOGGER.info("Krea2 face detect: YOLOv8m loaded (%s)", model_path)
    except Exception as exc:
        LOGGER.warning("YOLOv8 face detect init failed (%s); falling back to MediaPipe.", exc)
        _YOLO_FAILED = True


def _yolov8_boxes(image: torch.Tensor):
    _init_yolo()
    if _YOLO_DET is None:
        return []
    try:
        from PIL import Image
        img_np = _as_uint8_rgb(image)
        h, w = img_np.shape[0], img_np.shape[1]
        pil_im = Image.fromarray(img_np)
        res = _YOLO_DET.predict(pil_im, conf=0.25, verbose=False)
        if not res or len(res[0].boxes) == 0:
            return []
        boxes = []
        for b in res[0].boxes:
            x0, y0, x1, y1 = b.xyxy[0].tolist()
            boxes.append((
                max(0.0, float(x0) / w),
                max(0.0, float(y0) / h),
                min(1.0, float(x1) / w),
                min(1.0, float(y1) / h),
            ))
        return boxes
    except Exception as exc:
        LOGGER.warning("YOLOv8 predict failed: %s", exc)
        return []


def _yolov8_box(image: torch.Tensor):
    boxes = _yolov8_boxes(image)
    if not boxes:
        return None
    x0, y0, x1, y1 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return _pad_rel(x0, y0, x1, y1, left=0.22, top=0.40, right=0.22, bottom=0.20)


def detect_face_boxes(image: torch.Tensor):
    """Every YOLOv8 / MediaPipe / OpenCV face, unpadded, relative coords."""
    boxes = _yolov8_boxes(image)
    if boxes:
        return boxes
    _init_mediapipe()
    boxes = []
    img = _as_uint8_rgb(image)
    h, w = img.shape[0], img.shape[1]
    try:
        if _MP_DET is not None and _MP_MODE == "solutions":
            res = _MP_DET.process(img)
            for det in (res.detections or []) if res else []:
                bb = det.location_data.relative_bounding_box
                boxes.append((
                    float(bb.xmin), float(bb.ymin),
                    float(bb.xmin + bb.width), float(bb.ymin + bb.height),
                ))
        elif _MP_DET is not None:
            import mediapipe as mp
            import numpy as np
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img))
            res = _MP_DET.detect(mp_img)
            for det in (res.detections or []) if res else []:
                bb = det.bounding_box
                boxes.append((
                    bb.origin_x / w, bb.origin_y / h,
                    (bb.origin_x + bb.width) / w,
                    (bb.origin_y + bb.height) / h,
                ))
    except Exception:
        pass
    if not boxes:
        one = _opencv_box(image)
        if one is not None:
            boxes.append(one)
    return boxes


def blank_detected_faces(image: torch.Tensor) -> torch.Tensor:
    """White out faces on a style ref so they are not copied as extra people."""
    boxes = detect_face_boxes(image)
    if not boxes:
        return image
    out = image.clone()
    _, h, w, _ = out.shape
    for x0, y0, x1, y1 in boxes:
        xa, xb = int(max(0, x0 * w - 0.04 * w)), int(min(w, x1 * w + 0.04 * w))
        ya, yb = int(max(0, y0 * h - 0.04 * h)), int(min(h, y1 * h + 0.04 * h))
        out[:, ya:yb, xa:xb] = 0.85
    return out


def detect_face_box(image: torch.Tensor):
    """Real detector first (YOLOv8, MediaPipe, then OpenCV), heuristic last."""
    box = _yolov8_box(image)
    if box is not None:
        return box
    box = _mediapipe_box(image)
    if box is not None:
        return box
    box = _opencv_box(image)
    if box is not None:
        return box
    LOGGER.debug("Krea2 face detect: no YOLOv8/MediaPipe/OpenCV hit, using color heuristic")
    return None


def mask_to_box(mask: torch.Tensor, pad: float = 0.05, head_frac: float = 0.38):
    if mask.dim() == 3:
        m = mask[0]
    elif mask.dim() == 4:
        m = mask[0, 0] if mask.shape[1] == 1 else mask[0].mean(0)
    else:
        m = mask
    on = m > 0.5
    if not bool(on.any()):
        return REGION_BOX["face"]
    rows = torch.where(on.any(dim=1))[0]
    cols = torch.where(on.any(dim=0))[0]
    h, w = on.shape[-2], on.shape[-1]
    y0 = max(0.0, rows[0].item() / h - pad)
    y1 = min(1.0, (rows[-1].item() + 1) / h + pad)
    x0 = max(0.0, cols[0].item() / w - pad)
    x1 = min(1.0, (cols[-1].item() + 1) / w + pad)
    y1 = min(y1, y0 + max(0.18, head_frac * (y1 - y0)))
    return (x0, y0, x1, y1)


def guess_face_box(image: torch.Tensor):
    """Head box. YOLOv8 / MediaPipe / OpenCV first; color heuristic last."""
    hit = detect_face_box(image)
    if hit is not None:
        return hit
    rgb = image[0, :, :, :3].float()
    h, w, _ = rgb.shape
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    warm = (r > 0.22) & (g > 0.10) & (b > 0.06) & (r + 0.02 >= g)
    skin = warm & (r >= b) & ((r - g) > 0.02)
    peach = (r > 0.45) & (g > 0.28) & (b > 0.12) & (r > b) & ((r - b) > 0.08)
    skin = skin | peach

    coverage = float(skin.float().mean().item())
    tall = (h / max(w, 1)) >= 1.15
    if coverage > 0.22:
        return (0.02, 0.02, 0.98, 0.98)

    upper = skin.clone()
    upper[int(h * 0.65):] = False
    if not bool(upper.any()):
        return REGION_BOX["face"]

    rows = torch.where(upper.any(dim=1))[0]
    cols = torch.where(upper.any(dim=0))[0]
    y0s, y1s = int(rows[0].item()), int(rows[-1].item()) + 1
    x0s, x1s = int(cols[0].item()), int(cols[-1].item()) + 1
    bw, bh = x1s - x0s, y1s - y0s
    if (not tall) and (bh > 0.38 * h or bw > 0.45 * w):
        pad = 0.08
        return (
            max(0.0, x0s / w - pad),
            max(0.0, y0s / h - pad),
            min(1.0, x1s / w + pad),
            min(1.0, y1s / h + pad + 0.06),
        )

    head_band_end = min(h, y0s + int(0.22 * h))
    band = upper[y0s:head_band_end]
    band_cols = torch.where(band.any(dim=0))[0] if bool(band.any()) else cols
    cx = int((int(band_cols[0].item()) + int(band_cols[-1].item())) * 0.5)
    cy = y0s + int(0.09 * h)
    if tall:
        side = int(min(max(0.18 * h, min(bw, w) * 0.85), 0.28 * h, 0.55 * w))
    else:
        side = int(min(max(bw * 1.15, bh * 1.25, 0.42 * min(h, w)), 0.82 * min(h, w)))
    x0 = cx - side // 2
    x1 = x0 + side
    y0 = cy - int(side * 0.45)
    y1 = y0 + side
    if x0 < 0:
        x1 -= x0
        x0 = 0
    if y0 < 0:
        y1 -= y0
        y0 = 0
    if x1 > w:
        x0 -= x1 - w
        x1 = w
    if y1 > h:
        y0 -= y1 - h
        y1 = h
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if (x1 - x0) < 8 or (y1 - y0) < 8:
        return REGION_BOX["face"]
    return (x0 / w, y0 / h, x1 / w, y1 / h)


def resolve_box(image, mask, region: str):
    if region in ("mask_or_auto", "mask"):
        return mask_to_box(mask) if mask is not None else guess_face_box(image)
    if region in ("auto_face", "face_auto"):
        return guess_face_box(image)
    return REGION_BOX.get(region, REGION_BOX["face"])


def downscale_longest(image: torch.Tensor, longest: int, multiple: int = 16) -> torch.Tensor:
    h, w = image.shape[1], image.shape[2]
    if max(h, w) <= longest:
        return image
    scale = longest / float(max(h, w))
    nh = max(multiple, int(round(h * scale / multiple) * multiple))
    nw = max(multiple, int(round(w * scale / multiple) * multiple))
    x = image.movedim(-1, 1)
    x = comfy.utils.common_upscale(x, nw, nh, "area", "disabled")
    return x.movedim(1, -1)[:, :, :, :3]


def crop_style_subject(image: torch.Tensor) -> torch.Tensor:
    """Drop ornamental frames so style_only does not reprint a medallion + inset."""
    box = detect_face_box(image)
    if box is None:
        return image
    x0, y0, x1, y1 = box
    bw, bh = max(x1 - x0, 0.05), max(y1 - y0, 0.05)
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    side = min(0.72, max(bw, bh) * 2.4)
    nx0, ny0 = cx - side * 0.5, cy - side * 0.42
    nx1, ny1 = cx + side * 0.5, cy + side * 0.58
    return crop_pixels(image, (
        max(0.0, nx0), max(0.0, ny0), min(1.0, nx1), min(1.0, ny1),
    ))


def crop_pixels(image: torch.Tensor, box, multiple: int = 16) -> torch.Tensor:
    _, h, w, _ = image.shape
    x0, y0, x1, y1 = box
    px0 = max(0, min(w - 1, int(round(x0 * w))))
    py0 = max(0, min(h - 1, int(round(y0 * h))))
    px1 = max(px0 + 8, min(w, int(round(x1 * w))))
    py1 = max(py0 + 8, min(h, int(round(y1 * h))))
    crop = image[:, py0:py1, px0:px1, :3]
    ch, cw = crop.shape[1], crop.shape[2]
    pad_h = (multiple - ch % multiple) % multiple
    pad_w = (multiple - cw % multiple) % multiple
    if pad_h or pad_w:
        x = crop.permute(0, 3, 1, 2)
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        crop = x.permute(0, 2, 3, 1)
    return crop.clamp(0.0, 1.0)


def whiten_background(image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)
    elif mask.dim() == 4:
        mask = mask.reshape(-1, mask.shape[-2], mask.shape[-1])
    h, w = image.shape[1], image.shape[2]
    if mask.shape[-2:] != (h, w):
        mask = comfy.utils.common_upscale(mask.unsqueeze(1), w, h, "bilinear", "disabled")[:, 0]
    alpha = (mask[:1] > 0.5).to(image.dtype).unsqueeze(-1)
    return image * alpha + (1.0 - alpha)

"""Krea 2 All-in-One Character Factory Node (Identity Edit V2 + Hero Head Crop + BRIA RMBG + Outfit Transfer)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import comfy.sd
import comfy.utils
from comfy.cli_args import args as comfy_args
import folder_paths

try:
    from comfy.text_encoders.krea2 import KREA2_TEMPLATE
except Exception:
    KREA2_TEMPLATE = (
        "<|im_start|>system\n"
        "Describe the image by detailing the color, shape, size, texture, "
        "quantity, text, spatial relationships of the objects and background:"
        "<|im_end|>\n"
        "<|im_start|>user\n{}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

from .crop import detect_face_boxes
from .nodes import (
    _IDENTITY_TAP_WEIGHTS,
    _gtx_translate_ko_to_en,
    _krea2_template,
    _prepare_vision,
    _rebalance_identity_taps,
)
from .rednode_v2_patch import ensure_rednode_v2_patched

LOGGER = logging.getLogger("Krea2StudioPack")

_RMBG_SESSION = None
_RMBG_INPUT_NAME = None
_RMBG_FAILED = False

_LORA_CACHE: OrderedDict[str, dict] = OrderedDict()
_LORA_CACHE_MAX = 3

_HERO_MEM_CACHE: OrderedDict[str, torch.Tensor] = OrderedDict()
_HERO_MEM_CACHE_MAX = 32

_TEMP_PREVIEW_LOCK = threading.Lock()
_TEMP_PREVIEW_HASH_MAP: OrderedDict[tuple[str, str], tuple[str, str]] = OrderedDict()
_INDEXED_TEMP_DIRS: set[str] = set()
_ORIG_PREVIEW_SAVE = None
_PREVIEW_HOOK_INSTALLED = False

_COND_CACHE: OrderedDict[tuple, tuple] = OrderedDict()
_COND_CACHE_MAX = 8

_HANGUL_RE = re.compile(r"[\uac00-\ud7a3\u3131-\u318e]")
_SUBJECT_RE = re.compile(r"\bthe subject\b", re.IGNORECASE)

FRAMING_PRESETS = {
    "Full Body Front (Head to Toe - Sheet Recommended)": "full body shot standing from head to toe, entire body and shoes fully visible, front view, relaxed natural standing posture, realistic 7.5-head-tall full-body proportions, proportionate small head, never a large head",
    "3/4 Shot Knees-Up (Outfit Check)": "three-quarter length portrait from knees up, complete upper and lower outfit clearly visible, natural standing pose",
    "Upper Body Waist-Up (Face & Top Focus)": "medium upper-body shot from waist up, crisp facial features and upper garment details",
    "Close-Up Headshot (Master Face Sheet)": "close-up front-facing headshot portrait, head and bare shoulders, looking directly into the camera, natural symmetrical face",
    "Full Body Rear / Over-Shoulder": "full body rear view from behind, looking back over shoulder toward the camera, full outfit and footwear visible, realistic 7.5-head-tall full-body proportions, proportionate small head",
    "3-View Character Turnaround Sheet (Front / Side / Back)": "character turnaround reference sheet showing three full-body views side by side of the exact same person: front view, side profile view, and rear view, standing head to toe wearing the identical outfit, clean studio layout",
    "Manual / Follow 3D Camera Studio": "",
}

BG_PRESETS = {
    "Pure White Studio (Character Sheet Standard)": "plain clean solid white studio background, soft even studio lighting, no clutter",
    "Soft Light-Gray Studio (Portrait / Skin Tone)": "plain soft light-gray seamless studio backdrop, soft diffused portrait lighting",
    "Natural Window Daylight Room": "bright modern minimalist indoor room with soft natural window daylight, softly blurred background",
    "Custom (Follow Prompt Only)": "",
}

STYLE_PRESETS = {
    "Photorealistic Studio Photo (Krea 2 Native)": "photorealistic raw studio photograph, authentic natural skin texture with fine pores, realistic fabric weave, sharp focus",
    "Semi-Realistic Hybrid (Photo Face/Skin + 2.5D Clothing + Linework BG)": "hybrid semi-realistic digital illustration: photorealistic detailed human face and bare skin with realistic eyes and natural pores, semi-realistic 2.5D shaded clothing fabrics, clean simplified 2D linework background",
    "Custom (No Style Override)": "",
}

PLACEMENT_MAP = {
    "Free Pose / Full Body (Above Center - Recommended)": "above (centered above target)",
    "Free Pose / Full Body (Below Center)": "below (centered below target)",
    "Lock Original Framing (Aligned)": "aligned (trained)",
    "Free Pose / Full Body (Beside Right)": "beside (right of target)",
}

OUTFIT_MODES = [
    "[Recommended] RedNode Moodboard Fusion (Max Face Lock + Outfit Transfer)",
    "[Strong] AliveAi Outfit Transfer LoRA (Direct Garment Clone)",
]

_LORA_IDENTITY_V2 = "krea2_identity_edit_v2_r128.safetensors"
_LORA_OUTFIT = "krea_outfittransfer.safetensors"


def _maybe_translate(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    if _HANGUL_RE.search(cleaned):
        return _gtx_translate_ko_to_en(cleaned).strip()
    return cleaned


SAVE_FOLDER_MAP = {
    "Draft Characters (Krea2_Drafts)": "Krea2_Drafts",
    "Final Characters (Krea2_Characters)": "Krea2_Characters",
    "Wardrobe / Outfits (Krea2_Outfits)": "Krea2_Outfits",
    "Scenes / Shots (Krea2_Scenes)": "Krea2_Scenes",
}


def _sanitize_char_name(name: str) -> str:
    s = re.sub(r'[\\/:*?"<>|]+', "_", (name or "").strip())
    while ".." in s:
        s = s.replace("..", "_")
    s = s.strip(" ._")
    return s or "Character"


def _build_save_prefix(name: str, folder_label: str = "Draft Characters (Krea2_Drafts)") -> str:
    folder_dir = SAVE_FOLDER_MAP.get(folder_label, folder_label or "Krea2_Drafts")
    return f"{folder_dir}/{_sanitize_char_name(name)}_%month%%day%_%hour%%minute%_"


def _resolve_rmbg_model_path() -> str | None:
    env_path = os.environ.get("KREA2_RMBG_MODEL_PATH", "").strip()
    if env_path and os.path.isfile(env_path):
        return env_path
    models_dir = getattr(folder_paths, "models_dir", "")
    candidates = []
    if models_dir:
        candidates.extend([
            os.path.join(models_dir, "rmbg", "model.onnx"),
            os.path.join(models_dir, "rmbg", "bria_rmbg_1.4.onnx"),
            os.path.join(models_dir, "onnx", "rmbg_1.4.onnx"),
        ])
    candidates.append(os.path.join(os.path.dirname(__file__), "models", "model.onnx"))
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def _get_rmbg_session():
    global _RMBG_SESSION, _RMBG_INPUT_NAME, _RMBG_FAILED
    if _RMBG_SESSION is not None:
        return _RMBG_SESSION, _RMBG_INPUT_NAME
    if _RMBG_FAILED:
        return None, None
    try:
        rmbg_path = _resolve_rmbg_model_path()
        if not rmbg_path:
            LOGGER.info("BRIA RMBG model not found in models/rmbg/model.onnx; skipping background cutout.")
            _RMBG_FAILED = True
            return None, None
        import onnxruntime as ort
        _RMBG_SESSION = ort.InferenceSession(rmbg_path, providers=["CPUExecutionProvider"])
        _RMBG_INPUT_NAME = _RMBG_SESSION.get_inputs()[0].name
        LOGGER.info("Loaded BRIA RMBG 1.4 ONNX on CPU: %s", rmbg_path)
        return _RMBG_SESSION, _RMBG_INPUT_NAME
    except Exception as exc:
        LOGGER.warning("BRIA RMBG init failed (%s); skipping background cutout.", exc)
        _RMBG_FAILED = True
        return None, None


def _tensor_sha1(t: torch.Tensor) -> str:
    arr = (t[0, :, :, :3].detach().cpu().float().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    h, w, _ = arr.shape
    raw = arr[::2, ::2].tobytes() if (h * w > 2_000_000) else arr.tobytes()
    return hashlib.sha1(f"{h}x{w}:".encode() + raw).hexdigest()[:16]


def _saveimage_uint8(t_single: torch.Tensor) -> np.ndarray:
    arr = t_single.detach().cpu().numpy()
    if arr.ndim == 4:
        arr = arr[0]
    return np.clip(255.0 * arr, 0, 255).astype(np.uint8)


def _bytes_sha1(arr: np.ndarray) -> str:
    h, w = arr.shape[:2]
    c = arr.shape[2] if arr.ndim == 3 else 1
    return hashlib.sha1(f"{h}x{w}x{c}:".encode() + arr.tobytes()).hexdigest()[:16]


def _pil_sha1(path: str) -> str | None:
    try:
        with Image.open(path) as im:
            conv = im.convert("RGBA") if im.mode == "RGBA" else im.convert("RGB")
            arr = np.asarray(conv, dtype=np.uint8)
        return _bytes_sha1(arr)
    except Exception:
        return None


def _get_active_temp_dir(create: bool = False) -> str:
    temp_root = os.path.abspath(folder_paths.get_temp_directory())
    dated = os.path.join(temp_root, time.strftime("%Y-%m-%d"))
    fn_name = getattr(folder_paths.get_save_image_path, "__name__", "")
    target = dated if (fn_name == "auto_date_get_save_image_path" or os.path.isdir(dated)) else temp_root
    if create:
        os.makedirs(target, exist_ok=True)
    return target


def _subfolder_rel(full_folder: str, base_dir: str) -> str:
    rel = os.path.relpath(os.path.abspath(full_folder), os.path.abspath(base_dir))
    return "" if rel in (".", "") else rel.replace("\\", "/")


def _register_preview_hash(abs_folder: str, sha: str, filename: str, subfolder: str) -> None:
    with _TEMP_PREVIEW_LOCK:
        key = (abs_folder, sha)
        _TEMP_PREVIEW_HASH_MAP[key] = (filename, subfolder)
        _TEMP_PREVIEW_HASH_MAP.move_to_end(key)
        while len(_TEMP_PREVIEW_HASH_MAP) > 512:
            _TEMP_PREVIEW_HASH_MAP.popitem(last=False)


def _index_temp_folder(abs_folder: str, base_dir: str) -> None:
    with _TEMP_PREVIEW_LOCK:
        if abs_folder in _INDEXED_TEMP_DIRS or not os.path.isdir(abs_folder):
            return
    sub = _subfolder_rel(abs_folder, base_dir)
    entries = []
    try:
        for fn in os.listdir(abs_folder):
            if fn.lower().endswith(".png") and (fn.startswith("hero_") or fn.startswith("ComfyUI_temp_")):
                fp = os.path.join(abs_folder, fn)
                if os.path.isfile(fp):
                    entries.append((os.path.getmtime(fp), fn, fp))
    except OSError:
        return
    entries.sort(key=lambda x: x[0])
    for _, fn, fp in entries:
        sha = _pil_sha1(fp)
        if sha is None:
            continue
        with _TEMP_PREVIEW_LOCK:
            key = (abs_folder, sha)
            if key not in _TEMP_PREVIEW_HASH_MAP:
                _TEMP_PREVIEW_HASH_MAP[key] = (fn, sub)
    with _TEMP_PREVIEW_LOCK:
        _INDEXED_TEMP_DIRS.add(abs_folder)


def _install_preview_dedup_hook() -> None:
    global _ORIG_PREVIEW_SAVE, _PREVIEW_HOOK_INSTALLED
    if _PREVIEW_HOOK_INSTALLED:
        return
    try:
        import nodes as core_nodes
    except Exception:
        return
    preview_cls = getattr(core_nodes, "PreviewImage", None)
    if preview_cls is None:
        return
    cur = getattr(preview_cls, "save_images", None)
    if cur is None or getattr(cur, "__krea2_dedup__", False):
        _PREVIEW_HOOK_INSTALLED = True
        return
    _ORIG_PREVIEW_SAVE = cur

    def _dedup_preview_save_images(self, images, filename_prefix="ComfyUI", prompt=None, extra_pnginfo=None):
        if getattr(self, "type", "") != "temp":
            return _ORIG_PREVIEW_SAVE(self, images, filename_prefix=filename_prefix, prompt=prompt, extra_pnginfo=extra_pnginfo)
        img0 = images[0]
        prefix = filename_prefix + getattr(self, "prefix_append", "")
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            prefix, self.output_dir, img0.shape[1], img0.shape[0]
        )
        abs_folder = os.path.abspath(full_output_folder)
        base_dir = os.path.abspath(self.output_dir)
        _index_temp_folder(abs_folder, base_dir)

        results = []
        for batch_number, image in enumerate(images):
            arr = _saveimage_uint8(image)
            sha = _bytes_sha1(arr)
            with _TEMP_PREVIEW_LOCK:
                hit = _TEMP_PREVIEW_HASH_MAP.get((abs_folder, sha))
            if hit is not None:
                hit_file, hit_sub = hit
                if os.path.isfile(os.path.join(abs_folder, hit_file)):
                    results.append({"filename": hit_file, "subfolder": hit_sub, "type": self.type})
                    continue
                with _TEMP_PREVIEW_LOCK:
                    _TEMP_PREVIEW_HASH_MAP.pop((abs_folder, sha), None)

            img = Image.fromarray(arr)
            metadata = None
            if not getattr(comfy_args, "disable_metadata", False):
                metadata = PngInfo()
                if prompt is not None:
                    metadata.add_text("prompt", json.dumps(prompt))
                if extra_pnginfo is not None:
                    for x in extra_pnginfo:
                        metadata.add_text(x, json.dumps(extra_pnginfo[x]))
            filename_with_batch_num = filename.replace("%batch_num%", str(batch_number))
            file = f"{filename_with_batch_num}_{counter:05}_.png"
            os.makedirs(abs_folder, exist_ok=True)
            img.save(os.path.join(abs_folder, file), pnginfo=metadata, compress_level=self.compress_level)
            _register_preview_hash(abs_folder, sha, file, subfolder)
            results.append({"filename": file, "subfolder": subfolder, "type": self.type})
            counter += 1

        return {"ui": {"images": results}, "result": (images,)}

    _dedup_preview_save_images.__krea2_dedup__ = True
    preview_cls.save_images = _dedup_preview_save_images
    _PREVIEW_HOOK_INSTALLED = True


def _mem_cache_get(key: str) -> torch.Tensor | None:
    hit = _HERO_MEM_CACHE.get(key)
    if hit is not None:
        _HERO_MEM_CACHE.move_to_end(key)
    return hit


def _mem_cache_put(key: str, val: torch.Tensor) -> torch.Tensor:
    _HERO_MEM_CACHE[key] = val
    _HERO_MEM_CACHE.move_to_end(key)
    while len(_HERO_MEM_CACHE) > _HERO_MEM_CACHE_MAX:
        _HERO_MEM_CACHE.popitem(last=False)
    return val


def _find_hero_temp_file(base_key: str) -> str | None:
    fname = f"hero_{base_key}.png"
    active = _get_active_temp_dir(create=False)
    cand = os.path.join(active, fname)
    if os.path.isfile(cand):
        return cand
    temp_root = os.path.abspath(folder_paths.get_temp_directory())
    if os.path.isdir(temp_root):
        for root, _, files in os.walk(temp_root):
            if fname in files:
                p = os.path.join(root, fname)
                if os.path.isfile(p):
                    return p
    return None


def _disk_cache_load(base_key: str) -> torch.Tensor | None:
    path = _find_hero_temp_file(base_key)
    if not path:
        return None
    try:
        with Image.open(path) as im:
            rgb_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
        t = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).unsqueeze(0).clamp(0.0, 1.0)
        temp_root = os.path.abspath(folder_paths.get_temp_directory())
        abs_folder = os.path.abspath(os.path.dirname(path))
        fname = os.path.basename(path)
        sub = _subfolder_rel(abs_folder, temp_root)
        _register_preview_hash(abs_folder, _bytes_sha1(rgb_u8), fname, sub)
        _register_preview_hash(abs_folder, _bytes_sha1(_saveimage_uint8(t[0])), fname, sub)
        return t
    except Exception:
        return None


def _disk_cache_save(base_key: str, t: torch.Tensor) -> None:
    try:
        active_dir = _get_active_temp_dir(create=True)
        fname = f"hero_{base_key}.png"
        path = os.path.join(active_dir, fname)
        arr = _saveimage_uint8(t[:1, :, :, :3][0])
        if not os.path.isfile(path):
            Image.fromarray(arr, "RGB").save(path, "PNG", compress_level=1)
        temp_root = os.path.abspath(folder_paths.get_temp_directory())
        sub = _subfolder_rel(active_dir, temp_root)
        _register_preview_hash(os.path.abspath(active_dir), _bytes_sha1(arr), fname, sub)
    except Exception as exc:
        LOGGER.debug("Hero temp cache save skipped: %s", exc)


def _remove_bg_white(image: torch.Tensor, bg_val: float = 0.97) -> torch.Tensor:
    """Composite foreground over clean near-white (#F7F7F7) using BRIA RMBG 1.4 (CPU, 0 VRAM) with RAM cache."""
    img = image[:1, :, :, :3].detach().cpu().float().clamp(0.0, 1.0)
    ckey = f"rmbg_{_tensor_sha1(img)}_{int(round(bg_val * 100))}"
    cached = _mem_cache_get(ckey)
    if cached is not None:
        return cached

    sess, in_name = _get_rmbg_session()
    if sess is None:
        return img
    try:
        rgb_np = img[0].numpy()
        orig_h, orig_w = rgb_np.shape[:2]
        pil_rgb = Image.fromarray((rgb_np * 255.0).round().astype(np.uint8), "RGB")
        resized = pil_rgb.resize((1024, 1024), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = arr - 0.5
        inp = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
        mask = sess.run(None, {in_name: inp})[0][0, 0, :, :]
        mi, ma = float(mask.min()), float(mask.max())
        mask = (mask - mi) / (ma - mi + 1e-8)
        mask_pil = Image.fromarray((mask * 255.0).clip(0, 255).astype(np.uint8)).resize((orig_w, orig_h), Image.BILINEAR)
        alpha = (np.asarray(mask_pil, dtype=np.float32) / 255.0)[..., None]
        out_np = rgb_np * alpha + float(bg_val) * (1.0 - alpha)
        out = torch.from_numpy(out_np.astype(np.float32)).unsqueeze(0).clamp(0.0, 1.0)
        return _mem_cache_put(ckey, out)
    except Exception as exc:
        LOGGER.warning("BRIA RMBG inference failed (%s); returning original.", exc)
        return img


def _pad_square_white(image: torch.Tensor, bg_val: float = 0.97, fill_ratio: float = 1.0) -> torch.Tensor:
    img = image[:1, :, :, :3]
    _, h, w, c = img.shape
    base = max(h, w)
    s = base if fill_ratio >= 0.99 else max(base, int(round(base / max(0.3, fill_ratio))))
    if h == s and w == s:
        return img
    out = torch.full((1, s, s, c), float(bg_val), dtype=img.dtype, device=img.device)
    y0 = (s - h) // 2
    x0 = (s - w) // 2
    out[:, y0:y0 + h, x0:x0 + w, :] = img
    return out


def _clamp_square_scale(image: torch.Tensor, min_side: int = 512, max_side: int = 1024) -> torch.Tensor:
    nchw = image[:1, :, :, :3].movedim(-1, 1).float()
    _, _, h, w = nchw.shape
    side = max(h, w)
    target = max(min_side, min(max_side, side))
    if (h, w) == (target, target):
        return image[:1, :, :, :3]
    if h == w:
        th, tw = target, target
    else:
        sc = target / float(side)
        th, tw = max(16, round(h * sc)), max(16, round(w * sc))
    resized = F.interpolate(nchw, size=(th, tw), mode="bicubic", align_corners=False, antialias=True)
    return resized.movedim(1, -1).clamp(0.0, 1.0)


def _prepare_hero_base(
    image: torch.Tensor,
    crop_head: bool = True,
    remove_bg: bool = True,
) -> tuple[torch.Tensor, str]:
    """Extract and reuse single hero head cutout (RAM + active temp folder)."""
    img = image[:1, :, :, :3].detach().cpu().float().clamp(0.0, 1.0)
    sha = _tensor_sha1(img)
    base_key = f"{sha}_ch{int(crop_head)}_bg{int(remove_bg)}"

    cached = _mem_cache_get(base_key)
    if cached is not None:
        return cached, base_key
    disk = _disk_cache_load(base_key)
    if disk is not None:
        return _mem_cache_put(base_key, disk), base_key

    _, h, w, _ = img.shape
    if crop_head:
        boxes = detect_face_boxes(img)
        if boxes:
            x0, y0, x1, y1 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            bw = max(x1 - x0, 1e-4)
            bh = max(y1 - y0, 1e-4)
            lx = max(0.0, x0 - 0.35 * bw)
            rx = min(1.0, x1 + 0.35 * bw)
            ty = max(0.0, y0 - 0.58 * bh)
            by = min(1.0, y1 + 0.18 * bh)
            px0, px1 = int(round(lx * w)), int(round(rx * w))
            py0, py1 = int(round(ty * h)), int(round(by * h))
            if px1 - px0 >= 32 and py1 - py0 >= 32:
                img = img[:, py0:py1, px0:px1, :]
    if remove_bg:
        img = _remove_bg_white(img, bg_val=0.97)
    base_img = _clamp_square_scale(_pad_square_white(img, bg_val=0.97, fill_ratio=1.0), min_side=512, max_side=1024)
    _disk_cache_save(base_key, base_img)
    return _mem_cache_put(base_key, base_img), base_key


def _prepare_hero_head_with_base(
    image: torch.Tensor,
    crop_head: bool = True,
    remove_bg: bool = True,
    full_body_pad: bool = False,
) -> tuple[torch.Tensor, str, torch.Tensor]:
    base_img, base_key = _prepare_hero_base(image, crop_head=crop_head, remove_bg=remove_bg)
    if not full_body_pad:
        return base_img, f"{base_key}_fb0", base_img
    fb_key = f"{base_key}_fb1"
    fb_cached = _mem_cache_get(fb_key)
    if fb_cached is not None:
        return fb_cached, fb_key, base_img
    # Expand clean white margin in full-body mode (~62% head occupancy) to avoid oversized heads
    padded = _clamp_square_scale(_pad_square_white(base_img, bg_val=0.97, fill_ratio=0.62), min_side=512, max_side=1024)
    return _mem_cache_put(fb_key, padded), fb_key, base_img


def _prepare_hero_head(
    image: torch.Tensor,
    crop_head: bool = True,
    remove_bg: bool = True,
    full_body_pad: bool = False,
) -> tuple[torch.Tensor, str]:
    out, key, _ = _prepare_hero_head_with_base(image, crop_head=crop_head, remove_bg=remove_bg, full_body_pad=full_body_pad)
    return out, key


def _concat_preview_side_by_side(img_a: torch.Tensor, img_b: torch.Tensor, height: int = 512) -> torch.Tensor:
    def _fit_h(t: torch.Tensor) -> torch.Tensor:
        nchw = t[:1, :, :, :3].detach().cpu().float().movedim(-1, 1)
        _, _, h, w = nchw.shape
        nw = max(16, round(w * (height / float(max(1, h)))))
        return F.interpolate(nchw, size=(height, nw), mode="bicubic", align_corners=False, antialias=True).movedim(1, -1).clamp(0.0, 1.0)

    a = _fit_h(img_a)
    b = _fit_h(img_b)
    gap = torch.full((1, height, 8, 3), 0.85, dtype=torch.float32)
    return torch.cat([a, gap, b], dim=2)


def _resolve_lora_path(filename: str) -> str:
    target_lower = filename.lower()
    try:
        for cand in folder_paths.get_filename_list("loras"):
            if os.path.basename(cand).lower() == target_lower:
                found = folder_paths.get_full_path("loras", cand)
                if found and os.path.isfile(found):
                    return found
    except Exception:
        pass
    for cand in (f"krea2/{filename}", filename):
        found = folder_paths.get_full_path("loras", cand)
        if found and os.path.isfile(found):
            return found
    raise FileNotFoundError(
        f"Required Krea 2 LoRA not found: {filename}. "
        "Place it anywhere inside ComfyUI/models/loras/ (e.g., models/loras/krea2/)."
    )


def _apply_lora_cached(model, filename: str, strength: float):
    if abs(float(strength)) < 1e-4:
        return model
    path = _resolve_lora_path(filename)
    lora_sd = _LORA_CACHE.get(path)
    if lora_sd is not None:
        _LORA_CACHE.move_to_end(path)
    else:
        lora_sd = comfy.utils.load_torch_file(path, safe_load=True)
        _LORA_CACHE[path] = lora_sd
        while len(_LORA_CACHE) > _LORA_CACHE_MAX:
            _LORA_CACHE.popitem(last=False)
    model_patched, _ = comfy.sd.load_lora_for_models(model, None, lora_sd, float(strength), 0.0)
    return model_patched


def _encode_plain_text(clip, text: str):
    tokens = clip.tokenize(text or "", llama_template=KREA2_TEMPLATE)
    return clip.encode_from_tokens_scheduled(tokens)


def _encode_detailer_vision_positive(
    clip,
    final_prompt: str,
    hero1_base: torch.Tensor | None,
    hero2_base: torch.Tensor | None = None,
):
    """Encode Qwen3-VL face-reference vision tokens (without spatial reference_latents) for FaceDetailer/EyesDetailer/USDU."""
    if hero1_base is None:
        return _encode_plain_text(clip, final_prompt)
    try:
        pads = "<|vision_start|><|image_pad|><|vision_end|>"
        images_vl = [_prepare_vision(hero1_base, None, "high")]
        ref_lines = [f"Picture 1 (primary facial identity reference): {pads}"]
        if hero2_base is not None:
            images_vl.append(_prepare_vision(hero2_base, None, "high"))
            ref_lines.append(f"Picture 2 (secondary facial identity reference): {pads}")

        ref_block = "\n".join(ref_lines)
        user_text = (
            f"Reference Images:\n{ref_block}\n\n"
            "Identity & Detail Rule: Keep the EXACT facial identity, eye shape, nose, mouth, hair, and skin tone "
            "from Picture 1 wherever the person's face appears, without altering head pose, gaze, expression, or framing. "
            "Refine crisp high-resolution skin texture, eyes, and natural surface details.\n\n"
            f"Requested Detail: {final_prompt}"
        )
        system_text = (
            "You are an expert visual director. Maintain the exact facial identity from the reference image(s) "
            "while refining sharp skin texture, eyes, and fine details."
        )
        template = _krea2_template(system_text)
        tokens = clip.tokenize(user_text, images=images_vl, llama_template=template)
        cond = clip.encode_from_tokens_scheduled(tokens)
        return _rebalance_identity_taps(cond, weights=_IDENTITY_TAP_WEIGHTS)
    except Exception as exc:
        LOGGER.warning("Detailer vision-token encoding failed (%s); falling back to plain text.", exc)
        return _encode_plain_text(clip, final_prompt)


def _get_rednode_node(name: str):
    import nodes as core_nodes

    cls = core_nodes.NODE_CLASS_MAPPINGS.get(name)
    if cls is None:
        raise RuntimeError(
            f"ComfyUI-RedNodeStudio node '{name}' is not registered. "
            "Please install ComfyUI-RedNodeStudio via ComfyUI Manager and restart ComfyUI."
        )
    if name == "Krea2IdentityEdit":
        ensure_rednode_v2_patched(cls)
    return cls()


def _assemble_factory_prompt(
    has_face: bool,
    has_outfit: bool,
    remove_bg_anchor: bool,
    char_anchor_en: str,
    outfit_scene_en: str,
    framing_en: str,
    bg_en: str,
    style_en: str,
    camera_prompt: str,
    outfit_mode: str,
) -> str:
    parts: list[str] = []
    if has_face and remove_bg_anchor and not has_outfit:
        parts.append("ignore original clothing completely, keep the exact same face and facial identity of the person")
    elif has_face and has_outfit and str(outfit_mode).startswith("[Strong]"):
        parts.append(
            "Image 1 shows the outfit to wear; Image 2 shows the exact face and identity of the person. "
            "ignore original clothing on the person completely, dress the person in Image 1's exact outfit"
        )
    if framing_en:
        parts.append(framing_en)
    if char_anchor_en:
        parts.append(char_anchor_en)
    if outfit_scene_en:
        parts.append(outfit_scene_en)
    cam = (camera_prompt or "").strip()
    if cam:
        parts.append(_SUBJECT_RE.sub("the person", cam))
    if bg_en:
        parts.append(bg_en)
    if style_en:
        parts.append(style_en)
    assembled = ", ".join(p.strip().rstrip(",") for p in parts if p and p.strip())
    need_transfer_trigger = has_outfit and (not has_face or str(outfit_mode).startswith("[Strong]"))
    if need_transfer_trigger and "transfer the outfit" not in assembled.lower():
        assembled = (assembled + ", transfer the outfit") if assembled else "transfer the outfit"
    return assembled


class Krea2CharacterFactoryEncode:
    """All-in-one Krea 2 Character Factory: T2I creation, V2 face lock, auto cutout, and outfit transfer."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "target_latent": ("LATENT",),
                "character_dna": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": True,
                    "default": "25-year-old woman, long straight dark brown hair, slender waist, expressive eyes, natural proportions",
                    "tooltip": "Immutable character traits (age, hair, build) preserved across outfit changes.",
                }),
                "outfit_and_scene": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": True,
                    "default": "white silk blouse and tailored black high-waist trousers, relaxed confident smile",
                    "tooltip": "Wardrobe, expression, pose, and lighting for this shot.",
                }),
                "framing_preset": (list(FRAMING_PRESETS.keys()), {"default": list(FRAMING_PRESETS.keys())[0]}),
                "background_preset": (list(BG_PRESETS.keys()), {"default": list(BG_PRESETS.keys())[0]}),
                "style_preset": (list(STYLE_PRESETS.keys()), {"default": list(STYLE_PRESETS.keys())[0]}),
                "remove_original_clothes": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "ON: Crops face+neck cleanly and removes original clothing/background via BRIA RMBG (when available).",
                }),
                "v2_placement": (list(PLACEMENT_MAP.keys()), {
                    "default": list(PLACEMENT_MAP.keys())[0],
                    "tooltip": "above/below: zero horizontal bias for full-body restaging (recommended) | aligned: lock framing | beside: V2 right-shift.",
                }),
                "face_lock_boost": ("FLOAT", {
                    "default": 2.0, "min": 0.5, "max": 6.0, "step": 0.1,
                    "tooltip": "V2 face pixel-lock attention strength (recommended 1.5-2.5; too high stiffens poses).",
                }),
                "identity_lora_strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05,
                    "tooltip": "Strength of krea2_identity_edit_v2_r128 applied automatically when face_ref_1 is connected.",
                }),
                "outfit_transfer_mode": (OUTFIT_MODES, {"default": OUTFIT_MODES[0]}),
                "outfit_lora_strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05,
                    "tooltip": "Strength of AliveAi Outfit Transfer LoRA (auto-capped at 0.65 in dual-LoRA mode).",
                }),
            },
            "optional": {
                "face_ref_1": ("IMAGE",),
                "face_ref_2": ("IMAGE",),
                "outfit_ref": ("IMAGE",),
                "camera_prompt": ("STRING", {"forceInput": True}),
                "negative_text": ("STRING", {"multiline": True, "default": ""}),
            },
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "CONDITIONING", "IMAGE", "STRING", "STRING", "CONDITIONING")
    RETURN_NAMES = ("model_for_gen", "positive", "negative", "detailer_positive", "hero_preview", "assembled_prompt", "save_prefix", "clean_positive")
    FUNCTION = "encode"
    CATEGORY = "Krea2/CharacterRef"
    DESCRIPTION = (
        "All-in-one Krea 2 Character Factory: Pure T2I creation + Identity Edit V2 face locking + "
        "Face/RMBG auto cutout + RedNode Moodboard / AliveAi Outfit Transfer."
    )

    def encode(
        self,
        model,
        clip,
        vae,
        target_latent,
        character_dna="",
        outfit_and_scene="",
        framing_preset=list(FRAMING_PRESETS.keys())[0],
        background_preset=list(BG_PRESETS.keys())[0],
        style_preset=list(STYLE_PRESETS.keys())[0],
        remove_original_clothes=True,
        v2_placement=list(PLACEMENT_MAP.keys())[0],
        face_lock_boost=2.0,
        identity_lora_strength=1.0,
        outfit_transfer_mode=OUTFIT_MODES[0],
        outfit_lora_strength=1.0,
        face_ref_1=None,
        face_ref_2=None,
        outfit_ref=None,
        camera_prompt="",
        negative_text="",
        character_name="Character",
        **kwargs,
    ):
        _install_preview_dedup_hook()
        save_prefix = _build_save_prefix(character_name)
        char_en = _maybe_translate(character_dna)
        outfit_en = _maybe_translate(outfit_and_scene)
        neg_clean = _maybe_translate(negative_text)

        has_face = face_ref_1 is not None
        has_outfit = outfit_ref is not None
        framing_en = FRAMING_PRESETS.get(framing_preset, "")
        bg_en = BG_PRESETS.get(background_preset, "")
        style_en = STYLE_PRESETS.get(style_preset, "")
        v2_pos = PLACEMENT_MAP.get(v2_placement, "above (centered above target)")

        final_prompt = _assemble_factory_prompt(
            has_face=has_face,
            has_outfit=has_outfit,
            remove_bg_anchor=bool(remove_original_clothes),
            char_anchor_en=char_en,
            outfit_scene_en=outfit_en,
            framing_en=framing_en,
            bg_en=bg_en,
            style_en=style_en,
            camera_prompt=camera_prompt,
            outfit_mode=outfit_transfer_mode,
        )

        is_full_body = str(framing_preset).startswith("Full Body")

        # Mode 1: Pure T2I (no face_ref_1, no outfit_ref)
        if not has_face and not has_outfit:
            detailer_positive = _encode_plain_text(clip, final_prompt)
            banner = "[Mode 1: Pure T2I Character Creation | Identity/Outfit LoRA OFF]"
            neg_cond = _encode_plain_text(clip, neg_clean)
            hero_preview = torch.full((1, 64, 64, 3), 0.95, dtype=torch.float32)
            print(f"[Krea2CharacterFactory] {banner} | prefix={save_prefix}", flush=True)
            return (model, detailer_positive, neg_cond, detailer_positive, hero_preview, f"{banner}\n{final_prompt}", save_prefix, detailer_positive)

        id_edit = _get_rednode_node("Krea2IdentityEdit")
        hero1, h1_key, hero1_base = (
            _prepare_hero_head_with_base(face_ref_1, crop_head=bool(remove_original_clothes), remove_bg=bool(remove_original_clothes), full_body_pad=is_full_body)
            if has_face
            else (None, "", None)
        )
        hero2, h2_key, hero2_base = (
            _prepare_hero_head_with_base(face_ref_2, crop_head=bool(remove_original_clothes), remove_bg=bool(remove_original_clothes), full_body_pad=is_full_body)
            if (has_face and face_ref_2 is not None)
            else (None, "", None)
        )
        garment = (
            (_remove_bg_white(outfit_ref, bg_val=0.97) if remove_original_clothes else outfit_ref[:1, :, :, :3])
            if has_outfit
            else None
        )
        g_key = _tensor_sha1(garment) if garment is not None else ""
        tgt_shape = tuple(target_latent["samples"].shape) if (target_latent and "samples" in target_latent) else None

        cond_key = (
            "v2_det_vision",
            id(clip), id(vae), h1_key, h2_key, g_key,
            final_prompt, neg_clean, tgt_shape, v2_pos,
            round(float(face_lock_boost), 3), outfit_transfer_mode,
            has_face, has_outfit,
        )
        cached_cond = _COND_CACHE.get(cond_key)
        if cached_cond is not None:
            _COND_CACHE.move_to_end(cond_key)
            positive, negative, detailer_positive, clean_positive, hero_preview, banner_tag = cached_cond
            if has_face and not has_outfit:
                model_for_gen = _apply_lora_cached(model, _LORA_IDENTITY_V2, float(identity_lora_strength))
            elif not has_face and has_outfit:
                model_for_gen = _apply_lora_cached(model, _LORA_OUTFIT, float(outfit_lora_strength))
            elif outfit_transfer_mode == OUTFIT_MODES[0]:
                model_for_gen = _apply_lora_cached(model, _LORA_IDENTITY_V2, float(identity_lora_strength))
            else:
                model_for_gen = _apply_lora_cached(model, _LORA_IDENTITY_V2, min(float(identity_lora_strength), 0.65))
                model_for_gen = _apply_lora_cached(model_for_gen, _LORA_OUTFIT, min(float(outfit_lora_strength), 0.65))
            print(f"[Krea2CharacterFactory] [Cache Hit 0.00s] {banner_tag} | prefix={save_prefix}", flush=True)
            return (model_for_gen, positive, negative, detailer_positive, hero_preview, f"[Cache 0.00s] {banner_tag}\n{final_prompt}", save_prefix, clean_positive)

        detailer_positive = _encode_detailer_vision_positive(clip, final_prompt, hero1_base, hero2_base)
        clean_positive = _encode_plain_text(clip, final_prompt)

        def _store_cond_cache(pos, neg, det_pos, cln_pos, preview, tag):
            _COND_CACHE[cond_key] = (pos, neg, det_pos, cln_pos, preview, tag)
            _COND_CACHE.move_to_end(cond_key)
            while len(_COND_CACHE) > _COND_CACHE_MAX:
                _COND_CACHE.popitem(last=False)

        def _encode_neg_fast(img_a, img_b=None, pos_a=v2_pos, pos_b=v2_pos, iso=False):
            if not neg_clean:
                return _encode_plain_text(clip, "")
            kwargs_neg = dict(
                clip=clip, prompt=neg_clean, vae=vae, image=img_a,
                grounding_px=1024, ref_boost=1.0, target_latent=target_latent,
                fit_mode="fit", attention="default", ref_position=pos_a, ref_position_a=pos_b,
            )
            if img_b is not None:
                kwargs_neg["image2"] = img_b
                kwargs_neg["ref_boost_a"] = 1.0
            if iso:
                kwargs_neg["isolate_refs"] = True
                kwargs_neg["grounding_px_subject"] = 1024
            (neg_c,) = id_edit.encode(**kwargs_neg)
            return neg_c

        # Mode 2: V2 Face-Locked Character Wardrobe/Framing (face_ref_1 only)
        if has_face and not has_outfit:
            model_for_gen = _apply_lora_cached(model, _LORA_IDENTITY_V2, float(identity_lora_strength))
            boost_a = float(face_lock_boost) if hero2 is not None else 1.0
            (positive,) = id_edit.encode(
                clip=clip,
                prompt=final_prompt,
                vae=vae,
                image=hero1,
                image2=hero2,
                grounding_px=1024,
                ref_boost=float(face_lock_boost),
                ref_boost_a=boost_a,
                target_latent=target_latent,
                fit_mode="fit",
                attention="default",
                ref_position=v2_pos,
                ref_position_a=v2_pos,
            )
            negative = _encode_neg_fast(hero1, hero2)
            hero_preview = _concat_preview_side_by_side(hero1_base, hero2_base) if hero2_base is not None else hero1_base
            banner = f"[Mode 2: Identity Edit V2 Face Lock | LoRA={identity_lora_strength:.2f} | place={v2_pos} | boost={face_lock_boost:.1f}]"
            _store_cond_cache(positive, negative, detailer_positive, clean_positive, hero_preview, banner)
            print(f"[Krea2CharacterFactory] {banner} | prefix={save_prefix}", flush=True)
            return (model_for_gen, positive, negative, detailer_positive, hero_preview, f"{banner}\n{final_prompt}", save_prefix, clean_positive)

        # Mode 3: Outfit Photo Transfer only (no face_ref_1)
        if not has_face and has_outfit:
            model_for_gen = _apply_lora_cached(model, _LORA_OUTFIT, float(outfit_lora_strength))
            (positive,) = id_edit.encode(
                clip=clip,
                prompt=final_prompt,
                vae=vae,
                image=garment,
                grounding_px=1024,
                ref_boost=1.5,
                target_latent=target_latent,
                fit_mode="fit",
                attention="default",
                ref_position="aligned (trained)",
                ref_position_a="aligned (trained)",
            )
            negative = _encode_neg_fast(garment, None, "aligned (trained)", "aligned (trained)")
            banner = f"[Mode 3: AliveAi Direct Outfit Transfer | Outfit LoRA={outfit_lora_strength:.2f}]"
            _store_cond_cache(positive, negative, detailer_positive, clean_positive, garment, banner)
            print(f"[Krea2CharacterFactory] {banner} | prefix={save_prefix}", flush=True)
            return (model_for_gen, positive, negative, detailer_positive, garment, f"{banner}\n{final_prompt}", save_prefix, clean_positive)

        # Mode 4: Hybrid Face Lock + Outfit Photo Transfer
        hero_preview = _concat_preview_side_by_side(hero1_base, garment)
        if outfit_transfer_mode == OUTFIT_MODES[0]:
            # Mode 4A: Single Identity V2 LoRA + RedNode Moodboard style fusion
            model_for_gen = _apply_lora_cached(model, _LORA_IDENTITY_V2, float(identity_lora_strength))
            moodboard = _get_rednode_node("Krea2Moodboard")
            (mb_cond,) = moodboard.encode(
                clip=clip,
                prompt="wear this exact clothing outfit, fabric pattern, cut, and color",
                strength=1.0,
                image=garment,
                extract="style",
                position="before",
                reference_processing="full",
                indirect=False,
                style_directive=True,
                vision_px=1280,
            )
            boost_a = float(face_lock_boost) if hero2 is not None else 1.0
            (positive,) = id_edit.encode(
                clip=clip,
                prompt=final_prompt,
                vae=vae,
                image=hero1,
                image2=hero2,
                grounding_px=1024,
                fuse_with=mb_cond,
                ref_boost=float(face_lock_boost),
                ref_boost_a=boost_a,
                target_latent=target_latent,
                fit_mode="fit",
                attention="default",
                ref_position=v2_pos,
                ref_position_a=v2_pos,
            )
            negative = _encode_neg_fast(hero1, hero2)
            banner = f"[Mode 4A: V2 Face Lock + RedNode Moodboard Outfit | Identity LoRA={identity_lora_strength:.2f}]"
            _store_cond_cache(positive, negative, detailer_positive, clean_positive, hero_preview, banner)
            print(f"[Krea2CharacterFactory] {banner} | prefix={save_prefix}", flush=True)
            return (model_for_gen, positive, negative, detailer_positive, hero_preview, f"{banner}\n{final_prompt}", save_prefix, clean_positive)

        # Mode 4B: Safe Dual LoRA (Identity V2 + AliveAi Outfit Transfer capped at 0.65)
        id_s = min(float(identity_lora_strength), 0.65)
        out_s = min(float(outfit_lora_strength), 0.65)
        model_for_gen = _apply_lora_cached(model, _LORA_IDENTITY_V2, id_s)
        model_for_gen = _apply_lora_cached(model_for_gen, _LORA_OUTFIT, out_s)
        (positive,) = id_edit.encode(
            clip=clip,
            prompt=final_prompt,
            vae=vae,
            image=garment,
            image2=hero1,
            grounding_px=1024,
            grounding_px_subject=1024,
            ref_boost=max(float(face_lock_boost), 2.2),
            ref_boost_a=1.5,
            target_latent=target_latent,
            fit_mode="fit",
            isolate_refs=True,
            attention="default",
            ref_position=v2_pos,
            ref_position_a="aligned (trained)",
        )
        negative = _encode_neg_fast(garment, hero1, v2_pos, "aligned (trained)", iso=True)
        banner = f"[Mode 4B: V2 Face({id_s:.2f}) + AliveAi Outfit({out_s:.2f}) Dual Transfer | isolate_refs=True]"
        _store_cond_cache(positive, negative, detailer_positive, clean_positive, hero_preview, banner)
        print(f"[Krea2CharacterFactory] {banner} | prefix={save_prefix}", flush=True)
        return (model_for_gen, positive, negative, detailer_positive, hero_preview, f"{banner}\n{final_prompt}", save_prefix, clean_positive)


class Krea2CharacterSaveName:
    """Lightweight standalone filename prefix generator decoupled from heavy model/CLIP nodes."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "character_name": ("STRING", {
                    "default": "Character",
                    "tooltip": "Filename prefix inside the output subfolder (e.g., Elena -> Elena_1203_0930_00001_.png)",
                }),
                "save_folder": (list(SAVE_FOLDER_MAP.keys()), {
                    "default": "Draft Characters (Krea2_Drafts)",
                    "tooltip": "Destination subfolder inside ComfyUI/output/.",
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("save_prefix",)
    FUNCTION = "build"
    CATEGORY = "Krea2/CharacterRef"
    DESCRIPTION = "Zero-cost filename and folder prefix builder for SaveImage (prevents upstream re-execution)."

    def build(self, character_name="Character", save_folder="Draft Characters (Krea2_Drafts)"):
        return (_build_save_prefix(character_name, save_folder),)


_install_preview_dedup_hook()

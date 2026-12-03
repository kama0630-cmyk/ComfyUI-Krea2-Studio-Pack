"""Krea 2 character-reference nodes for ComfyUI.

Krea 2 is a 12B DiT conditioned on 12 tapped hidden states from Qwen3-VL-4B.
That encoder is a vision-language model, so a character photo can be interleaved
into the prompt as native vision tokens, or paired with Identity Edit V2 latent
injection for pixel-accurate face locking across up to 2 characters (and Qwen3-VL
multi-slot encoding for 3-4 characters + background).
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

import torch

import comfy.utils

from .crop import blank_detected_faces, crop_pixels, crop_style_subject, detect_face_boxes, resolve_box

try:
    from comfy.text_encoders.krea2 import KREA2_TEMPLATE
except Exception:  # older ComfyUI builds without native Krea 2
    KREA2_TEMPLATE = (
        "<|im_start|>system\n"
        "Describe the image by detailing the color, shape, size, texture, "
        "quantity, text, spatial relationships of the objects and background:"
        "<|im_end|>\n"
        "<|im_start|>user\n{}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

MODE_SYSTEMS = {
    "same_character": (
        "Picture 1 is a face-identity reference only. "
        "Copy facial structure, hair, eyes, and skin tone. "
        "Ignore clothes, pose, props, and background. "
        "Follow the user's shot exactly. "
        "If they ask for a full body, draw a full figure with normal proportions "
        "(head about one-seventh of height). Never a giant head on a tiny body. "
        "One image, no inset photos, no collage."
    ),
    "same_character_new_outfit": (
        "Picture 1 is a face-identity reference. Keep the same person. "
        "Outfit, pose, and setting come from the user's request. "
        "Normal human proportions. One image, no inset photos."
    ),
    "new_character_same_design": (
        "Picture 1 is a DESIGN reference, not an identity lock. "
        "Borrow palette, garment construction, and rendering. "
        "Invent a new face and a new person. "
        "Follow the user's shot. One full figure, no inset photo, no collage."
    ),
    "new_character_same_face_vibe": (
        "Picture 1 suggests facial vibe and art direction only. "
        "Do not clone the person. Normal proportions. One image, no inset photos."
    ),
}
CHARACTER_SYSTEM = ""

VISION_CROP_FOR_MODE = {
    "same_character": "auto_face",
    "same_character_new_outfit": "auto_face",
    "new_character_same_design": "portrait",
    "new_character_same_face_vibe": "auto_face",
}

VISION_ALIGN = 32

DETAIL_PX = {
    "low": 256,
    "medium": 512,
    "high": 1024,
    "max": 1280,
}

MODE_RECIPES = {
    "same_character": (
        "Keep only the facial identity from Picture 1 "
        "(same face, hair, eyes, skin). "
        "Do not copy clothing, pose, props, or background. "
        "Normal full-body proportions if the shot is full body — "
        "no bobblehead, no close-up unless asked"
    ),
    "same_character_new_outfit": (
        "Keep only the facial identity from Picture 1. "
        "Wardrobe, pose, and setting come from the user's text, not the photo"
    ),
    "new_character_same_design": (
        "a brand new original character inspired by Picture 1. Keep the "
        "design language — silhouette, palette, outfit construction, and "
        "rendering style — but invent a different face, different hair, "
        "and a distinct identity. Do not copy the reference face. "
        "One image only: no inset photograph, no split layout"
    ),
    "new_character_same_face_vibe": (
        "a new original character that shares the facial vibe and art "
        "direction of Picture 1 without being the same person. Change "
        "enough features that it reads as a sibling or variant, not a clone"
    ),
}


def _krea2_template(system_text: str) -> str:
    system_text = (system_text or "").strip()
    return (
        "<|im_start|>system\n"
        f"{system_text}<|im_end|>\n"
        "<|im_start|>user\n{}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _crop_to_mask(image: torch.Tensor, mask: torch.Tensor | None, padding: float = 0.06) -> torch.Tensor:
    """Crop an NHWC image to the mask bbox and white out the background."""
    if mask is None:
        return image
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)
    elif mask.dim() == 4:
        mask = mask.reshape(-1, mask.shape[-2], mask.shape[-1])

    h, w = image.shape[1], image.shape[2]
    if mask.shape[-2:] != (h, w):
        resized = comfy.utils.common_upscale(mask.unsqueeze(1), w, h, "bilinear", "disabled")
        mask = resized[:, 0]

    presence = mask > 0.5
    if not bool(presence.any()):
        return image

    rows = torch.where(presence[0].any(dim=1))[0]
    cols = torch.where(presence[0].any(dim=0))[0]
    y0, y1 = int(rows[0].item()), int(rows[-1].item()) + 1
    x0, x1 = int(cols[0].item()), int(cols[-1].item()) + 1
    pad_y = round((y1 - y0) * padding)
    pad_x = round((x1 - x0) * padding)
    y0, y1 = max(0, y0 - pad_y), min(h, y1 + pad_y)
    x0, x1 = max(0, x0 - pad_x), min(w, x1 + pad_x)

    alpha = presence.to(dtype=image.dtype).unsqueeze(-1)
    if alpha.shape[0] != image.shape[0]:
        alpha = alpha[:1].expand(image.shape[0], -1, -1, -1)
    cleaned = image * alpha + (1.0 - alpha)
    return cleaned[:, y0:y1, x0:x1, :]


def _scale_longest(image_nchw: torch.Tensor, longest: int) -> torch.Tensor:
    _, _, h, w = image_nchw.shape
    scale = longest / max(h, w)
    out_w = max(VISION_ALIGN, int(round(w * scale / VISION_ALIGN) * VISION_ALIGN))
    out_h = max(VISION_ALIGN, int(round(h * scale / VISION_ALIGN) * VISION_ALIGN))
    return comfy.utils.common_upscale(image_nchw, out_w, out_h, "area", "disabled")


def _prepare_vision(image: torch.Tensor, mask: torch.Tensor | None, detail: str) -> torch.Tensor:
    cropped = _crop_to_mask(image, mask)
    nchw = cropped.movedim(-1, 1)
    scaled = _scale_longest(nchw, DETAIL_PX.get(detail, 1024))
    return scaled.movedim(1, -1)[:, :, :, :3]


IDENTITY_MODES = {"same_character", "same_character_new_outfit"}

COMPOSITION = (
    "Single image only: one figure, empty studio background, "
    "no inset photograph, no thumbnail, no split panel, no collage, "
    "no character-sheet grid."
)


def _assemble_user_text(mode: str, prompt: str, style_prompt: str = "") -> str:
    recipe = MODE_RECIPES[mode]
    raw = (prompt or "").strip()
    body = raw.replace("character sheet", "standing figure").replace("character-sheet", "standing figure")
    body = body or "full-body standing figure, plain studio"
    style_prompt = (style_prompt or "").strip()
    if style_prompt:
        body = f"{body}. Render in this visual style: {style_prompt}"
    pads = "<|vision_start|><|image_pad|><|vision_end|>"
    return (
        f"Requested image: {body}. {COMPOSITION}\n"
        f"How to use the reference: {recipe}.\n"
        f"Picture 1: {pads}"
    )


def _system_for_mode(mode: str, user_system: str | None) -> str:
    wanted = MODE_SYSTEMS.get(mode, MODE_SYSTEMS["same_character"])
    text = (user_system or "").strip()
    if not text or text.startswith("Picture 1"):
        return wanted
    return text


def _fp8_vision_error(exc: BaseException) -> BaseException:
    text = str(exc)
    if isinstance(exc, NotImplementedError) and "Float8" in text:
        err = RuntimeError(
            "Krea 2 character reference needs the Qwen3-VL vision tower, which "
            "does not run on an FP8 text encoder. Load a bf16/fp16 or INT8 ConvRot "
            "qwen3vl_4b checkpoint in CLIPLoader with type set to 'krea2'. "
            "FP8 encoders only work for text-only prompts."
        )
        err.__cause__ = exc
        return err
    return exc


class Krea2CharacterPrompt:
    """Build a ready-to-edit scene prompt for the character reference encoder."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (list(MODE_RECIPES.keys()), {"default": "new_character_same_design"}),
                "scene": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": True,
                    "default": "standing in a rainy neon alley at night, three-quarter view, cinematic lighting",
                }),
                "character_notes": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Optional extras: age, outfit change, expression, camera.",
                }),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "build"
    CATEGORY = "Krea2/CharacterRef"
    DESCRIPTION = (
        "Writes a scene prompt that pairs with Krea 2 Character Reference Encode. "
        "The encoder adds the identity/style recipe; this node only authors the scene."
    )

    def build(self, mode, scene, character_notes):
        chunks = [scene.strip()]
        notes = character_notes.strip()
        if notes:
            chunks.append(notes)
        hint = {
            "same_character": "Keep the same person from the reference.",
            "same_character_new_outfit": "Keep the same person; change the clothes.",
            "new_character_same_design": "Invent a new character using the reference as a design sheet.",
            "new_character_same_face_vibe": "Invent a related-looking character, not a clone.",
        }[mode]
        prompt = " ".join(c for c in chunks if c)
        prompt = f"{prompt}. {hint}" if prompt else hint
        return (prompt,)


class Krea2CharacterReferenceEncode:
    """Encode a character image + prompt into Krea 2 conditioning."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {
                    "tooltip": "CLIPLoader with type = krea2. Use a bf16/fp16 or INT8 ConvRot Qwen3-VL-4B encoder.",
                }),
                "character": ("IMAGE", {
                    "tooltip": "Portrait or full-body shot of the source character. Cleaner crops lock identity more tightly.",
                }),
                "prompt": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": True,
                    "default": "full-body standing figure, plain studio background",
                    "tooltip": "What to generate: pose, scene, outfit changes, camera.",
                }),
                "mode": (list(MODE_RECIPES.keys()), {
                    "default": "new_character_same_design",
                    "tooltip": "same_character keeps the person. new_character_* invents someone new from the design.",
                }),
                "identity_detail": (list(DETAIL_PX.keys()), {
                    "default": "medium",
                    "tooltip": "Vision resolution for the character crop.",
                }),
                "vision_crop": (["auto", "auto_face", "face", "portrait", "full", "mask_or_auto"], {
                    "default": "auto",
                    "tooltip": "auto follows the mode (face lock vs design).",
                }),
            },
            "optional": {
                "character_mask": ("MASK", {
                    "tooltip": "Optional subject mask. Crops to the person and whites out the background before encoding.",
                }),
                "style_prompt": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": True,
                    "default": "",
                    "tooltip": "Optional text-only rendering style, e.g. '2D comic illustration, inked linework, cel shading'.",
                }),
                "system_prompt": ("STRING", {
                    "multiline": True,
                    "default": CHARACTER_SYSTEM,
                    "tooltip": "System instruction for Qwen3-VL. Leave blank for mode default.",
                }),
                "print_prompt": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Print the assembled user text (with Picture N placeholders) to the ComfyUI console.",
                }),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "assembled_prompt")
    FUNCTION = "encode"
    CATEGORY = "Krea2/CharacterRef"
    DESCRIPTION = (
        "Takes one character image and builds Krea 2 conditioning through Qwen3-VL vision tokens. "
        "Optional style_prompt adds text-only rendering guidance."
    )

    def encode(
        self,
        clip,
        character,
        prompt,
        mode,
        identity_detail,
        vision_crop="auto",
        character_mask=None,
        style_prompt="",
        system_prompt=CHARACTER_SYSTEM,
        print_prompt=False,
    ):
        crop_key = VISION_CROP_FOR_MODE.get(mode, "auto_face") if vision_crop == "auto" else vision_crop
        src = character
        if crop_key != "full":
            box = resolve_box(character, character_mask, crop_key)
            src = crop_pixels(character[:, :, :, :3], box)
        images_vl = [_prepare_vision(src, None if crop_key != "full" else character_mask, identity_detail)]

        user_text = _assemble_user_text(mode, prompt, style_prompt)
        system_prompt = _system_for_mode(mode, system_prompt)
        if print_prompt:
            print(f"[Krea2CharacterReferenceEncode]\nsystem: {system_prompt}\n{user_text}\n")

        template = _krea2_template(system_prompt)
        try:
            tokens = clip.tokenize(
                user_text,
                images=images_vl,
                llama_template=template,
            )
            cond = clip.encode_from_tokens_scheduled(tokens)
        except Exception as exc:
            raise _fp8_vision_error(exc)

        debug_text = f"system:\n{system_prompt}\n\nuser:\n{user_text}"
        return (cond, debug_text)


class Krea2CharacterReferenceSimple:
    """One-box node: character image in, conditioning out, minimal knobs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "character": ("IMAGE",),
                "prompt": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": True,
                    "default": "the character as a new original design, full body, standing, character concept art",
                }),
                "keep_same_person": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "On = restage this exact character. Off = invent a new character using the image as a design reference.",
                }),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "Krea2/CharacterRef"
    DESCRIPTION = (
        "Minimal Krea 2 character-reference encoder. Off = new character from "
        "the reference design. On = same person, new prompt."
    )

    def encode(self, clip, character, prompt, keep_same_person):
        mode = "same_character" if keep_same_person else "new_character_same_design"
        detail = "high" if keep_same_person else "medium"
        cond, _ = Krea2CharacterReferenceEncode().encode(
            clip=clip,
            character=character,
            prompt=prompt,
            mode=mode,
            identity_detail=detail,
        )
        return (cond,)


_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")

_DEFAULT_CAMERA_PROMPT = (
    "Eye-level photograph. The camera is at the subject's eye level and level, "
    "pointing straight at the subject; they meet the lens directly, natural proportions. "
    "The subject is square on to the camera, facing it directly, 3 meters from the camera, "
    "centered in the frame, framed as the whole figure with room around them. Shot with a 35mm lens."
)

_SLOT_DEFINITIONS = [
    {
        "slot": "char_1",
        "num": "1",
        "token": "CharToken_Ref1",
        "fallback": "the first person",
        "eng": ["Picture 1", "Pic 1", "Character 1", "Char 1", "Person 1", "Image 1", "Slot 1", "Subject 1", "subject A", "person A", "@1"],
    },
    {
        "slot": "char_2",
        "num": "2",
        "token": "CharToken_Ref2",
        "fallback": "the second person",
        "eng": ["Picture 2", "Pic 2", "Character 2", "Char 2", "Person 2", "Image 2", "Slot 2", "Subject 2", "a second person", "the second person", "second person", "subject B", "person B", "@2"],
    },
    {
        "slot": "char_3",
        "num": "3",
        "token": "CharToken_Ref3",
        "fallback": "the third person",
        "eng": ["Picture 3", "Pic 3", "Character 3", "Char 3", "Person 3", "Image 3", "Slot 3", "Subject 3", "a third person", "the third person", "third person", "another person", "subject C", "person C", "@3"],
    },
    {
        "slot": "char_4",
        "num": "4",
        "token": "CharToken_Ref4",
        "fallback": "the fourth person",
        "eng": ["Picture 4", "Pic 4", "Character 4", "Char 4", "Person 4", "Image 4", "Slot 4", "Subject 4", "a fourth person", "the fourth person", "fourth person", "subject D", "person D", "@4"],
    },
    {
        "slot": "background",
        "num": "5",
        "token": "BgToken_Ref5",
        "fallback": "the scene environment",
        "eng": ["Picture 5", "Pic 5", "Background Picture", "Background Ref", "@5", "@bg"],
    },
]


def _gtx_translate_ko_to_en(text: str) -> str:
    """Optional Korean -> English fallback translation when non-ASCII Hangul input is passed."""
    if not text or not _HANGUL_RE.search(text):
        return text
    try:
        url = (
            "https://translate.googleapis.com/translate_a/single"
            "?client=gtx&sl=ko&tl=en&dt=t&q=" + urllib.parse.quote(text)
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        translated = "".join(seg[0] for seg in (data[0] or []) if seg and seg[0])
        return translated.strip() or text
    except Exception as exc:
        print(f"[Krea2MultiCharacter] Translation fallback (kept original): {exc}", flush=True)
        return text


def _extract_inline_aliases(text: str):
    """Parse inline custom aliases ([1=Elena], [bg=Cafe]) and slot DNA anchors ([1_dna=...]) and strip tags."""
    custom_eng: dict[str, list[str]] = {"1": [], "2": [], "3": [], "4": [], "5": []}
    slot_dna: dict[str, str] = {}

    def _collect_dna(m: re.Match) -> str:
        snum = m.group(1).strip()
        desc = m.group(2).strip()
        if desc and snum in ("1", "2", "3", "4"):
            slot_dna[snum] = desc
        return ""

    def _collect(m: re.Match) -> str:
        key_raw = m.group(1).strip().lower()
        alias = m.group(2).strip()
        slot_num = "5" if key_raw in ("bg", "background", "5") else key_raw
        if alias and slot_num in custom_eng:
            custom_eng[slot_num].append(alias)
        return ""

    cleaned = re.sub(r"\[\s*([1-4])_dna\s*=\s*([^\]]+?)\s*\]", _collect_dna, text, flags=re.I)
    cleaned = re.sub(r"\[\s*([1-5]|bg|background)\s*=\s*([^\]]+?)\s*\]", _collect, cleaned, flags=re.I)
    return cleaned.strip(), custom_eng, slot_dna


def _translate_and_bind_aliases(
    text: str,
    slot_to_pic: dict[str, str],
    extra_eng: dict[str, list[str]] | None = None,
    slot_dna: dict[str, str] | None = None,
) -> str:
    """Protect character aliases, translate if needed, then bind to active Picture N slots."""
    if not text or not text.strip():
        return ""

    protected = text.strip()
    extra_eng = extra_eng or {}

    for sdef in _SLOT_DEFINITIONS:
        snum = sdef["num"]
        token = sdef["token"]
        eng_list = sorted(set(sdef["eng"] + extra_eng.get(snum, [])), key=len, reverse=True)
        if eng_list:
            eng_pat = re.compile(
                r"(?<![A-Za-z0-9_])(?:"
                + "|".join(re.escape(w) for w in eng_list)
                + r")(?![A-Za-z0-9_])",
                flags=re.I,
            )
            protected = eng_pat.sub(token, protected)

    translated = _gtx_translate_ko_to_en(protected)

    for sdef in _SLOT_DEFINITIONS:
        target = slot_to_pic.get(sdef["slot"]) or sdef["fallback"]
        tok_pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(sdef["token"]) + r"(?![A-Za-z0-9_])", flags=re.I)
        dna_anchor = (slot_dna or {}).get(sdef["num"], "").strip()
        if sdef["slot"] in slot_to_pic and dna_anchor:
            translated, n_rep = tok_pat.subn(f"{target} ({dna_anchor})", translated, count=1)
            if n_rep:
                translated = tok_pat.sub(target, translated)
        else:
            translated = tok_pat.sub(target, translated)

    return translated


_IDENTITY_TAP_WEIGHTS = [0.85, 0.85, 0.9, 0.9, 1.0, 1.0, 1.25, 3.0, 5.8, 1.4, 4.8, 1.15]
_IDENTITY_TAP_WEIGHTS_HYBRID = [0.95, 0.95, 1.0, 1.0, 1.0, 1.05, 1.15, 1.75, 2.1, 1.1, 1.8, 1.05]
_IDENTITY_TAP_WEIGHTS_ANIME = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.25, 1.5, 1.0, 1.35, 1.0]


def _detect_style_tier(raw_style: str, translated_style: str) -> str:
    combined = f"{raw_style or ''} {translated_style or ''}".lower()
    if any(k in combined for k in ("semi-real", "semi real", "hybrid", "2.5d")):
        return "hybrid"
    if any(k in combined for k in ("2d", "anime", "manga", "cel-shad", "cel shad", "cartoon", "comic", "illustration")):
        return "anime"
    return "photoreal"


def _sanitize_scene_for_characters(text: str, has_chars: bool, style_tier: str) -> str:
    out = (text or "").strip()
    if not out:
        return ""
    if has_chars:
        out = re.sub(
            r"\b(?:empty\s+(?:property|room|bedroom|living room|kitchen|bathroom|washroom|restroom|hallway|entrance|yard|alley|street|shopfront|cafe|courtyard|garden|pathway|office|warehouse|scene)|nobody|no humans|no people)\b",
            "",
            out,
            flags=re.I,
        )
    if style_tier != "photoreal":
        out = re.sub(
            r"\b(?:(?:realistic|authentic)\s+)?(?:architectural\s+)?photography\b",
            "",
            out,
            flags=re.I,
        )
        out = re.sub(
            r"\b(?:exterior|interior)\s+(?:daytime\s+|coastal\s+)?photography\b",
            "",
            out,
            flags=re.I,
        )
        out = re.sub(
            r"\b(?:photorealistic|crisp\s+textural\s+details|8k\s+resolution|8k)\b",
            "",
            out,
            flags=re.I,
        )
    out = re.sub(r"\s*,\s*(?:,\s*)+", ", ", out)
    out = re.sub(r"\s*,\s*([.!?])", r"\1", out)
    out = re.sub(r"([.!?])\s*,\s*", r"\1 ", out)
    out = re.sub(r"^[,\s]+|[,\s]+$", "", out)
    out = re.sub(r"\s{2,}", " ", out)
    return out.strip()


def _rebalance_identity_taps(conditioning, weights=None):
    """Boost deep Qwen3-VL detail/identity taps (7, 8, 10) with RMS renormalization."""
    tap_weights = weights or _IDENTITY_TAP_WEIGHTS
    out = []
    n = len(tap_weights)
    for cond_tensor, extras in conditioning:
        if not torch.is_tensor(cond_tensor) or cond_tensor.shape[-1] % n != 0:
            out.append([cond_tensor, dict(extras)])
            continue
        orig_dtype = cond_tensor.dtype
        f = cond_tensor.float()
        dim = tuple(range(1, f.dim()))
        ref_rms = f.pow(2).mean(dim=dim).sqrt()
        f = f.view(*f.shape[:-1], n, f.shape[-1] // n)
        gains = torch.tensor(tap_weights, dtype=f.dtype, device=f.device)
        f = (f * gains.view(*([1] * (f.dim() - 2)), n, 1)).reshape(*cond_tensor.shape)
        cur_rms = f.pow(2).mean(dim=dim).sqrt().clamp_min(1e-8)
        f = f * (ref_rms / cur_rms).view(-1, *([1] * (f.dim() - 1)))
        out.append([f.to(orig_dtype), dict(extras)])
    return out


def _smart_character_crop(img: torch.Tensor, keep_clothing: bool) -> torch.Tensor:
    """Smart crop to eliminate noisy side/bottom background while keeping full head & high face+outfit detail."""
    if not keep_clothing:
        try:
            box = resolve_box(img, None, "auto_face")
            return crop_pixels(img[:, :, :, :3], box)
        except Exception:
            return img

    try:
        fx0, fy0, fx1, fy1 = resolve_box(img, None, "auto_face")
        fw = max(fx1 - fx0, 0.04)
        fh = max(fy1 - fy0, 0.04)
        if fh >= 0.35:
            return img
        fcx = 0.5 * (fx0 + fx1)
        bx0 = max(0.0, fcx - 2.35 * fw)
        by0 = max(0.0, fy0 - 0.55 * fh)
        bx1 = min(1.0, fcx + 2.35 * fw)
        by1 = min(1.0, fy1 + 4.8 * fh)
        if (bx1 - bx0) >= 0.15 and (by1 - by0) >= 0.15:
            return crop_pixels(img[:, :, :, :3], (bx0, by0, bx1, by1))
    except Exception:
        pass
    return img


def _image_token_rows(data) -> int:
    from comfy.text_encoders import qwen_vl

    _, grid = qwen_vl.process_qwen2vl_images(
        data,
        patch_size=16,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    return int(torch.prod(torch.tensor(grid)).item()) // 4


def _vision_spans_after_strip(tok_pairs) -> list[tuple[int, int]]:
    spans = []
    rows = 0
    template_end = -1
    count_im_start = 0
    ids = []
    for v in tok_pairs:
        elem = v[0]
        if isinstance(elem, dict):
            n = _image_token_rows(elem["data"])
            spans.append((rows, rows + n))
            ids.append(None)
            rows += n
        else:
            tid = int(elem) if not torch.is_tensor(elem) else -1
            if tid == 151644 and count_im_start < 2:
                template_end = rows
                count_im_start += 1
            ids.append(tid)
            rows += 1
    if template_end >= 0 and len(ids) > (template_end + 3):
        if ids[template_end + 1] == 872 and ids[template_end + 2] == 198:
            template_end += 3
    template_end = max(template_end, 0)
    return [(max(s - template_end, 0), e - template_end) for s, e in spans if e > template_end]


def _soften_hybrid_vision_spans(conditioning, spans: list[tuple[int, int]], num_chars: int, strength: float = 0.75):
    """Soften per-span channel photoreal variance so 2.5D hybrid stays stylistically uniform across all characters."""
    if not spans or num_chars <= 0:
        return conditioning
    char_spans = spans[:num_chars]
    out = []
    for cond_tensor, extras in conditioning:
        if not torch.is_tensor(cond_tensor) or cond_tensor.shape[-1] % 12 != 0:
            out.append([cond_tensor, dict(extras)])
            continue
        orig_dtype = cond_tensor.dtype
        b, seq, fused = cond_tensor.shape
        z = cond_tensor.float().reshape(b, seq, 12, fused // 12).clone()
        for start, end in char_spans:
            end = min(end, seq)
            if end <= start:
                continue
            span = z[:, start:end]
            mu = span.mean(dim=1, keepdim=True)
            sigma = span.std(dim=1, keepdim=True).clamp_min(1e-6)
            whitened = (span - mu) / sigma
            z[:, start:end] = strength * span + (1.0 - strength) * whitened
        out.append([z.reshape(b, seq, fused).to(orig_dtype), dict(extras)])
    return out


def _is_closeup_framing(action_text: str, cam_text: str) -> bool:
    """Detect whether the shot is a tight close-up/headshot (avoid padding head refs in close-ups)."""
    combined = f"{action_text or ''} {cam_text or ''}".strip()
    if not combined:
        return False
    if re.search(r"\b(?:full[- ]?body|wide[- ]?angle|wide\s+shot|long\s+shot|establishing\s+shot|from\s+head\s+to\s+toe)\b", combined, re.I):
        return False
    return bool(
        re.search(
            r"(?<!no\s)(?<!nor\s)(?<!without\s)\b(?:extreme\s+close[- ]?up|close[- ]?up\s+(?:shot|portrait|face|of\s+(?:her|his|their)\s+face)|headshot|bust\s+shot)\b",
            combined,
            re.I,
        )
    )


def _prepare_headless_garment(image: torch.Tensor, bg_val: float = 0.97) -> torch.Tensor:
    """Extract clean garment-only reference by removing background and erasing original faces/heads."""
    from .factory import _remove_bg_white

    img_rgb = image[:1, :, :, :3].detach().cpu().float().clamp(0.0, 1.0)
    boxes = detect_face_boxes(img_rgb)
    cleaned = _remove_bg_white(img_rgb, bg_val=bg_val).clone()
    if not boxes:
        return cleaned
    _, h, w, _ = cleaned.shape
    for x0, y0, x1, y1 in boxes:
        bw = max(x1 - x0, 1e-4)
        bh = max(y1 - y0, 1e-4)
        xa = max(0, int(round((x0 - 0.35 * bw) * w)))
        xb = min(w, int(round((x1 + 0.35 * bw) * w)))
        ya = max(0, int(round((y0 - 0.60 * bh) * h)))
        yb = min(h, int(round((y1 + 0.08 * bh) * h)))
        if xb > xa and yb > ya:
            cleaned[:, ya:yb, xa:xb, :] = float(bg_val)
    return cleaned


def _encode_multi_detailer_positive(
    clip,
    detail_prompt: str,
    hero_bases: list[torch.Tensor],
    style_tier: str,
):
    """Encode headshot-grounded conditioning (no reference_latents) for FaceDetailer/EyesDetailer/USDU."""
    if not hero_bases:
        tokens = clip.tokenize(detail_prompt or "", llama_template=KREA2_TEMPLATE)
        return clip.encode_from_tokens_scheduled(tokens)
    try:
        pads = "<|vision_start|><|image_pad|><|vision_end|>"
        images_vl = [_prepare_vision(hb, None, "high") for hb in hero_bases]
        ref_lines = [
            f"Picture {i + 1} (character {i + 1} facial identity reference): {pads}"
            for i in range(len(hero_bases))
        ]
        user_text = (
            "Reference Images:\n"
            + "\n".join(ref_lines)
            + "\n\n"
            "Identity & Detail Rule: Keep each person's EXACT facial identity, eye shape, nose, mouth, hair, "
            "and skin tone from their matching Reference Image wherever their face appears, without altering "
            "head pose, gaze, expression, or framing. Refine crisp high-resolution skin texture, eyes, and natural surface details.\n\n"
            f"Requested Detail: {detail_prompt}"
        )
        system_text = (
            "You are an expert visual director. Maintain the exact facial identity from the reference image(s) "
            "while refining sharp skin texture, eyes, and fine details."
        )
        template = _krea2_template(system_text)
        tokens = clip.tokenize(user_text, images=images_vl, llama_template=template)
        cond = clip.encode_from_tokens_scheduled(tokens)
        if style_tier == "hybrid":
            try:
                spans = _vision_spans_after_strip(tokens["qwen3vl_4b"][0])
                cond = _soften_hybrid_vision_spans(cond, spans, len(hero_bases), strength=0.75)
            except Exception:
                pass
        tap_weights = (
            _IDENTITY_TAP_WEIGHTS_ANIME
            if style_tier == "anime"
            else _IDENTITY_TAP_WEIGHTS_HYBRID
            if style_tier == "hybrid"
            else _IDENTITY_TAP_WEIGHTS
        )
        return _rebalance_identity_taps(cond, weights=tap_weights)
    except Exception as exc:
        print(f"[Krea2MultiCharacter] Detailer vision encoding fallback (plain text): {exc}", flush=True)
        tokens = clip.tokenize(detail_prompt or "", llama_template=KREA2_TEMPLATE)
        return clip.encode_from_tokens_scheduled(tokens)


_V2_MODES = [
    "Auto (1-2 Chars V2 Pixel Lock / 3-4 Chars Qwen3-VL)",
    "Force Qwen3-VL (Legacy Multi-Slot)",
]
_OUTFIT_FUSION_MODES = [
    "[Recommended] Moodboard Fusion (Max Face Lock, Zero Conflict)",
    "[Strong] Outfit LoRA Direct (1-Char Direct Garment Clone)",
]


class Krea2MultiCharacterReferenceEncode:
    """Encode up to 4 characters (separated face headshot & garment slots) + 1 background image into Krea 2 conditioning.
    Uses Identity Edit V2 pixel-space locking for 1-2 characters when model+vae are connected, and falls back to
    Qwen3-VL multi-slot encoding for 3-4 characters or when Force Qwen3-VL is selected.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {
                    "tooltip": "CLIPLoader with type = krea2.",
                }),
                "action_prompt": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": True,
                    "default": (
                        "[1=Elena], [2=Marcus], Cinematic medium shot inside a warm sunlit modern cafe, "
                        "shallow depth of field focusing sharply on Elena and Marcus.\n"
                        "Elena (25-year-old woman) sits by the window with a relaxed warm smile, looking toward Marcus.\n"
                        "Marcus (28-year-old man) leans slightly across the wooden table holding a ceramic coffee cup.\n"
                        "Soft afternoon light filters through glass windows with creamy bokeh in the background."
                    ),
                    "tooltip": "Scene prompt supporting inline aliases ([1=Elena], [bg=Cafe], [1_dna=...]) and Picture 1..4 / Slot 1..4 references.",
                }),
                "keep_clothing": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "When only char_1..4 is wired (no face_1..4), preserve source outfit. Separate garment slots always transfer.",
                }),
                "style_prompt": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": True,
                    "default": "",
                    "tooltip": "Optional visual style override (leave blank for native photorealism, or enter e.g. '2.5D semi-realistic webtoon illustration').",
                }),
            },
            "optional": {
                "model": ("MODEL", {"tooltip": "Model input for automatic V2 Identity Edit LoRA injection (1-2 chars)."}),
                "vae": ("VAE", {"tooltip": "Krea 2 / Qwen Image VAE for V2 reference latent encoding."}),
                "target_latent": ("LATENT", {"tooltip": "Target latent for aspect-matched pixel-space fit (recommended)."}),
                "face_1": ("IMAGE", {"tooltip": "Character 1 dedicated face headshot (V2 pixel lock)."}),
                "face_2": ("IMAGE", {"tooltip": "Character 2 dedicated face headshot (V2 pixel lock)."}),
                "face_3": ("IMAGE", {"tooltip": "Character 3 dedicated face headshot."}),
                "face_4": ("IMAGE", {"tooltip": "Character 4 dedicated face headshot."}),
                "char_1": ("IMAGE", {"tooltip": "Character 1 garment reference (auto-erases original face when face_1 is wired)."}),
                "char_2": ("IMAGE", {"tooltip": "Character 2 garment reference (auto-erases original face when face_2 is wired)."}),
                "char_3": ("IMAGE", {"tooltip": "Character 3 garment reference (auto-erases original face when face_3 is wired)."}),
                "char_4": ("IMAGE", {"tooltip": "Character 4 garment reference (auto-erases original face when face_4 is wired)."}),
                "background": ("IMAGE", {"tooltip": "Optional background environment reference (Slot 5 / @bg)."}),
                "camera_prompt": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Direct link from RedNode Camera Studio 'prompt' output.",
                }),
                "v2_face_lock_mode": (_V2_MODES, {
                    "default": _V2_MODES[0],
                    "tooltip": "Auto uses Identity Edit V2 pixel locking for 1-2 characters and Qwen3-VL multi-slot for 3-4.",
                }),
                "face_lock_boost": ("FLOAT", {
                    "default": 2.2, "min": 0.5, "max": 5.0, "step": 0.1,
                    "tooltip": "V2 facial identity attention boost (recommended 1.8-2.6).",
                }),
                "identity_lora_strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05,
                    "tooltip": "V2 Identity Edit LoRA strength (default 1.0).",
                }),
                "outfit_fusion_mode": (_OUTFIT_FUSION_MODES, {
                    "default": _OUTFIT_FUSION_MODES[0],
                    "tooltip": "How dedicated garment slots transfer clothing (Moodboard Fusion recommended; Outfit LoRA for strong 1-char clone).",
                }),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "STRING", "MODEL", "CONDITIONING")
    RETURN_NAMES = ("conditioning", "assembled_prompt", "model_for_gen", "detailer_positive")
    FUNCTION = "encode"
    CATEGORY = "Krea2/CharacterRef"
    DESCRIPTION = (
        "Multi-character + Background Krea 2 encoder with separated Face Headshot & Headless Garment slots, "
        "Identity Edit V2 pixel locking (1-2 chars), headshot-grounded detailer conditioning, and Qwen3-VL 3-4 char fallback."
    )

    def encode(
        self,
        clip,
        action_prompt,
        keep_clothing=False,
        style_prompt="",
        model=None,
        vae=None,
        target_latent=None,
        face_1=None,
        face_2=None,
        face_3=None,
        face_4=None,
        char_1=None,
        char_2=None,
        char_3=None,
        char_4=None,
        background=None,
        camera_prompt=None,
        v2_face_lock_mode=_V2_MODES[0],
        face_lock_boost=2.2,
        identity_lora_strength=1.0,
        outfit_fusion_mode=_OUTFIT_FUSION_MODES[0],
        **kwargs,
    ):
        from .factory import (
            _LORA_IDENTITY_V2,
            _LORA_OUTFIT,
            _apply_lora_cached,
            _get_rednode_node,
            _prepare_hero_head_with_base,
        )

        slot_specs = [
            ("char_1", "1", "Character 1", face_1, char_1),
            ("char_2", "2", "Character 2", face_2, char_2),
            ("char_3", "3", "Character 3", face_3, char_3),
            ("char_4", "4", "Character 4", face_4, char_4),
        ]

        cleaned_action, extra_eng, slot_dna = _extract_inline_aliases(action_prompt or "")
        raw_style = (style_prompt or "").strip()
        translated_style = _gtx_translate_ko_to_en(raw_style) if raw_style else ""
        style_tier = _detect_style_tier(raw_style, translated_style)

        cam_raw = ""
        is_default_cam = True
        if camera_prompt is not None:
            cam_raw = str(camera_prompt[0] if isinstance(camera_prompt, list) and camera_prompt else camera_prompt or "").strip()
            is_default_cam = (
                not cam_raw
                or cam_raw == _DEFAULT_CAMERA_PROMPT
                or (
                    cam_raw.startswith("Eye-level photograph. The camera is at the subject's eye level")
                    and (
                        "the subject is square on to the camera" in cam_raw.lower()
                        or "facing it directly, 3 meters from the camera" in cam_raw
                        or "2.5 meters from the camera" in cam_raw
                    )
                    and cam_raw.endswith("Shot with a 35mm lens.")
                )
            )

        is_closeup = _is_closeup_framing(cleaned_action, "" if is_default_cam else cam_raw)

        active_entries = []
        for slot, snum, label, face_img, char_img in slot_specs:
            if face_img is None and char_img is None:
                continue
            face_src = face_img if face_img is not None else char_img
            hero, _, hero_base = _prepare_hero_head_with_base(
                face_src,
                crop_head=True,
                remove_bg=True,
                full_body_pad=not is_closeup,
            )
            has_garment = (
                (face_img is not None and char_img is not None)
                or (face_img is None and char_img is not None and bool(keep_clothing))
            )
            garment = _prepare_headless_garment(char_img) if (has_garment and char_img is not None) else None
            active_entries.append({
                "slot": slot,
                "num": snum,
                "label": label,
                "face_src": face_src,
                "char_src": char_img,
                "hero": hero,
                "hero_base": hero_base,
                "garment": garment,
            })

        use_v2 = (
            str(v2_face_lock_mode).startswith("Auto")
            and 1 <= len(active_entries) <= 2
            and model is not None
            and vae is not None
        )

        style_clause = f" Render in this visual style: {translated_style}." if translated_style else ""

        # PATH A: Identity Edit V2 Pixel-Space Locking (1-2 characters)
        if use_v2:
            n_chars = len(active_entries)
            slot_to_pic: dict[str, str] = {}
            if n_chars == 1:
                slot_to_pic[active_entries[0]["slot"]] = "the person"
            else:
                for idx, entry in enumerate(active_entries):
                    slot_to_pic[entry["slot"]] = f"Picture {idx + 1}"
            if background is not None:
                slot_to_pic["background"] = "the background scene"

            translated_action = _translate_and_bind_aliases(
                cleaned_action, slot_to_pic, extra_eng=extra_eng, slot_dna=slot_dna
            )
            translated_action = _sanitize_scene_for_characters(
                translated_action, has_chars=True, style_tier=style_tier
            )
            if not translated_action:
                translated_action = "The person interacting naturally in the scene"

            cam_str = ""
            if not is_default_cam:
                cam_str = _translate_and_bind_aliases(
                    cam_raw, slot_to_pic, extra_eng=extra_eng, slot_dna=slot_dna
                )

            hero_bases = [e["hero_base"] for e in active_entries]
            detail_prompt_text = f"{translated_action}.{style_clause}".strip()
            detailer_positive = _encode_multi_detailer_positive(clip, detail_prompt_text, hero_bases, style_tier)

            id_edit = _get_rednode_node("Krea2IdentityEdit")
            moodboard = _get_rednode_node("Krea2Moodboard")
            face_boost = float(face_lock_boost)
            id_lora_str = float(identity_lora_strength)

            def _build_style_rule_v2() -> str:
                if not translated_style:
                    return ""
                if style_tier == "anime":
                    return " Render in one unified 2D anime lineart and cel-shaded illustration style."
                if style_tier == "hybrid":
                    return " Render in one unified 2.5D semi-realistic digital webtoon illustration style."
                return " Render in natural photorealistic cinema photography."

            style_tail = _build_style_rule_v2()
            cam_part = f" {cam_str}" if cam_str else ""

            if n_chars == 1:
                e1 = active_entries[0]
                hero1 = e1["hero"]
                garment1 = e1["garment"]

                if garment1 is None:
                    model_for_gen = _apply_lora_cached(model, _LORA_IDENTITY_V2, id_lora_str)
                    bg_mb = None
                    if background is not None:
                        (bg_mb,) = moodboard.encode(
                            clip=clip,
                            prompt="use this exact background environment, architecture, and lighting",
                            strength=0.85,
                            image=background,
                            extract="subject",
                            position="before",
                            reference_processing="full",
                            indirect=False,
                            style_directive=True,
                            vision_px=1024,
                        )
                    v2_prompt = (
                        "ignore original clothing completely, keep the exact same face and facial identity of the person. "
                        f"{translated_action}.{cam_part}{style_clause}{style_tail}"
                    )
                    (cond,) = id_edit.encode(
                        clip=clip,
                        prompt=v2_prompt,
                        vae=vae,
                        image=hero1,
                        grounding_px=1024,
                        fuse_with=bg_mb,
                        ref_boost=face_boost,
                        target_latent=target_latent,
                        fit_mode="fit",
                        attention="default",
                        ref_position="above (centered above target)",
                        ref_position_a="above (centered above target)",
                    )
                    mode_tag = f"[V2 1-Char Pixel Lock | LoRA={id_lora_str:.2f} | boost={face_boost:.1f} | bg_mb={background is not None}]"
                else:
                    use_outfit_lora = str(outfit_fusion_mode).startswith("[Strong]") and background is None
                    if use_outfit_lora:
                        id_s = min(id_lora_str, 0.65)
                        out_s = 0.65
                        model_for_gen = _apply_lora_cached(model, _LORA_IDENTITY_V2, id_s)
                        model_for_gen = _apply_lora_cached(model_for_gen, _LORA_OUTFIT, out_s)
                        v2_prompt = (
                            "Image 1 shows the exact clothing outfit to wear; Image 2 shows the exact face and identity of the person. "
                            "ignore original clothing on the person completely, dress the person in Image 1's exact outfit. "
                            f"{translated_action}.{cam_part}{style_clause}{style_tail}, transfer the outfit"
                        )
                        (cond,) = id_edit.encode(
                            clip=clip,
                            prompt=v2_prompt,
                            vae=vae,
                            image=garment1,
                            image2=hero1,
                            grounding_px=1024,
                            grounding_px_subject=1024,
                            ref_boost=max(face_boost, 2.2),
                            ref_boost_a=1.5,
                            target_latent=target_latent,
                            fit_mode="fit",
                            isolate_refs=True,
                            attention="default",
                            ref_position="above (centered above target)",
                            ref_position_a="aligned (trained)",
                        )
                        mode_tag = f"[V2 1-Char + Outfit Dual LoRA | id={id_s:.2f}, outfit={out_s:.2f} | boost={max(face_boost, 2.2):.1f}]"
                    else:
                        model_for_gen = _apply_lora_cached(model, _LORA_IDENTITY_V2, id_lora_str)
                        (garment_mb,) = moodboard.encode(
                            clip=clip,
                            prompt="wear this exact clothing outfit, fabric pattern, cut, and color",
                            strength=1.0,
                            image=garment1,
                            extract="style",
                            position="before",
                            reference_processing="full",
                            indirect=False,
                            style_directive=True,
                            vision_px=1280,
                        )
                        v2_prompt = (
                            "keep the exact same face and facial identity of the person while wearing the referenced outfit. "
                            f"{translated_action}.{cam_part}{style_clause}{style_tail}"
                        )
                        if background is None:
                            (cond,) = id_edit.encode(
                                clip=clip,
                                prompt=v2_prompt,
                                vae=vae,
                                image=hero1,
                                grounding_px=1024,
                                fuse_with=garment_mb,
                                ref_boost=face_boost,
                                target_latent=target_latent,
                                fit_mode="fit",
                                attention="default",
                                ref_position="above (centered above target)",
                                ref_position_a="above (centered above target)",
                            )
                        else:
                            (cond,) = id_edit.encode(
                                clip=clip,
                                prompt=v2_prompt,
                                vae=vae,
                                image=background,
                                image2=hero1,
                                grounding_px=1024,
                                grounding_px_subject=1024,
                                fuse_with=garment_mb,
                                ref_boost=face_boost,
                                ref_boost_a=1.2,
                                target_latent=target_latent,
                                fit_mode="fit",
                                isolate_refs=True,
                                attention="default",
                                ref_position="above (centered above target)",
                                ref_position_a="aligned (trained)",
                            )
                        mode_tag = f"[V2 1-Char + Moodboard Outfit | LoRA={id_lora_str:.2f} | boost={face_boost:.1f} | bg={background is not None}]"
            else:
                e1, e2 = active_entries[0], active_entries[1]
                model_for_gen = _apply_lora_cached(model, _LORA_IDENTITY_V2, id_lora_str)

                mb_imgs = []
                mb_notes = []
                if e1["garment"] is not None:
                    mb_imgs.append(e1["garment"])
                    mb_notes.append("Picture 1 wears the first outfit reference")
                if e2["garment"] is not None:
                    mb_imgs.append(e2["garment"])
                    mb_notes.append("Picture 2 wears the second outfit reference")
                if background is not None:
                    mb_imgs.append(background)
                    mb_notes.append("place the scene inside the background environment reference")

                extra_mb = None
                if mb_imgs:
                    mb_prompt = "; ".join(mb_notes)
                    (extra_mb,) = moodboard.encode(
                        clip=clip,
                        prompt=mb_prompt,
                        strength=0.95 if len(mb_imgs) == 1 else 0.85,
                        image=mb_imgs[0],
                        image2=mb_imgs[1] if len(mb_imgs) >= 2 else None,
                        extract="style" if background is None else "subject",
                        position="before",
                        reference_processing="full",
                        indirect=(len(mb_imgs) >= 2),
                        style_directive=True,
                        vision_px=1024,
                    )

                v2_prompt = (
                    "Keep Picture 1's exact face and hair on Picture 1 and Picture 2's exact face and hair on Picture 2 "
                    "without blending or swapping their identities. "
                    f"{translated_action}.{cam_part}{style_clause}{style_tail}"
                )
                (cond,) = id_edit.encode(
                    clip=clip,
                    prompt=v2_prompt,
                    vae=vae,
                    image=e1["hero"],
                    image2=e2["hero"],
                    grounding_px=1024,
                    grounding_px_subject=1024,
                    fuse_with=extra_mb,
                    ref_boost=face_boost,
                    ref_boost_a=face_boost,
                    target_latent=target_latent,
                    fit_mode="fit",
                    isolate_refs=True,
                    attention="default",
                    picture_labels=True,
                    ref_position="below (centered below target)",
                    ref_position_a="above (centered above target)",
                )
                mode_tag = f"[V2 2-Char Separated Pixel Lock | LoRA={id_lora_str:.2f} | boost={face_boost:.1f} | mb_refs={len(mb_imgs)}]"

            print(
                f"[Krea2MultiCharacter] {mode_tag}\n"
                f"  Style tier: {style_tier} | is_closeup={is_closeup}\n"
                f"  Prompt: {v2_prompt[:240]}",
                flush=True,
            )
            debug_text = f"{mode_tag}\n\n{v2_prompt}"
            return (cond, debug_text, model_for_gen, detailer_positive)

        # PATH B: Qwen3-VL Multi-Slot Fallback (3-4 chars, forced Qwen3-VL, or calls without model/vae)
        pads = "<|vision_start|><|image_pad|><|vision_end|>"
        images_vl = []
        ref_lines = []
        slot_to_pic = {}
        detail = "max"

        for entry in active_entries:
            slot = entry["slot"]
            label = entry["label"]
            snum = entry["num"]
            dna_desc = slot_dna.get(snum, "").strip()

            pic_label = f"Picture {len(images_vl) + 1}"
            slot_to_pic[slot] = pic_label

            if entry["garment"] is not None and entry["face_src"] is not entry["char_src"]:
                prep_face = _prepare_vision(entry["hero_base"], None, detail)
                images_vl.append(prep_face)
                if dna_desc:
                    ref_lines.append(f"{pic_label} ({label} face identity reference — {dna_desc}): {pads}")
                else:
                    ref_lines.append(f"{pic_label} ({label} face identity reference): {pads}")

                garment_pic = f"Picture {len(images_vl) + 1}"
                prep_garm = _prepare_vision(entry["garment"], None, "high")
                images_vl.append(prep_garm)
                ref_lines.append(f"{garment_pic} ({label} outfit/clothing reference ONLY — wear this outfit on {pic_label}): {pads}")
            else:
                src_img = entry["char_src"] if (entry["char_src"] is not None and bool(keep_clothing)) else entry["face_src"]
                src = _smart_character_crop(src_img, bool(keep_clothing))
                prep = _prepare_vision(src, None, detail)
                images_vl.append(prep)
                if dna_desc:
                    ref_lines.append(f"{pic_label} ({label} reference — {dna_desc}): {pads}")
                else:
                    ref_lines.append(f"{pic_label} ({label} identity reference): {pads}")

        bg_idx = None
        if background is not None:
            prep_bg = _prepare_vision(background, None, "high")
            images_vl.append(prep_bg)
            bg_idx = len(images_vl)
            bg_label = f"Picture {bg_idx}"
            slot_to_pic["background"] = bg_label
            ref_lines.append(f"{bg_label} (Background environment reference): {pads}")

        translated_action = _translate_and_bind_aliases(
            cleaned_action, slot_to_pic, extra_eng=extra_eng, slot_dna=slot_dna
        )
        translated_action = _sanitize_scene_for_characters(
            translated_action, has_chars=bool(active_entries), style_tier=style_tier
        )
        if not translated_action:
            translated_action = "All referenced characters interacting naturally together in the scene"

        cam_str = ""
        if not is_default_cam:
            cam_str = _translate_and_bind_aliases(
                cam_raw, slot_to_pic, extra_eng=extra_eng, slot_dna=slot_dna
            )

        has_any_garment = any(e["garment"] is not None for e in active_entries)
        if active_entries:
            if keep_clothing or has_any_garment:
                identity_rule = (
                    "Identity & Wardrobe Rule: Keep each main character's EXACT facial identity, exact age, "
                    "and exact clothing/outfit design and colors from their reference photo above; "
                    "strictly preserve each character's exact hair length, hair color, hairstyle, and facial features "
                    "without cross-bleeding between characters or shortening long hair "
                    "(adapting their surface rendering to match the visual style requested below). "
                    "Completely ignore the background behind the characters in the character reference photos. "
                    "Do NOT copy the static standing pose or front-facing camera angle from the reference photos — "
                    "freely rotate camera angles, head orientation, gaze, and body posture to match the scene below."
                )
            else:
                identity_rule = (
                    "Identity Rule: Keep each main character's EXACT facial identity, exact age, "
                    "and facial features from their reference photo above; "
                    "strictly preserve each character's exact hair length, hair color, hairstyle, and facial features "
                    "without cross-bleeding between characters or shortening long hair "
                    "(adapting their surface rendering to match the visual style requested below). "
                    "Ignore clothing, pose, camera angle, and background from the reference photos."
                )
        else:
            identity_rule = ""

        char_pic_labels = [slot_to_pic[e["slot"]] for e in active_entries]
        subjects_phrase = (
            char_pic_labels[0]
            if len(char_pic_labels) == 1
            else ", ".join(char_pic_labels[:-1]) + f" and {char_pic_labels[-1]}"
            if len(char_pic_labels) > 1
            else "the characters"
        )

        style_rule = ""
        if translated_style:
            if not active_entries:
                if style_tier == "anime":
                    style_rule = (
                        "\nUniform Visual Style Rule (MANDATORY): Render the entire scene, architecture, vehicles, "
                        "and environment in one unified 2D anime lineart and flat cel-shaded illustration style."
                    )
                elif style_tier == "hybrid":
                    style_rule = (
                        "\nUniform Visual Style Rule (MANDATORY): Render the entire scene, architecture, vehicles, "
                        "and environment in ONE unified 2.5D semi-realistic digital webtoon illustration style."
                    )
                else:
                    style_rule = (
                        "\nUniform Visual Style Rule (MANDATORY): Render the entire scene, architecture, vehicles, "
                        "and environment uniformly in natural photorealistic cinema photography."
                    )
            elif style_tier == "anime":
                style_rule = (
                    f"\nUniform Visual Style Rule (MANDATORY): Render EVERY referenced character ({subjects_phrase} equally), "
                    "all clothing, vehicles, props, and the entire background environment in one unified 2D anime lineart and "
                    "flat cel-shaded illustration style. NEVER mix photorealistic skin, real-photo faces, or real-photo backgrounds into the frame."
                )
            elif style_tier == "hybrid":
                style_rule = (
                    f"\nUniform Visual Style Rule (MANDATORY): Render EVERY character ({subjects_phrase} equally), "
                    "all faces, skin, hair, clothing, vehicles, props, bystanders, and the entire background environment "
                    "in ONE unified 2.5D semi-realistic digital webtoon illustration style with dimensional painterly shading "
                    "and clean comic ink linework. NEVER render some characters as flat 2D anime and others as raw photographs — "
                    "apply the exact same 2.5D semi-realistic rendering consistency to every single person."
                )
            else:
                style_rule = (
                    f"\nUniform Visual Style Rule (MANDATORY): Render EVERY referenced character ({subjects_phrase} equally), "
                    "all clothing, vehicles, and the entire background environment uniformly in natural photorealistic cinema photography. "
                    "Do NOT mix 2D anime or cartoon elements."
                )

        bg_rule = (
            f"\nEnvironment Rule: Picture {bg_idx} is the mandatory background setting. "
            f"Place the characters naturally inside the 3D space, architecture, perspective, and lighting of Picture {bg_idx}. "
            f"Never render Picture {bg_idx} as a flat frame or poster behind them."
            if bg_idx is not None
            else ""
        )

        cam_block = f"\nCamera & Blocking: {cam_str}" if cam_str else ""
        ref_block = "Reference Images:\n" + "\n".join(ref_lines) if ref_lines else ""
        user_sections = []
        if ref_block:
            user_sections.append(ref_block)
        rule_block = (identity_rule + style_rule + bg_rule).strip()
        if rule_block:
            user_sections.append(rule_block)
        if cam_block:
            user_sections.append(cam_block.lstrip("\n"))
        user_sections.append(
            f"Requested Scene: {translated_action}.{style_clause}\n"
            "Single cohesive frame only: no split panel, no inset reference photo, no collage."
        )
        user_text = "\n\n".join(user_sections)

        if active_entries:
            system_text = (
                f"You are an expert visual director. {subjects_phrase} {'is a' if len(active_entries) == 1 else 'are'} character identity reference{'s' if len(active_entries) != 1 else ''}. "
                f"Maintain exact identity across the entire scene in one unified frame."
            )
        else:
            system_text = (
                "You are an expert visual director. Compose one unified cinematic frame matching the requested scene."
            )

        print(
            f"[Krea2MultiCharacter] [Qwen3-VL Path] Final Assembled Prompt:\n"
            f"  Active mapping: {slot_to_pic}\n"
            f"  Camera injected: {bool(cam_str)}\n"
            f"  Style tier: {style_tier}\n"
            f"  Requested Scene: {translated_action}\n"
            f"  Style: {translated_style}",
            flush=True,
        )

        tap_weights = (
            _IDENTITY_TAP_WEIGHTS_ANIME
            if style_tier == "anime"
            else _IDENTITY_TAP_WEIGHTS_HYBRID
            if style_tier == "hybrid"
            else _IDENTITY_TAP_WEIGHTS
        )

        template = _krea2_template(system_text)
        try:
            tokens = clip.tokenize(user_text, images=images_vl, llama_template=template)
            cond = clip.encode_from_tokens_scheduled(tokens)
            if style_tier == "hybrid" and active_entries:
                try:
                    spans = _vision_spans_after_strip(tokens["qwen3vl_4b"][0])
                    cond = _soften_hybrid_vision_spans(cond, spans, len(active_entries), strength=0.75)
                except Exception as span_exc:
                    print(f"[Krea2MultiCharacter] Hybrid span softening skipped: {span_exc}", flush=True)
            cond = _rebalance_identity_taps(cond, weights=tap_weights)
        except Exception as exc:
            raise _fp8_vision_error(exc)

        hero_bases = [e["hero_base"] for e in active_entries]
        detailer_positive = (
            _encode_multi_detailer_positive(clip, f"{translated_action}.{style_clause}".strip(), hero_bases, style_tier)
            if hero_bases
            else cond
        )
        debug_text = f"system:\n{system_text}\n\nuser:\n{user_text}"
        return (cond, debug_text, model, detailer_positive)

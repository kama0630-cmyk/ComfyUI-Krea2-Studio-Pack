"""Krea 2 face crop helper.

Token inject / latent pull / LoRA packing were removed. They only did
something with an identity-edit LoRA and otherwise stamped mosaics.
This node is a pass-through plus a crop preview for the encode path.
"""

from __future__ import annotations

import torch

from .crop import crop_pixels, downscale_longest, resolve_box, whiten_background


class Krea2IdentityReinforcer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "character": ("IMAGE",),
                "ref_crop": (["auto_face", "face", "portrait", "full", "mask_or_auto"], {
                    "default": "auto_face",
                    "tooltip": "Preview crop only. Encode vision_crop is what the model sees.",
                }),
            },
            "optional": {
                "conditioning": ("CONDITIONING",),
                "character_mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING", "LATENT", "IMAGE")
    RETURN_NAMES = ("model", "conditioning", "ref_latent", "ref_crop")
    FUNCTION = "apply"
    CATEGORY = "conditioning/krea2"
    DESCRIPTION = "Face-crop preview. Model and conditioning are passed through unchanged."

    def apply(
        self,
        model,
        vae,
        character,
        ref_crop,
        conditioning=None,
        character_mask=None,
        **_ignored,
    ):
        pixels = character[:, :, :, :3]
        if character_mask is not None and ref_crop in ("mask_or_auto", "full", "portrait"):
            pixels = whiten_background(pixels, character_mask)
        box = resolve_box(character, character_mask, ref_crop)
        crop = downscale_longest(crop_pixels(pixels, box), 512)
        dummy = {"samples": torch.zeros(1, 16, 1, 8, 8)}
        return (model, conditioning if conditioning is not None else [], dummy, crop)

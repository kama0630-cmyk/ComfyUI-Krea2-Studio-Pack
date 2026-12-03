"""English Studio Controllers for Krea 2 & ComfyUI workflows.

Provides fast 4-stage Preview & Polish switching, lazy execution gating, 13-preset resolution
selection, Detail Daemon sigma curve patching, and final soft-blend/grain finishing.
"""

from __future__ import annotations

import logging
import math

from comfy_execution.graph_utils import ExecutionBlocker

LOGGER = logging.getLogger("Krea2StudioPack")


class ZImageAIOController:
    """3-Mode Master Switch:
    - 1: T2I -> Empty Latent, Denoise 1.0 (0s skip I2I & Inpaint)
    - 2: I2I -> Encoded Latent from LoadImage, Denoise i2i_denoise (0s skip T2I & Inpaint)
    - 3: Inpaint -> Inpaint Latent from LoadImage + Mask, Denoise 1.0 (0s skip T2I & I2I)
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": ([
                    "1: [T2I] New Generation (Empty Canvas)",
                    "2: [I2I] Image Remix (From LoadImage)",
                    "3: [Inpaint] Mask Inpainting (From LoadImage + Mask)",
                ], {"default": "1: [T2I] New Generation (Empty Canvas)"}),
                "i2i_denoise": ("FLOAT", {"default": 0.65, "min": 0.05, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "empty_latent": ("LATENT", {"lazy": True}),
                "i2i_latent": ("LATENT", {"lazy": True}),
                "inpaint_latent": ("LATENT", {"lazy": True}),
            },
        }

    RETURN_TYPES = ("LATENT", "FLOAT")
    RETURN_NAMES = ("latent", "denoise")
    FUNCTION = "switch"
    CATEGORY = "Krea2/Studio"

    def check_lazy_status(self, mode, i2i_denoise, empty_latent=None, i2i_latent=None, inpaint_latent=None):
        if str(mode).startswith("1:"):
            return ["empty_latent"]
        if str(mode).startswith("2:"):
            return ["i2i_latent"]
        return ["inpaint_latent"]

    def switch(self, mode, i2i_denoise, empty_latent=None, i2i_latent=None, inpaint_latent=None):
        m = str(mode)
        if m.startswith("1:"):
            if empty_latent is None:
                raise ValueError("[Krea2 AIO Controller] empty_latent must be connected.")
            return (empty_latent, 1.0)
        if m.startswith("2:"):
            if i2i_latent is None:
                raise ValueError("[Krea2 AIO Controller] i2i_latent must be connected.")
            return (i2i_latent, float(i2i_denoise))
        if inpaint_latent is None:
            raise ValueError("[Krea2 AIO Controller] inpaint_latent must be connected.")
        return (inpaint_latent, 1.0)


class ZImageResolutionSelector:
    """One-click 13-preset resolution selector + custom width/height override (16-channel latent)."""

    PRESETS = {
        "Portrait 3:4 (896 x 1152)": (896, 1152),
        "Slim Vertical 9:16 (832 x 1216)": (832, 1216),
        "Full-Body Sheet 2:3 (896 x 1344)": (896, 1344),
        "Master Full-Body 2:3 (960 x 1440)": (960, 1440),
        "Tall Vertical 9:16 (768 x 1344)": (768, 1344),
        "Large Portrait 3:4 (1024 x 1344)": (1024, 1344),
        "Square 1:1 (1024 x 1024)": (1024, 1024),
        "Landscape 4:3 (1152 x 896)": (1152, 896),
        "Wide 3:2 (1216 x 832)": (1216, 832),
        "Large Landscape 4:3 (1344 x 1024)": (1344, 1024),
        "Cinematic 16:9 (1344 x 768)": (1344, 768),
        "Ultrawide 21:9 (1536 x 640)": (1536, 640),
        "Super Banner 4:1 (1600 x 400)": (1600, 400),
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": (
                    list(cls.PRESETS.keys()) + ["Custom (use custom_width / custom_height)"],
                    {"default": "Portrait 3:4 (896 x 1152)"},
                ),
                "custom_width": ("INT", {"default": 896, "min": 256, "max": 4096, "step": 16}),
                "custom_height": ("INT", {"default": 1152, "min": 256, "max": 4096, "step": 16}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 16, "step": 1}),
            }
        }

    RETURN_TYPES = ("LATENT", "INT", "INT")
    RETURN_NAMES = ("LATENT", "width", "height")
    FUNCTION = "generate"
    CATEGORY = "Krea2/Studio"

    def generate(self, preset, custom_width=896, custom_height=1152, batch_size=1):
        if "Custom" in str(preset) or preset not in self.PRESETS:
            w, h = custom_width, custom_height
        else:
            w, h = self.PRESETS[preset]

        w = max(256, (int(w) // 16) * 16)
        h = max(256, (int(h) // 16) * 16)

        import torch

        latent = torch.zeros([int(batch_size), 16, h // 8, w // 8], device="cpu")
        return ({"samples": latent}, w, h)


class ZImageGachaMasterSwitch:
    """4-Stage Fast Preview & Selective Polish Master Switch:
    - 1: Fast Preview -> Runs Stage 1 KSampler, caches image in RAM, blocks downstream detailers & save
    - 2: Instant Save -> 0s skips Stage 1 & all detailers/upscale, saves cached Stage 1 preview
    - 3: Polish & Save -> 0s skips Stage 1, routes cached preview through enabled detailers/upscaler
    - 4: External Image -> 0s skips Stage 1, routes LoadImage through enabled detailers/upscaler
    """

    _cached_image = None
    _last_mode = 1

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": ([
                    "1: [Fast Preview] Draft Roll (Skip Detailers & Save)",
                    "2: [Instant Save] Save Last Preview Directly (0s Skip)",
                    "3: [Polish & Save] Run Enabled Detailers/Upscale on Last Preview",
                    "4: [External Image] Run Enabled Detailers/Upscale on LoadImage",
                ], {"default": "1: [Fast Preview] Draft Roll (Skip Detailers & Save)"}),
            },
            "optional": {
                "live_gacha_image": ("IMAGE", {"lazy": True}),
                "external_file_image": ("IMAGE", {"lazy": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("image_for_step2", "preview_for_step1", "direct_save_image")
    FUNCTION = "switch"
    CATEGORY = "Krea2/Studio"

    @classmethod
    def IS_CHANGED(cls, mode, live_gacha_image=None, external_file_image=None):
        return float("NaN")

    def check_lazy_status(self, mode, live_gacha_image=None, external_file_image=None):
        m = str(mode)
        if m.startswith("1"):
            return ["live_gacha_image"] if live_gacha_image is None else []
        if m.startswith("4"):
            return ["external_file_image"] if external_file_image is None else []
        return []

    def switch(self, mode, live_gacha_image=None, external_file_image=None):
        m = str(mode)
        if m.startswith("1"):
            ZImageGachaMasterSwitch._last_mode = 1
            if live_gacha_image is not None:
                ZImageGachaMasterSwitch._cached_image = live_gacha_image
                LOGGER.info("[Krea2 Preview Switch] Stage 1 cached in RAM; downstream detailers/save blocked.")
                return (ExecutionBlocker(None), live_gacha_image, ExecutionBlocker(None))
            if ZImageGachaMasterSwitch._cached_image is not None:
                return (ExecutionBlocker(None), ZImageGachaMasterSwitch._cached_image, ExecutionBlocker(None))
            raise ValueError("[Krea2 Preview Switch] No Stage 1 preview image received.")

        if m.startswith("2"):
            ZImageGachaMasterSwitch._last_mode = 2
            if ZImageGachaMasterSwitch._cached_image is not None:
                LOGGER.info("[Krea2 Preview Switch] Instant Save: 0s skipping Stage 1 and detailers.")
                img = ZImageGachaMasterSwitch._cached_image
                return (ExecutionBlocker(None), img, img)
            if live_gacha_image is not None:
                ZImageGachaMasterSwitch._cached_image = live_gacha_image
                return (ExecutionBlocker(None), live_gacha_image, live_gacha_image)
            raise ValueError("[Krea2 Preview Switch] Run mode '1: [Fast Preview] Draft Roll' at least once first.")

        if m.startswith("4"):
            ZImageGachaMasterSwitch._last_mode = 4
            if external_file_image is not None:
                LOGGER.info("[Krea2 Preview Switch] External Image: 0s skipping Stage 1; routing to detailers.")
                return (external_file_image, external_file_image, external_file_image)
            raise ValueError("[Krea2 Preview Switch] Select an image in the External LoadImage node first.")

        ZImageGachaMasterSwitch._last_mode = 3
        if ZImageGachaMasterSwitch._cached_image is not None:
            LOGGER.info("[Krea2 Preview Switch] Polish & Save: 0s skipping Stage 1; routing cached preview to detailers.")
            img = ZImageGachaMasterSwitch._cached_image
            return (img, img, img)
        if live_gacha_image is not None:
            ZImageGachaMasterSwitch._cached_image = live_gacha_image
            return (live_gacha_image, live_gacha_image, live_gacha_image)
        raise ValueError("[Krea2 Preview Switch] Run mode '1: [Fast Preview] Draft Roll' at least once first.")


class ZImageFinalSaveGate:
    """Routes final output to SaveImage and A/B Comparer depending on active Preview & Polish mode."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "direct_image": ("IMAGE",),
            },
            "optional": {
                "refined_image": ("IMAGE", {"lazy": True}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("final_image",)
    FUNCTION = "route"
    CATEGORY = "Krea2/Studio"

    @classmethod
    def IS_CHANGED(cls, direct_image, refined_image=None):
        return float("NaN")

    def check_lazy_status(self, direct_image, refined_image=None):
        if ZImageGachaMasterSwitch._last_mode in (1, 2):
            return []
        return ["refined_image"] if refined_image is None else []

    def route(self, direct_image, refined_image=None):
        if ZImageGachaMasterSwitch._last_mode == 1:
            return (ExecutionBlocker(None),)
        if ZImageGachaMasterSwitch._last_mode == 2:
            return (direct_image,)
        if refined_image is not None and not isinstance(refined_image, ExecutionBlocker):
            return (refined_image,)
        return (direct_image,)


class ZImageDetailDaemonPatcher:
    """Cosine-scheduled sigma curve adjuster for micro-texture detail (skin pores, fabric, eyes)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": ("BOOLEAN", {"default": True}),
                "detail_amount": ("FLOAT", {"default": 0.22, "min": -1.0, "max": 1.5, "step": 0.01}),
                "start": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0, "step": 0.01}),
                "end": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = "Krea2/Studio"

    def patch(self, model, enabled=True, detail_amount=0.22, start=0.20, end=0.80):
        if not enabled or abs(detail_amount) < 1e-4:
            return (model,)
        m = model.clone()
        s_val = float(min(start, end))
        e_val = float(max(start, end))
        amt = float(detail_amount)

        def detail_daemon_unet_wrapper(apply_model, args):
            inp = args["input"]
            ts = args["timestep"]
            c = args["c"]
            try:
                sigma_val = float(ts.max().detach().cpu())
                if 0.0 < sigma_val <= 1.0:
                    progress = 1.0 - sigma_val
                    if s_val <= progress <= e_val and (e_val - s_val) > 1e-4:
                        mid = s_val + 0.5 * (e_val - s_val)
                        if progress <= mid:
                            t = (progress - s_val) / max(1e-6, (mid - s_val))
                            curve = 0.5 * (1.0 - math.cos(t * math.pi))
                        else:
                            t = (progress - mid) / max(1e-6, (e_val - mid))
                            curve = 0.5 * (1.0 + math.cos(t * math.pi))
                        dd_adj = curve * amt * 0.1
                        ts = ts * max(1e-5, 1.0 - dd_adj)
            except Exception:
                pass
            return apply_model(inp, ts, **c)

        m.set_model_unet_function_wrapper(detail_daemon_unet_wrapper)
        return (m,)


class ZImageQualityMaster:
    """Post-refiner finisher: optional scaling, pre-refiner soft blend, fabric sharpen, sensor grain."""

    SCALE_MAP = {
        "1.0x (Keep Current Resolution - Recommended)": 1.0,
        "1.25x (Upscale 1.25x)": 1.25,
        "1.5x (Upscale 1.5x)": 1.5,
        "2.0x (Upscale 2.0x)": 2.0,
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "target_scale": (
                    list(cls.SCALE_MAP.keys()) + ["Custom (use custom_scale)"],
                    {"default": "1.0x (Keep Current Resolution - Recommended)"},
                ),
                "custom_scale": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.05}),
                "soft_blend": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05}),
                "fabric_detail": ("FLOAT", {"default": 0.00, "min": 0.0, "max": 1.0, "step": 0.02}),
                "sensor_grain": ("FLOAT", {"default": 0.012, "min": 0.0, "max": 0.15, "step": 0.005}),
            },
            "optional": {
                "base_image_opt": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT")
    RETURN_NAMES = ("image", "final_width", "final_height")
    FUNCTION = "process"
    CATEGORY = "Krea2/Studio"

    def process(
        self,
        image,
        target_scale,
        custom_scale=1.0,
        soft_blend=0.25,
        fabric_detail=0.00,
        sensor_grain=0.012,
        base_image_opt=None,
    ):
        import torch
        import torch.nn.functional as F

        if "Custom" in str(target_scale) or target_scale not in self.SCALE_MAP:
            scale = float(custom_scale)
        else:
            scale = self.SCALE_MAP[target_scale]

        _, h, w, _ = image.shape
        target_h = (max(64, int(round(h * scale))) // 8) * 8
        target_w = (max(64, int(round(w * scale))) // 8) * 8

        out = image
        if target_h != h or target_w != w:
            permuted = image.permute(0, 3, 1, 2)
            resized = F.interpolate(permuted, size=(target_h, target_w), mode="bicubic", align_corners=False)
            out = resized.permute(0, 2, 3, 1).clamp(0.0, 1.0)

        if base_image_opt is not None and soft_blend > 0.001:
            b_perm = base_image_opt.permute(0, 3, 1, 2)
            if base_image_opt.shape[1] != target_h or base_image_opt.shape[2] != target_w:
                b_resized = F.interpolate(b_perm, size=(target_h, target_w), mode="bicubic", align_corners=False)
            else:
                b_resized = b_perm
            b_img = b_resized.permute(0, 2, 3, 1).to(out.device, dtype=out.dtype).clamp(0.0, 1.0)
            alpha = float(min(1.0, max(0.0, soft_blend)))
            out = ((1.0 - alpha) * out + alpha * b_img).clamp(0.0, 1.0)

        if fabric_detail > 0.001:
            p_out = out.permute(0, 3, 1, 2)
            blur = F.avg_pool2d(p_out, kernel_size=3, stride=1, padding=1)
            detail = p_out - blur
            p_out = p_out + detail * (fabric_detail * 0.8)
            out = p_out.permute(0, 2, 3, 1).clamp(0.0, 1.0)

        if sensor_grain > 0.001:
            noise = torch.randn_like(out) * sensor_grain
            lum = 0.299 * out[:, :, :, 0:1] + 0.587 * out[:, :, :, 1:2] + 0.114 * out[:, :, :, 2:3]
            weight = (1.0 - torch.abs(lum - 0.5) * 1.5).clamp(0.2, 1.0)
            out = (out + noise * weight).clamp(0.0, 1.0)

        return (out, target_w, target_h)

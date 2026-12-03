"""Non-destructive runtime extension for stock ComfyUI-RedNodeStudio Krea2IdentityEdit.

Adds V2 RoPE reference placement ("above", "below", "beside", "bag of features") at runtime
without modifying any files inside ComfyUI-RedNodeStudio. Idempotent and safe regardless of
ComfyUI custom-node alphabetical load order.
"""

from __future__ import annotations

import logging
import sys
import threading

LOGGER = logging.getLogger("Krea2StudioPack")

REF_POSITIONS = [
    "aligned (trained)",
    "above (centered above target)",
    "below (centered below target)",
    "beside (right of target)",
    "bag of features",
]

_TL = threading.local()
_PATCH_LOCK = threading.Lock()


def _find_identity_module(identity_cls=None):
    """Locate the loaded rednode_studio.krea2.identity module."""
    if identity_cls is not None:
        mod = sys.modules.get(getattr(identity_cls, "__module__", ""))
        if mod is not None and hasattr(mod, "Krea2IdentityEdit"):
            return mod
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if name.endswith(".krea2.identity") or name == "rednode_studio.krea2.identity":
            if hasattr(mod, "Krea2IdentityEdit"):
                return mod
    return None


def _apply_placement(ids, mode: str, state: dict, th: int, tw: int):
    """Apply V2 RoPE h/w offset placement to a single reference coordinate tensor."""
    if not mode or mode.startswith("aligned"):
        return ids
    ids = ids.clone()
    cx_target = state["cx_target"]
    if mode.startswith("above"):
        cx = (ids[..., 2].min() + ids[..., 2].max()) / 2.0
        ids[..., 2] = ids[..., 2] - cx + cx_target
        ids[..., 1] = ids[..., 1] - ids[..., 1].max() + state["y_top"]
        state["y_top"] = float(ids[..., 1].min()) - 1.0
    elif mode.startswith("below"):
        cx = (ids[..., 2].min() + ids[..., 2].max()) / 2.0
        ids[..., 2] = ids[..., 2] - cx + cx_target
        ids[..., 1] = ids[..., 1] - ids[..., 1].min() + state["y_bot"]
        state["y_bot"] = float(ids[..., 1].max()) + 1.0
    elif mode.startswith("beside"):
        ids[..., 2] = ids[..., 2] - ids[..., 2].min() + state["x0"]
        state["x0"] = float(ids[..., 2].max()) + 1.0
    elif mode.startswith("bag"):
        ids[..., 1] = (th - 1) / 2.0
        ids[..., 2] = cx_target
    else:
        raise ValueError(f"Unknown ref_position: {mode!r}")
    return ids


def _compute_progress(timesteps, transformer_options) -> float:
    import torch

    sig0 = timesteps.flatten()[0]
    ss = transformer_options.get("sample_sigmas", None) if isinstance(transformer_options, dict) else None
    if ss is not None and ss.numel() > 1:
        idx = int(torch.argmin((ss.to(sig0.device, sig0.dtype) - sig0).abs()).item())
        return idx / (ss.numel() - 1)
    return 1.0 - float(sig0)


def ensure_rednode_v2_patched(identity_cls=None) -> bool:
    """Ensure stock ComfyUI-RedNodeStudio supports V2 ref_position / ref_position_a."""
    mod = _find_identity_module(identity_cls)
    if mod is None:
        return False

    # Already patched (either by user's local fork or by this runtime hook)
    if getattr(mod, "_krea2_studio_v2_patched", False) or hasattr(mod, "REF_POSITIONS"):
        return True

    with _PATCH_LOCK:
        if getattr(mod, "_krea2_studio_v2_patched", False) or hasattr(mod, "REF_POSITIONS"):
            return True

        import comfy.conds
        import comfy.model_base
        import node_helpers
        from comfy.ldm.krea2.model import SingleStreamDiT

        # 1. Hook Krea2.extra_conds so reference_positions flows from conditioning to DiT kwargs
        orig_extra_conds = comfy.model_base.Krea2.extra_conds
        if not getattr(orig_extra_conds, "_krea2_studio_v2_wrapped", False):
            def _wrapped_extra_conds(self, **kwargs):
                out = orig_extra_conds(self, **kwargs)
                if kwargs.get("reference_latents") is not None and kwargs.get("reference_rednode"):
                    ref_positions = kwargs.get("reference_positions", None)
                    if ref_positions is not None:
                        out["ref_positions"] = comfy.conds.CONDConstant(list(ref_positions))
                return out

            _wrapped_extra_conds._krea2_studio_v2_wrapped = True
            comfy.model_base.Krea2.extra_conds = _wrapped_extra_conds

        # 2. Hook _imgids_offset inside RedNode's identity module
        orig_imgids_offset = getattr(mod, "_imgids_offset", None)
        if orig_imgids_offset is not None and not getattr(orig_imgids_offset, "_krea2_studio_v2_wrapped", False):
            def _wrapped_imgids_offset(bs, frame, gh, gw, th, tw, device):
                ids = orig_imgids_offset(bs, frame, gh, gw, th, tw, device)
                state = getattr(_TL, "state", None)
                if state is not None:
                    if state["x0"] is None:
                        state["x0"] = float(tw)
                        state["y_bot"] = float(th)
                        state["cx_target"] = (tw - 1) / 2.0
                    idx = int(frame) - 1
                    modes = state["modes"]
                    if 0 <= idx < len(modes):
                        ids = _apply_placement(ids, modes[idx], state, th, tw)
                return ids

            _wrapped_imgids_offset._krea2_studio_v2_wrapped = True
            mod._imgids_offset = _wrapped_imgids_offset

        # 3. Hook SingleStreamDiT._forward to populate thread-local placement state for this call
        orig_forward = SingleStreamDiT._forward
        if not getattr(orig_forward, "_krea2_studio_v2_wrapped", False):
            def _wrapped_forward(self, x, timesteps, context, attention_mask=None, *_drift, **kwargs):
                ref_positions = kwargs.get("ref_positions", None)
                ref_latents = kwargs.get("ref_latents", None)
                active = bool(ref_positions and ref_latents and kwargs.get("ref_rednode", False))
                if not active:
                    return orig_forward(self, x, timesteps, context, attention_mask, *_drift, **kwargs)

                n_src = len(ref_latents)
                scene_timing = kwargs.get("ref_scene_timing", None)
                if scene_timing and n_src > 1:
                    prog = _compute_progress(timesteps, kwargs.get("transformer_options", {}))
                    if not (float(scene_timing[0]) <= prog <= float(scene_timing[1])):
                        n_src -= 1
                modes = list(ref_positions)
                pos_modes = ["aligned (trained)"] * max(0, n_src - len(modes)) + modes[-n_src:]
                prev_state = getattr(_TL, "state", None)
                _TL.state = {
                    "modes": pos_modes,
                    "x0": None,
                    "y_top": -1.0,
                    "y_bot": None,
                    "cx_target": None,
                }
                try:
                    return orig_forward(self, x, timesteps, context, attention_mask, *_drift, **kwargs)
                finally:
                    _TL.state = prev_state

            _wrapped_forward._krea2_studio_v2_wrapped = True
            SingleStreamDiT._forward = _wrapped_forward

        # 4. Wrap Krea2IdentityEdit.encode + INPUT_TYPES to accept ref_position / ref_position_a
        id_cls = getattr(mod, "Krea2IdentityEdit", None)
        if id_cls is not None:
            orig_input_types = id_cls.INPUT_TYPES
            if not getattr(orig_input_types, "_krea2_studio_v2_wrapped", False):
                def _wrapped_input_types():
                    spec = orig_input_types()
                    opt = spec.setdefault("optional", {})
                    if "ref_position" not in opt:
                        opt["ref_position"] = (REF_POSITIONS, {
                            "default": REF_POSITIONS[0],
                            "tooltip": "V2 placement for LAST (subject) ref: aligned, above, below, beside, or bag of features.",
                        })
                    if "ref_position_a" not in opt:
                        opt["ref_position_a"] = (REF_POSITIONS, {
                            "default": REF_POSITIONS[0],
                            "tooltip": "V2 placement for FIRST (scene) ref in two-ref edits.",
                        })
                    return spec

                _wrapped_input_types._krea2_studio_v2_wrapped = True
                id_cls.INPUT_TYPES = staticmethod(_wrapped_input_types)

            orig_encode = id_cls.encode
            if not getattr(orig_encode, "_krea2_studio_v2_wrapped", False):
                def _wrapped_encode(self, *args, **kwargs):
                    ref_position = kwargs.pop("ref_position", REF_POSITIONS[0])
                    ref_position_a = kwargs.pop("ref_position_a", REF_POSITIONS[0])
                    result = orig_encode(self, *args, **kwargs)
                    if (
                        (ref_position and ref_position != REF_POSITIONS[0])
                        or (ref_position_a and ref_position_a != REF_POSITIONS[0])
                    ):
                        cond = result[0]
                        if cond and isinstance(cond[0], (list, tuple)) and len(cond[0]) >= 2:
                            ref_latents = cond[0][1].get("reference_latents") or []
                            if ref_latents:
                                pos_list = [ref_position_a] * (len(ref_latents) - 1) + [ref_position]
                                cond = node_helpers.conditioning_set_values(cond, {"reference_positions": pos_list})
                                return (cond,) + tuple(result[1:])
                    return result

                _wrapped_encode._krea2_studio_v2_wrapped = True
                id_cls.encode = _wrapped_encode

        mod.REF_POSITIONS = REF_POSITIONS
        mod._krea2_studio_v2_patched = True
        LOGGER.info("[Krea2StudioPack] Runtime V2 RoPE placement patch attached to ComfyUI-RedNodeStudio.")
        return True


def ensure_sageattention_safe_fallback() -> bool:
    """Wrap KJNodes PathchSageAttentionKJ.patch so systems without sageattention fall back cleanly."""
    cls = None
    core_nodes = sys.modules.get("nodes")
    if core_nodes is not None:
        cls = getattr(core_nodes, "NODE_CLASS_MAPPINGS", {}).get("PathchSageAttentionKJ")
    if cls is None:
        for mod in list(sys.modules.values()):
            if mod is None:
                continue
            cand = getattr(mod, "PathchSageAttentionKJ", None)
            if isinstance(cand, type) and hasattr(cand, "patch"):
                cls = cand
                break
    if cls is None or getattr(cls, "_krea2_studio_safe_wrapped", False):
        return cls is not None

    orig_patch = cls.patch

    def _safe_patch(self, model, *args, **kwargs):
        try:
            return orig_patch(self, model, *args, **kwargs)
        except Exception as exc:
            LOGGER.warning(
                "[Krea2StudioPack] SageAttention unavailable (%s); falling back to default PyTorch attention.",
                exc,
            )
            return (model,)

    _safe_patch._krea2_studio_safe_wrapped = True
    cls.patch = _safe_patch
    cls._krea2_studio_safe_wrapped = True
    return True


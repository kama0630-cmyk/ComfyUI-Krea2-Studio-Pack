"""Krea 2 attention identity assist.

Caches face-crop K/V at t=0, then lets target *image* queries read that
memory inside selected DiT blocks. Text tokens stay on the stock path so
the prompt does not get face-K/V dumped into it.

Use next to Character Reference Encode, not instead of it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange

import comfy.ldm.common_dit
import comfy.utils
from comfy.ldm.flux.layers import timestep_embedding
from comfy.ldm.flux.math import apply_rope
from comfy.ldm.modules.attention import optimized_attention_masked

from .crop import crop_pixels, downscale_longest, resolve_box

_PATCH_ORIGINAL_ATTR = "_krea2_charref_attn_assist_original_forward"
_RUN_SIG_EPS = 1e-6


def _unwrap_original_forward(fn):
    seen = set()
    cur = fn
    while id(cur) not in seen and hasattr(cur, _PATCH_ORIGINAL_ATTR):
        seen.add(id(cur))
        cur = getattr(cur, _PATCH_ORIGINAL_ATTR)
    return cur


def _mark_wrapped_forward(fn, original_fn):
    setattr(fn, _PATCH_ORIGINAL_ATTR, original_fn)
    return fn


def _parse_blocks(text, max_blocks):
    out = set()
    for part in str(text).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            try:
                a, b = [int(v) for v in part.split("-", 1)]
            except Exception:
                continue
            lo, hi = sorted((a, b))
            out.update(i for i in range(lo, hi + 1) if 0 <= i < max_blocks)
        else:
            try:
                i = int(part)
            except Exception:
                continue
            if 0 <= i < max_blocks:
                out.add(i)
    return sorted(out)


def _as_4d(latent):
    if latent.ndim == 5:
        b, c, t, h, w = latent.shape
        return latent.reshape(b * t, c, h, w)
    return latent


def _img_token_len(dit, x):
    h, w = int(x.shape[-2]), int(x.shape[-1])
    ph = int(getattr(dit, "patch", 2) or 2)
    nh = (h + ph - 1) // ph
    nw = (w + ph - 1) // ph
    return nh * nw


def _match_ref_batch(t, batch):
    if t.shape[0] == batch:
        return t
    return comfy.utils.repeat_to_batch_size(t, batch, dim=0)


def _rms_match(ref_out, base_out, eps=1e-6):
    dims = tuple(range(1, ref_out.ndim))
    rr = ref_out.float().pow(2).mean(dim=dims, keepdim=True).sqrt().clamp_min(eps)
    br = base_out.float().pow(2).mean(dim=dims, keepdim=True).sqrt().clamp_min(eps)
    return ref_out * (br / rr).to(ref_out.dtype)


def _attention_capture(attn, x, freqs, transformer_options):
    q = attn.wq(x)
    k = attn.wk(x)
    v = attn.wv(x)
    gate = attn.gate(x)
    q = rearrange(q, "B L (H D) -> B H L D", H=attn.heads)
    k = rearrange(k, "B L (H D) -> B H L D", H=attn.kvheads)
    v = rearrange(v, "B L (H D) -> B H L D", H=attn.kvheads)
    q, k = attn.qknorm(q, k)
    if freqs is not None:
        q, k = apply_rope(q, k, freqs)
    kc, vc = k.detach(), v.detach()
    if attn.kvheads != attn.heads:
        rep = attn.heads // attn.kvheads
        kl = k.repeat_interleave(rep, dim=1)
        vl = v.repeat_interleave(rep, dim=1)
    else:
        kl, vl = k, v
    out = optimized_attention_masked(
        q, kl, vl, attn.heads, mask=None, skip_reshape=True,
        transformer_options=transformer_options,
    )
    return attn.wo(out * F.sigmoid(gate)), (kc, vc)


def _block_capture(block, x, vec, freqs, transformer_options):
    prescale, preshift, pregate, postscale, postshift, postgate = block.mod(vec)
    attn_in = (1 + prescale) * block.prenorm(x) + preshift
    attn_out, kv = _attention_capture(block.attn, attn_in, freqs, transformer_options)
    x = x + pregate * attn_out
    x = x + postgate * block.mlp((1 + postscale) * block.postnorm(x) + postshift)
    return x, kv


def _precompute_reference_kv(dit, ref_latent, bs, timesteps, device, dtype, transformer_options, selected):
    enabled = set(selected)
    ref = _as_4d(ref_latent).to(device=device, dtype=dtype)
    ref = comfy.utils.repeat_to_batch_size(ref, bs)
    ref = comfy.ldm.common_dit.pad_to_patch_size(ref, (dit.patch, dit.patch))
    tokens, pos, _, _ = dit.process_img(ref, index=1)
    h = dit.first(tokens)

    t0_steps = torch.zeros((bs,), device=device, dtype=timesteps.dtype)
    t0 = dit.tmlp(timestep_embedding(t0_steps, dit.tdim).unsqueeze(1).to(h.dtype))
    vec0 = dit.tproj(t0)
    freqs = dit.pe_embedder(pos)

    cache = {}
    for i, block in enumerate(dit.blocks):
        local = transformer_options.copy()
        local["block_index"] = i
        local["block_type"] = "single"
        local["total_blocks"] = len(dit.blocks)
        patches = dict(local.get("patches", {}))
        patches.pop("attn1_patch", None)
        patches.pop("attn1_output_patch", None)
        local["patches"] = patches
        h, kv = _block_capture(block, h, vec0, freqs, local)
        if i in enabled:
            k, v = kv
            cache[i] = (k.detach().cpu(), v.detach().cpu())
    return cache


def _start_new_run_if_needed(state, timesteps):
    try:
        sigma = float(timesteps.max())
    except Exception:
        sigma = None
    last = state.get("last_sigma")
    if sigma is not None and (last is None or sigma > last + _RUN_SIG_EPS):
        state["active"] = None
        state["caches"].clear()
        state["run"] += 1
    if sigma is not None:
        state["last_sigma"] = sigma
    return sigma


def _blend(out_base, out_ref, strength, blend_mode):
    s = float(strength)
    if blend_mode == "replace":
        alpha = max(0.0, min(1.0, s))
        return out_base * (1.0 - alpha) + out_ref * alpha
    if blend_mode == "add":
        return out_base + s * out_ref
    return out_base + s * (out_ref - out_base)


def _to_blc(out, heads, seq):
    """Attention out → B L C so it can multiply the gate."""
    if out.ndim == 3:
        return out
    if out.ndim == 4 and out.shape[2] == seq:
        return rearrange(out, "B H L D -> B L (H D)")
    if out.ndim == 4 and out.shape[1] == seq:
        return rearrange(out, "B L H D -> B L (H D)")
    return out.reshape(out.shape[0], seq, -1)


def _arm_patch(model, ref_latent, strength, blocks, normalize_reference, blend_mode, debug):
    m = model.clone()
    dit = m.get_model_object("diffusion_model")
    if not hasattr(dit, "blocks") or not hasattr(dit, "process_img"):
        raise RuntimeError("Krea2 Attention Identity Assist: MODEL does not look like Krea 2.")

    selected = _parse_blocks(blocks, len(dit.blocks))
    if not selected or float(strength) == 0.0:
        return m, selected

    ref_latent = m.model.process_latent_in(ref_latent).detach().cpu()
    base_forward = _unwrap_original_forward(dit.forward)
    state = {
        "active": None,
        "caches": {},
        "last_sigma": None,
        "run": 0,
        "img_len": 0,
        "txt_len": 0,
    }
    signature = (
        tuple(selected),
        tuple(ref_latent.shape),
        round(float(strength), 6),
        bool(normalize_reference),
        str(blend_mode),
    )

    def cache_key(x):
        bs = x.shape[0] * (x.shape[2] if x.ndim == 5 else 1)
        return (bs, str(x.device), str(x.dtype), signature)

    def diffusion_forward(x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
        sigma = _start_new_run_if_needed(state, timesteps)
        state["img_len"] = _img_token_len(dit, x)
        try:
            state["txt_len"] = int(context.shape[1]) if context is not None and context.ndim >= 2 else 0
        except Exception:
            state["txt_len"] = 0
        key = cache_key(x)
        kv = state["caches"].get(key)
        if kv is None:
            if debug:
                print(f"[Krea2 Attn Assist] cache MISS run={state['run']} sigma={sigma} blocks={selected} img_len={state['img_len']}")
            with torch.inference_mode():
                kv = _precompute_reference_kv(
                    dit, ref_latent, key[0], timesteps, x.device, x.dtype,
                    transformer_options, selected,
                )
            state["caches"][key] = kv
        old = state["active"]
        state["active"] = kv
        try:
            return base_forward(
                x, timesteps, context, attention_mask=attention_mask,
                ref_latents=ref_latents, transformer_options=transformer_options,
                **kwargs,
            )
        finally:
            state["active"] = old

    diffusion_forward = _mark_wrapped_forward(diffusion_forward, base_forward)
    m.add_object_patch("diffusion_model.forward", diffusion_forward)

    for block_idx in selected:
        block = dit.blocks[block_idx]
        attn = block.attn
        fallback = _unwrap_original_forward(attn.forward)

        def make_attn_forward(attn_obj, idx, fallback_forward):
            def patched_attn_forward(x, freqs=None, mask=None, transformer_options={}):
                cache = state["active"]
                if cache is None or idx not in cache:
                    return fallback_forward(x, freqs, mask, transformer_options=transformer_options)

                transformer_patches = transformer_options.get("patches", {})
                extra_options = transformer_options.copy()

                q = attn_obj.wq(x)
                k = attn_obj.wk(x)
                v = attn_obj.wv(x)
                gate = attn_obj.gate(x)
                q = rearrange(q, "B L (H D) -> B H L D", H=attn_obj.heads)
                k = rearrange(k, "B L (H D) -> B H L D", H=attn_obj.kvheads)
                v = rearrange(v, "B L (H D) -> B H L D", H=attn_obj.kvheads)
                q, k = attn_obj.qknorm(q, k)

                if "block_index" in transformer_options and "attn1_patch" in transformer_patches:
                    for p in transformer_patches["attn1_patch"]:
                        outp = p(q, k, v, pe=freqs, attn_mask=mask, extra_options=extra_options)
                        q = outp.get("q", q)
                        k = outp.get("k", k)
                        v = outp.get("v", v)
                        freqs = outp.get("pe", freqs)
                        mask = outp.get("attn_mask", mask)

                if freqs is not None:
                    q, k = apply_rope(q, k, freqs)

                if attn_obj.kvheads != attn_obj.heads:
                    rep = attn_obj.heads // attn_obj.kvheads
                    kl = k.repeat_interleave(rep, dim=1)
                    vl = v.repeat_interleave(rep, dim=1)
                else:
                    kl, vl = k, v

                out_base = optimized_attention_masked(
                    q, kl, vl, attn_obj.heads, mask=mask, skip_reshape=True,
                    transformer_options=transformer_options,
                )

                rk, rv = cache[idx]
                rk = _match_ref_batch(rk.to(q.device, q.dtype), q.shape[0])
                rv = _match_ref_batch(rv.to(q.device, v.dtype), q.shape[0])
                if attn_obj.kvheads != attn_obj.heads:
                    rep = attn_obj.heads // attn_obj.kvheads
                    rk = rk.repeat_interleave(rep, dim=1)
                    rv = rv.repeat_interleave(rep, dim=1)

                # q is B H L D. wo() / gate expect B L C.
                seq = q.shape[2]
                spatial = int(state.get("img_len") or 0)
                txt_len = int(state.get("txt_len") or 0)
                if 0 < txt_len < seq:
                    tail = seq - txt_len
                elif 0 < spatial <= seq:
                    tail = spatial
                else:
                    tail = seq
                tail = max(1, min(int(tail), seq))
                q_ref = q[:, :, seq - tail:]

                out_ref = optimized_attention_masked(
                    q_ref, rk, rv, attn_obj.heads, mask=None, skip_reshape=True,
                    transformer_options=transformer_options,
                )
                out_base = _to_blc(out_base, attn_obj.heads, seq)
                out_ref = _to_blc(out_ref, attn_obj.heads, tail)
                n = min(tail, out_base.shape[1], out_ref.shape[1])
                base_slice = out_base[:, seq - n:, :]
                out_ref = out_ref[:, -n:, :]
                if base_slice.shape[-1] != out_ref.shape[-1]:
                    c = min(base_slice.shape[-1], out_ref.shape[-1])
                    base_slice = base_slice[..., :c]
                    out_ref = out_ref[..., :c]

                if normalize_reference:
                    out_ref = _rms_match(out_ref, base_slice)

                blended = _blend(base_slice, out_ref, strength, blend_mode)
                out = out_base.clone()
                out[:, seq - n:, :blended.shape[-1]] = blended

                if "block_index" in transformer_options and "attn1_output_patch" in transformer_patches:
                    for p in transformer_patches["attn1_output_patch"]:
                        out = p(out, extra_options)
                return attn_obj.wo(out * F.sigmoid(gate))
            return _mark_wrapped_forward(patched_attn_forward, fallback_forward)

        m.add_object_patch(
            f"diffusion_model.blocks.{block_idx}.attn.forward",
            make_attn_forward(attn, block_idx, fallback),
        )

    return m, selected


class Krea2AttentionIdentityAssist:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "character": ("IMAGE",),
                "ref_crop": (["auto_face", "face", "portrait", "full", "mask_or_auto"], {
                    "default": "auto_face",
                }),
                "strength": ("FLOAT", {
                    "default": 0.30, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "delta 0.25-0.40 is the useful band. add at 0.7 burns late blocks.",
                }),
                "blocks": ("STRING", {
                    "default": "6,8,9,10,11",
                    "multiline": False,
                    "tooltip": "Mid blocks only. 17+ and especially 19+ reprint/burn the crop.",
                }),
                "blend_mode": (["delta", "replace", "add"], {
                    "default": "delta",
                    "tooltip": "delta = base + s*(ref-base). Safer than add.",
                }),
                "normalize_reference": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "character_mask": ("MASK",),
                "debug": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("MODEL", "IMAGE", "STRING")
    RETURN_NAMES = ("model", "ref_crop", "info")
    FUNCTION = "apply"
    CATEGORY = "conditioning/krea2/experimental"
    DESCRIPTION = (
        "Face-crop K/V assist for Krea 2. Blends only image-token queries so "
        "text tokens keep the prompt. Keep Character Reference Encode as the main path."
    )

    def apply(
        self, model, vae, character, ref_crop="auto_face", strength=0.30,
        blocks="6,8,9,10,11", blend_mode="delta", normalize_reference=True,
        character_mask=None, debug=False,
    ):
        pixels = character[:, :, :, :3].clamp(0, 1)
        box = resolve_box(character, character_mask, ref_crop)
        crop = downscale_longest(crop_pixels(pixels, box), 512)
        latent = vae.encode(crop)
        if isinstance(latent, dict):
            latent = latent.get("samples", latent)
        if not isinstance(latent, torch.Tensor):
            raise RuntimeError("Krea2 Attention Identity Assist: VAE encode did not return a tensor.")
        latent = latent.detach().cpu()

        patched, selected = _arm_patch(
            model, latent, strength, blocks, normalize_reference, blend_mode, debug,
        )
        info = (
            f"Krea2 Attention Identity Assist | crop={ref_crop} box="
            f"{tuple(round(float(v), 4) for v in box)} | crop_shape={tuple(crop.shape)} | "
            f"latent={tuple(latent.shape)} | blocks={selected} | strength={float(strength):.3f} | "
            f"blend={blend_mode} | normalize={bool(normalize_reference)} | image_queries_only=1"
        )
        if debug:
            print("[Krea2 Attn Assist] " + info)
        return (patched, crop, info)

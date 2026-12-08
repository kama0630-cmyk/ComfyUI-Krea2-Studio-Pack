# Krea 2 All-in-One Character & Multi-Character Studio Pack (v2.0 — LED Cockpit, SeedVR2 2K & Clean 4-Zone Bus)

> **v2.0 Major Release** — Works on any **12GB+ VRAM GPU**: run quantized **INT8** Krea 2 models on 12GB cards, or full-precision **BF16 / FP16** checkpoints on **16GB / 24GB / 32GB+** GPUs. Tested and verified on **NVIDIA RTX 3080 Ti (12GB VRAM)**. Zero personal paths, zero missing-file errors (`Zone 4–5` & casting slots start bypassed by default), 11-loader 1-click auto-download, and automatic `SageAttention` fallback.

This pack includes **3 complete `v2.0` production workflows** sharing one unified LED Cockpit & SeedVR2 architecture:

### Included Workflows (`v2.0`)
1. **`Krea2_MultiChar_Studio_v2.0.json`** — **Multi-Character Face/Outfit Separation & V2 Pixel Lock**
   - Connect up to **4 characters** with dedicated **Face Headshot (`face_1..4`)** and **Garment (`char_1..4`)** inputs + optional **Background (`Slot 5`)**.
   - **Auto Engine Routing**:
     - **1–2 Characters**: Automatically enables **Identity Edit V2 pixel-space locking** + **RedNode Moodboard** outfit & background fusion.
     - **3–4 Characters**: Automatically switches to **Qwen3-VL multi-slot encoding** with identity-tap rebalancing.
   - **Auto Headless Garment Prep & Clean Bus Isolation**: Original faces in garment references are erased automatically; `#201` sends face-grounded conditioning to `4-1/4-2`, while `#203` switches to text-only `clean_positive` so `4-3..4-5` never bleed faces into hands or feet.
   - **Inline Aliases & DNA Anchors**: Write `[1=Hana], [2=Mina], [bg=Station]` or `[1_dna=...]` directly in `action_prompt`.

![Multi-Character Face & Outfit Separation Proof](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack/main/assets/showcase_1_multichar_proof.png)

2. **`Krea2_Character_Factory_v2.0.json`** — **4-Mode Character Sheet, Wardrobe Transfer & Hybrid Style Studio**
   - **Mode 1 (Pure T2I)**: Keep Slot 1 & Slot 3 bypassed to generate new characters with Identity/Outfit LoRAs automatically OFF.
   - **Mode 2 (V2 Face Lock)**: Connect `face_ref_1` (+ optional `face_ref_2`). Auto face crop + optional BRIA RMBG cutout + symmetric `above` RoPE placement restages portraits seamlessly into full-body scenes or **2.5D semi-realistic webtoon illustrations**.
   - **Mode 3 (Outfit Transfer Only)**: Bypass `face_ref_1`, connect `outfit_ref` to transfer garments onto a new character.
   - **Mode 4 (Face Lock + Outfit Transfer)**: Connect both! Choose **RedNode Moodboard Fusion** (recommended, zero LoRA collision) or **Dual-LoRA** (auto-capped at `0.65`).
   - **Auto-Sync Resolution & Clean Bus**: Changing `framing_preset` updates `Krea2StudioResolutionSelector` automatically; `clean_positive` isolates `4-3..4-5`.

![Character Factory 4-Mode Proof](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack/main/assets/showcase_2_factory_proof.png)

3. **`Krea2_Pro_Studio_v2.0.json`** — **Fast T2I / I2I / Inpaint Studio + Seed Variance & SeedVR2 2K**
   - Clean 1-click switching between T2I, I2I, and Mask Inpaint + **`[1-B] Seed Variance`** (breaks 8-step Turbo repetition at 0s cost) + 5-slot `FaceDetailer` hub + **`Zone 5-1/5-2 SeedVR2 3B INT8`** (`1.0x` super-sampling in ~8.5s, or toggle `5-2` ON for full **2K**).

![Stage 1 Draft vs SeedVR2 2K Proof](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack/main/assets/showcase_3_pro_ab_proof.png)

---

## Step A (`WHICH`) vs. Step B (`WHEN`) — 1-Click LED Cockpit
Every workflow uses two clean switch panels plus custom `Krea2Studio*` LED widgets (`web/krea2_studio_cockpit.js`):
* **Step A · `WHICH` Tools (`Fast Groups Bypasser`)**: Toggle `1-B` (Seed Variance), `Zone 4-1..4-5` (Selective Detailers including an optional custom anatomy slot in `4-5`), `Zone 5-1` (SeedVR2 1.0x Super-Sampling), or `Zone 5-2` (Keep 2K) ON in 1 click.
* **Step B · `WHEN` to Run (`Krea2StudioPreviewPolishSwitch`)**:
  1. **`1: [Fast Preview] Draft Roll`** — Generates fast 8-step Stage 1 drafts cached in RAM & `ComfyUI/temp/` (recoverable until restart!).
  2. **`2: [Instant Save]`** — Saves your cached Stage 1 preview in `0.00s` without re-running KSampler or detailers.
  3. **`3: [Polish & Save]`** — `0.00s` skips Stage 1 and runs **only** the `Zone 4` / `Zone 5` tools you equipped in Step A.
  4. **`4: [External Image]`** — Load an external image in `LoadImage`, equip desired detailers or SeedVR2, and run.

![Visual Quick-Start & Reference Tips Guide](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack/main/assets/showcase_4_ref_tips_guide.png)

---

## Installation & Models (1-Click ComfyUI-Manager / Registry)
* **ComfyUI-Manager**: Search for **`Krea 2 Studio Pack`** (or click **`Install Missing Custom Nodes`** after dropping any workflow JSON), or run `comfy node install krea2-studio-pack`.
* **11-Loader Auto-Download**: Every optional loader embeds `properties.models` for 1-click download inside ComfyUI, or run `python download_optional_models.py --group all`.
* **Core Engine (Model-Agnostic)**: Defaults to official [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2) `krea2_turbo_int8_convrot.safetensors` + `qwen3vl_4b_int8_convrot.safetensors` (`type: krea2`) + `qwen_image_vae.safetensors`. Freely swap to any Krea 2 INT8/BF16/FP16 checkpoint and drop LoRAs into the empty `Power Lora Loader`!
* **Important Text Encoder Note**: Do **not** use an FP8 Qwen3-VL text encoder for image-reference nodes (raises a `Float8` vision-tower error). Use **INT8 ConvRot** or **BF16 / FP16**.
* **Core Reference LoRAs** (`models/loras/krea2/`): `krea2_identity_edit_v2_r128.safetensors` (Hugging Face `conradlocke/krea2-identity-edit`) & `krea_outfittransfer.safetensors` (Hugging Face `AliveAi/Krea-2-Edit-Outfit-Transfer`).
* **Optional Zone 4–5**: `sam_vit_b_01ec64.pth`, YOLO bbox detectors, `seedvr2_3b_int8_convrot.safetensors`, `seedvr2_ema_vae_fp16.safetensors`, optional BRIA RMBG 1.4 `model.onnx`.

**Full Source & Docs:** https://github.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack | **Credits:** RedNodeAI, lbouaraba, conradlocke, AliveAi, Comfy-Org, rgthree, ltdrdata, kijai.

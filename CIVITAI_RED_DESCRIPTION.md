# Krea 2 All-in-One Character & Multi-Character Studio Pack (V2 Face Lock + Outfit Transfer + 3D Camera + 4-Stage Fast Preview & Polish)

> **v1.0.5 Release — Production-Ready All-in-One Studio** — Works on any **12GB+ VRAM GPU**: run quantized **INT8** Krea 2 models on 12GB cards, or full-precision **BF16 / FP16** checkpoints on **16GB / 24GB / 32GB+** GPUs. Zero personal paths, zero missing-file errors (`Zone 2-B` & all optional loaders ship bypassed by default), and auto `SageAttention` compatibility fallback.

This pack includes **3 complete production workflows** sharing one unified studio architecture:

### Included Workflows
1. **`Krea2_MultiChar_Reference_Studio_EN.json`** — **Multi-Character Face/Outfit Separation & V2 Pixel Lock**
   - Connect up to **4 characters** with dedicated **Face Headshot (`face_1..4`)** and **Garment (`char_1..4`)** inputs + optional **Background (`Slot 5`)**.
   - **Auto Engine Routing**:
     - **1-2 Characters**: Automatically enables **Identity Edit V2 pixel-space locking** + **RedNode Moodboard** outfit & background fusion.
     - **3-4 Characters**: Automatically switches to **Qwen3-VL multi-slot encoding** with identity-tap rebalancing.
   - **Auto Headless Garment Prep**: When both `face_N` and `char_N` are connected, original faces in the garment reference are automatically erased so they never bleed into the scene.
   - **Inline Aliases & DNA Anchors**: Write `[1=Claire], [2=Ken], [bg=Cafe]` or `[1_dna=26-year-old woman with honey-blonde hair]` directly in `action_prompt`.

![Multi-Character Face & Outfit Separation Proof](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack/main/assets/showcase_1_multichar_proof.png)

2. **`Krea2_Character_Factory_Studio_EN.json`** — **4-Mode Character Sheet & Wardrobe Factory**
   - **Mode 1 (Pure T2I)**: Bypass Slot 1 & Slot 3 to generate new characters with Identity/Outfit LoRAs automatically OFF.
   - **Mode 2 (V2 Face Lock)**: Connect `face_ref_1` (+ optional `face_ref_2`). Uses auto face crop + optional BRIA RMBG cutout + symmetric `above` RoPE placement so close-up portraits restage cleanly into full-body poses or 3-view turnaround sheets.
   - **Mode 3 (Outfit Transfer Only)**: Bypass `face_ref_1`, connect `outfit_ref` to transfer garments onto a new character.
   - **Mode 4 (Face Lock + Outfit Transfer)**: Connect both! Choose **RedNode Moodboard Fusion** (recommended, zero LoRA collision) or **Dual-LoRA** (auto-capped at `0.65` with `isolate_refs=True`).
   - **Auto-Sync Resolution**: Changing `framing_preset` automatically updates `ZImageResolutionSelector`!

![Character Factory 4-Mode Proof](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack/main/assets/showcase_2_factory_proof.png)

3. **`Krea2_Uncensored_Pro_Studio_EN.json`** — **Fast T2I / I2I / Inpaint Studio**
   - Clean 1-click switching between T2I, I2I, and Mask Inpaint + 5-part `FaceDetailer` + 1.5x Tile Refiner. `Zone 2-B` (`LoadImage` + `VAEEncode` + `VAEEncodeForInpaint`) ships **bypassed by default** so Pure T2I runs with zero errors even without `example.png`.

![4-Stage Fast Preview & Polish Before/After Proof](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack/main/assets/showcase_3_pro_ab_proof.png)

---

## Recommended Starting Path (New to Krea 2?)
1. **Start with `Uncensored Pro Studio`**: Verify base T2I generation, `Fast Preview`, and selective detailers first.
2. **Move to `Character Factory Studio`**: Load 1 headshot (`Slot 1`) and/or 1 outfit photo (`Slot 3`) to lock a single character across poses and outfits.
3. **Scale up to `Multi-Char Reference Studio`**: Direct 2–4 characters with separated face/garment slots and background references (`Face 1` ships bypassed by default — unbypass with `Ctrl+B` after loading a portrait).

---

## Step A (WHICH) vs. Step B (WHEN) — 4-Stage Fast Preview & Polish
Every workflow uses two clean switch panels in Zone 3:
* **Step A · `WHICH` Tools (`Fast Groups Bypasser`)**: Toggle `Zone 2-B` (External Image / I2I / Inpaint), `Zone 4-0..4-5` (SAM / Face / Eyes / Hands / Feet / Intimate Detailers), or `Zone 5` (1.5x Upscale) ON together with their loaders in 1 click. All optional loaders start bypassed.
* **Step B · `WHEN` to Run (`4-Stage Preview & Polish Switch`)**:
  1. **`1: [Fast Preview] Draft Roll`** — Generates fast 8-step Stage 1 previews cached in RAM while blocking downstream detailers & disk saving.
  2. **`2: [Instant Save]`** — Saves your cached Stage 1 preview in `0.00s` without re-running KSampler or detailers.
  3. **`3: [Polish & Save]`** — `0.00s` skips Stage 1 and runs **only** the `Zone 4-0..4-5` detailers or `Zone 5` 1.5x Upscale you equipped in Step A.
  4. **`4: [External Image]`** — Toggle `Zone 2-B` **ON** in Step A, load an external image in `LoadImage`, equip desired detailers, and run.

---

## Reference Tips & Likeness Best Practices
- **Multi-Ethnicity & Outfit Fidelity**: Works cleanly across diverse ethnicities, hairstyles, and garments. Pair clear front/3/4 face portraits with full unobstructed outfit photos (`keep_clothing=True` in Multi-Char when using garment slots).
- **Face Reference Quality**: Avoid sunglasses, extreme side profiles, heavy cast shadows, or tiny low-res faces in crowded photos — those can fail auto face-cropping or reduce likeness.
- **Prompt Flexibility**: Keep `face_boost` around `1.8 - 2.4` so Identity V2 holds facial likeness without stiffening full-body motion, seating, or camera angles. Keep Face/Eye `FaceDetailer` denoise low (`0.12 - 0.18`) to preserve original facial features.

![Multi-Ethnicity Reference Tips & Compatibility Guide](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack/main/assets/showcase_4_ref_tips_guide.png)

---

## Installation

### Option 1 — ComfyUI-Manager / Comfy Registry (1-Click, Recommended)
- **ComfyUI-Manager**: Search for **`Krea 2 Studio Pack`** (or click **`Install Missing Custom Nodes`** after dropping any workflow JSON onto ComfyUI).
- **Comfy CLI**: `comfy node install krea2-studio-pack`

### Option 2 — GitHub + Community Node Packs
Install our custom node pack from GitHub + the 6 standard ComfyUI Manager packs:
1. **This Pack (Required)**: https://github.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack
   - Includes `Krea2MultiCharacterReferenceEncode`, `Krea2CharacterFactoryEncode`, all Studio Controllers, and a **non-destructive runtime V2 RoPE patch** for `ComfyUI-RedNodeStudio`.
2. **ComfyUI-RedNodeStudio**: https://github.com/RedNodeAI/ComfyUI-RedNodeStudio
3. **rgthree-comfy**: https://github.com/rgthree/rgthree-comfy
4. **ComfyUI-Impact-Pack** + **ComfyUI-Impact-Subpack**: https://github.com/ltdrdata/ComfyUI-Impact-Pack
5. **ComfyUI-KJNodes**: https://github.com/kijai/ComfyUI-KJNodes
6. **ComfyUI_UltimateSDUpscale**: https://github.com/ssitu/ComfyUI_UltimateSDUpscale
7. **ComfyUI-Easy-Use**: https://github.com/yolain/ComfyUI-Easy-Use

---

## Models & Hardware Setup

### Core Engine (Required — Model-Agnostic)
- **Diffusion Model** (`models/diffusion_models/`): **Any Krea 2 diffusion model** (official Krea 2 or any community fine-tune).
  - Use **INT8 / quantized** checkpoints on **12GB VRAM GPUs**, or full-precision **BF16 / FP16** checkpoints on **16GB / 24GB / 32GB+ GPUs**. Simply select your checkpoint in Zone 1 `UNETLoader`.
- **Text Encoder** (`models/text_encoders/`): Any **Qwen3-VL-4B** encoder in **INT8 ConvRot** or **BF16 / FP16** (`CLIPLoader` type = `krea2`). Do **not** use FP8 CLIP for image-reference nodes (raises a `Float8` vision-tower error).
- **VAE** (`models/vae/`): `qwen_image_vae.safetensors`

### Core Reference LoRAs (Required for Multi-Char V2 & Character Factory)
Place inside `ComfyUI/models/loras/krea2/` (or anywhere in `models/loras/`):
- `krea2_identity_edit_v2_r128.safetensors` — https://huggingface.co/conradlocke/krea2-identity-edit
- `krea_outfittransfer.safetensors` — https://huggingface.co/AliveAi/Krea-2-Edit-Outfit-Transfer

### Detailers, Upscaler & Optional Add-ons (For Zone 4-5)
- `sam_vit_b_01ec64.pth` (`models/sams/`)
- `face_yolov8m.pt`, `Eyeful_v2-Paired.pt`, `hand_yolov8s.pt`, `foot-yolov8x-v20.pt`, `vagina-v4.2.pt` (`models/ultralytics/bbox/`)
- `RealESRGAN_x2.pth` (`models/upscale_models/`) — https://github.com/xinntao/Real-ESRGAN
- *(Optional)* BRIA RMBG 1.4 `model.onnx` (`models/rmbg/model.onnx`) + `onnxruntime` for clean background cutout in Character Factory.
- *(Optional)* RedNode 3D Camera LoRAs (https://civitai.red/models/2937168) if using Zone 1's bypassed 3D Camera LoRA loader.
- **Custom LoRAs**: Zone 1 `Power Lora Loader` ships empty (zero missing-file errors) — freely drop in any Krea 2 LoRAs of your choice!

---

## Credits
Built on top of open-source contributions from **RedNodeAI** (`ComfyUI-RedNodeStudio`), **lbouaraba** (`comfyui-krea2edit`), **conradlocke**, **AliveAi**, **rgthree**, **ltdrdata**, **kijai**, **ssitu**, and **yolain**.

# Krea 2 All-in-One Character & Multi-Character Studio Pack (V2 Face Lock + Outfit Transfer + 3D Camera + 4-Stage Gacha)

> **100% Full-Featured English Release** — No stripped features, no broken personal paths, tested on **12GB VRAM (RTX 3080 Ti)** with `KreaNoct V6B INT8` + `SageAttention`.

This pack includes **3 complete production workflows** sharing one unified studio architecture:

### Included Workflows
1. **`Krea2_MultiChar_Reference_Studio_EN.json`** — **Multi-Character Face/Outfit Separation & V2 Pixel Lock**
   - Connect up to **4 characters** with dedicated **Face Headshot (`face_1..4`)** and **Garment (`char_1..4`)** inputs + optional **Background (`Slot 5`)**.
   - **Auto Engine Routing**:
     - **1-2 Characters**: Automatically enables **Identity Edit V2 pixel-space locking** + **RedNode Moodboard** outfit & background fusion.
     - **3-4 Characters**: Automatically switches to **Qwen3-VL multi-slot encoding** with identity-tap rebalancing.
   - **Auto Headless Garment Prep**: When both `face_N` and `char_N` are connected, original faces in the garment reference are automatically erased so they never bleed into the scene.
   - **Inline Aliases & DNA Anchors**: Write `[1=Elena], [2=Marcus], [bg=Cafe]` or `[1_dna=tall woman with silver hair]` directly in `action_prompt`.

2. **`Krea2_Character_Factory_Studio_EN.json`** — **4-Mode Character Sheet & Wardrobe Factory**
   - **Mode 1 (Pure T2I)**: Bypass Slot 1 & Slot 3 to generate new characters with Identity/Outfit LoRAs automatically OFF.
   - **Mode 2 (V2 Face Lock)**: Connect `face_ref_1` (+ optional `face_ref_2`). Uses auto face crop + optional BRIA RMBG cutout + symmetric `above` RoPE placement so close-up portraits restage cleanly into full-body or 3-view turnaround sheets.
   - **Mode 3 (Outfit Transfer Only)**: Bypass `face_ref_1`, connect `outfit_ref` to transfer garments onto a new character.
   - **Mode 4 (Face Lock + Outfit Transfer)**: Connect both! Choose **RedNode Moodboard Fusion** (recommended, zero LoRA collision) or **Dual-LoRA** (auto-capped at `0.65` with `isolate_refs=True`).
   - **Auto-Sync Resolution**: Changing `framing_preset` automatically updates `ZImageResolutionSelector`!

3. **`Krea2_Uncensored_Pro_Studio_EN.json`** — **Fast T2I / I2I / Inpaint Studio**
   - Clean 1-click switching between T2I, I2I, and Mask Inpaint + 5-part `FaceDetailer` + 1.5x Tile Refiner.

---

## Fast 4-Stage Gacha Workflow (Zero Wasted Time)
Every workflow uses the **4-Stage Gacha Master Switch** in Zone 3:
1. **`1: [Gacha] Fast Roll`** — Generates Stage 1 previews in ~3.5s (caches in RAM, blocks detailers & saving).
2. **`2: [Instant Save]`** — Saves your cached Stage 1 preview in `0.00s` without re-running KSampler or detailers.
3. **`3: [Polish & Save]`** — `0.00s` skips Stage 1 and runs **only** the `Zone 4-1..4-5` detailers (Face / Eyes / Hands / Feet / Intimate) or `Zone 5` 1.5x Upscale you toggled ON.
4. **`4: [External Image]`** — Runs your enabled detailers/upscaler on any image loaded in Zone 2 `LoadImage`.

---

## Installation (Required Custom Nodes)
Install our custom node pack from GitHub + the 6 standard ComfyUI Manager packs:

1. **This Pack (Required)**: `https://github.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack`
   - Includes `Krea2MultiCharacterReferenceEncode`, `Krea2CharacterFactoryEncode`, all 6 Studio/Gacha controllers, and a **non-destructive runtime V2 RoPE patch** for `ComfyUI-RedNodeStudio`.
2. **ComfyUI-RedNodeStudio**: https://github.com/RedNodeAI/ComfyUI-RedNodeStudio
3. **rgthree-comfy**: https://github.com/rgthree/rgthree-comfy
4. **ComfyUI-Impact-Pack** + **ComfyUI-Impact-Subpack**: https://github.com/ltdrdata/ComfyUI-Impact-Pack
5. **ComfyUI-KJNodes**: https://github.com/kijai/ComfyUI-KJNodes
6. **ComfyUI_UltimateSDUpscale**: https://github.com/ssitu/ComfyUI_UltimateSDUpscale
7. **ComfyUI-Easy-Use**: https://github.com/yolain/ComfyUI-Easy-Use

---

## Required & Recommended Models

### Core Engine (Required)
- **Diffusion Model** (`models/diffusion_models/`): `KreaNoct_V6B_int8_convrot.safetensors` — https://civitai.com/models/2952260 *(or any Krea 2 base)*
- **Text Encoder** (`models/text_encoders/`): `qwen3vl_4b_int8_convrot.safetensors` *(or BF16/FP16 `qwen3vl_4b`; do **not** use FP8 CLIP for image-reference nodes)*
- **VAE** (`models/vae/`): `qwen_image_vae.safetensors`

### Core Reference LoRAs (Required for Multi-Char V2 & Character Factory)
Place inside `ComfyUI/models/loras/krea2/` (or anywhere in `models/loras/`):
- `krea2_identity_edit_v2_r128.safetensors` — https://huggingface.co/conradlocke/krea2-identity-edit
- `krea_outfittransfer.safetensors` — https://huggingface.co/AliveAi/Krea-2-Edit-Outfit-Transfer

### Detailers & Upscaler (For Zone 4-5)
- `sam_vit_b_01ec64.pth` (`models/sams/`)
- `face_yolov8m.pt`, `Eyeful_v2-Paired.pt`, `hand_yolov8s.pt`, `foot-yolov8x-v20.pt`, `vagina-v4.2.pt` (`models/ultralytics/bbox/`)
- `RealESRGAN_x2.pth` (`models/upscale_models/`) — https://github.com/xinntao/Real-ESRGAN
- *(Optional)* BRIA RMBG 1.4 `model.onnx` (`models/rmbg/model.onnx`) + `onnxruntime` for clean background removal in Character Factory.

### Recommended Optional LoRAs (`Power Lora Loader` ships empty)
- **Vérité V5 Realism**: https://civitai.red/models/2725430
- **Detail Slider**: https://civitai.red/models/2729908
- **Realism Slider**: https://civitai.red/models/2781697
- **Weight Slider**: https://civitai.red/models/2751675
- **Afterlight Lighting**: https://civitai.red/models/2776767
- **NSFW Helper Slider**: https://civitai.red/models/2779347
- **RedNode 3D Camera LoRAs**: https://civitai.red/models/2937168
- **NSFW Anatomy / Pose LoRAs**: Better Pussy v4.2.1 (https://civitai.red/models/2729157), DickTator v1 (https://civitai.red/models/2732041), Meaty Pussy (https://civitai.red/models/2843534), Deepthroat v2 (https://civitai.red/models/2764854)

---

## Credits
Huge thanks to **RedNodeAI** (`ComfyUI-RedNodeStudio`), **lbouaraba** (`comfyui-krea2edit`), **conradlocke**, **AliveAi**, the **KreaNoct** author, **rgthree**, **ltdrdata**, **kijai**, **ssitu**, and **yolain**.

# ComfyUI-Krea2-Studio-Pack

![Multi-Character Reference Studio](assets/banner_multichar_studio.png)
![Character Factory Studio](assets/banner_character_factory.png)
![Uncensored Pro Studio](assets/banner_pro_studio.png)

All-in-one ComfyUI custom nodes and production-ready workflows for **Krea 2 (12B DiT + Qwen3-VL-4B)**, compatible with any **12GB+ VRAM GPU** (quantized **INT8** models on 12GB cards, or full-precision **BF16 / FP16** checkpoints on **16GB / 24GB / 32GB+** GPUs):

1. **Multi-Character Reference Studio** ([`workflows/Krea2_MultiChar_Reference_Studio_EN.json`](workflows/Krea2_MultiChar_Reference_Studio_EN.json))
   - Up to **4 characters** with **separated Face Headshot (`face_1..4`) and Garment (`char_1..4`) slots** (auto face-erasure on garment references) + **Background reference (`Slot 5`)**.
   - Automatic **Identity Edit V2 pixel-space locking** for 1-2 characters + **RedNode Moodboard** outfit/background fusion, and automatic **Qwen3-VL multi-slot encoding** for 3-4 characters.
   - Inline alias & DNA binding (`[1=Claire]`, `[bg=Cafe]`, `[1_dna=...]`) + headshot-grounded `detailer_positive` output.

![Multi-Character Face & Outfit Separation Proof](assets/showcase_1_multichar_proof.png)

2. **Character Factory Studio** ([`workflows/Krea2_Character_Factory_Studio_EN.json`](workflows/Krea2_Character_Factory_Studio_EN.json))
   - **4 Automatic Modes** in one node (`Krea2CharacterFactoryEncode`):
     - **Mode 1 (Pure T2I)**: New character creation with Identity/Outfit LoRAs automatically disabled.
     - **Mode 2 (V2 Face Lock)**: Auto face crop (`YOLOv8m` / `MediaPipe`) + `BRIA RMBG 1.4` cutout + Identity Edit V2 with symmetric `above`/`below` RoPE placement so close-up headshots freely restage into full-body poses or 3-view turnaround sheets.
     - **Mode 3 (Outfit Transfer Only)**: Direct garment transfer onto a new character.
     - **Mode 4 (Face Lock + Outfit Transfer)**: Choose between **Moodboard Fusion** (zero LoRA collision) or **Dual-LoRA** (auto-capped at `0.65` with `isolate_refs=True`).
   - Built-in framing-to-resolution JS auto-sync (`web/krea2_factory_autosync.js`).

![Character Factory 4-Mode Proof](assets/showcase_2_factory_proof.png)

3. **Uncensored Pro Studio** ([`workflows/Krea2_Uncensored_Pro_Studio_EN.json`](workflows/Krea2_Uncensored_Pro_Studio_EN.json))
   - Streamlined T2I / I2I / Inpaint studio with 4-Stage Fast Preview & Polish Switch, 5-part `FaceDetailer` hub, `Detail Daemon Patcher`, and `Quality Master Finisher`.

![4-Stage Fast Preview & Polish Before/After Proof](assets/showcase_3_pro_ab_proof.png)

Includes a **non-destructive runtime V2 RoPE placement patch** (`rednode_v2_patch.py`) and an automatic `SageAttention` fallback (`ensure_sageattention_safe_fallback()`) so upstream packs work out of the box without manual file edits.

---

## Reference Tips & Likeness Best Practices
- **Multi-Ethnicity & Outfit Fidelity**: Works cleanly across diverse ethnicities, hairstyles, and garments. Pair clear front/3/4 face portraits with full unobstructed outfit photos (`keep_clothing=True` in Multi-Char when using garment slots).
- **Face Reference Quality**: Avoid sunglasses, extreme side profiles, heavy cast shadows, or tiny low-res faces in crowded photos — those can fail auto face-cropping or reduce likeness.
- **Prompt Flexibility**: Keep `face_boost` around `1.8 - 2.4` so Identity V2 holds facial likeness without stiffening full-body motion, seating, or camera angles. Keep Face/Eye `FaceDetailer` denoise low (`0.12 - 0.18`) to preserve original facial features.

![Multi-Ethnicity Reference Tips & Compatibility Guide](assets/showcase_4_ref_tips_guide.png)

---

## 1. Installation

### Option 1 — ComfyUI-Manager / Comfy Registry (1-Click, Recommended)
* **ComfyUI-Manager**: Search for **`Krea 2 Studio Pack`** (or click **`Install Missing Custom Nodes`** after dropping any workflow JSON onto ComfyUI).
* **Comfy CLI**:
  ```bash
  comfy node install krea2-studio-pack
  ```

### Option 2 — Manual `git clone` (Step 1)
Install these 6 public packs + this repository inside `ComfyUI/custom_nodes/`:

| Custom Node Pack | Repository | Purpose |
| :--- | :--- | :--- |
| **ComfyUI-Krea2-Studio-Pack** *(this pack)* | https://github.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack | Multi-Char Reference, Character Factory, Preview/Polish Controllers, V2 Runtime Patch |
| **ComfyUI-RedNodeStudio** | https://github.com/RedNodeAI/ComfyUI-RedNodeStudio | Core `Krea2IdentityEdit`, `Krea2Moodboard`, and 3D Camera Studio |
| **rgthree-comfy** | https://github.com/rgthree/rgthree-comfy | `Power Lora Loader`, `Fast Groups Bypasser`, `Image Comparer` |
| **ComfyUI-Impact-Pack** + **Impact-Subpack** | https://github.com/ltdrdata/ComfyUI-Impact-Pack & https://github.com/ltdrdata/ComfyUI-Impact-Subpack | `FaceDetailer`, `SAMLoader`, `UltralyticsDetectorProvider` |
| **ComfyUI-KJNodes** | https://github.com/kijai/ComfyUI-KJNodes | `PathchSageAttentionKJ` |
| **ComfyUI_UltimateSDUpscale** | https://github.com/ssitu/ComfyUI_UltimateSDUpscale | `UltimateSDUpscale` (Zone 5 Optional Refiner) |
| **ComfyUI-Easy-Use** | https://github.com/yolain/ComfyUI-Easy-Use | `easy cleanGpuUsed` |

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack.git
```
Restart ComfyUI completely after installing.

---

## 2. Models & Hardware Compatibility

> **Hardware Scaling:** Works on any **12GB+ VRAM GPU**. Run quantized **INT8** Krea 2 checkpoints on 12GB cards, or load full-precision **BF16 / FP16** checkpoints on **16GB / 24GB / 32GB+ GPUs**.  
> **Text Encoder Note:** Do **not** use an FP8 Qwen3-VL text encoder for image-reference workflows — ComfyUI's vision tower raises a `Float8` error on FP8 CLIP. Use **INT8 ConvRot** or **BF16 / FP16** `qwen3vl_4b` with `CLIPLoader` type set to **`krea2`**.

| Category | Model Choice | Target Folder (`ComfyUI/models/...`) | Required? | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **Diffusion Model** | **Any Krea 2 model** *(INT8, BF16, or FP16)* | `models/diffusion_models/` | **Yes** | Select your preferred Krea 2 checkpoint in Zone 1 `UNETLoader` |
| **Text Encoder** | **Any Qwen3-VL-4B** *(INT8 ConvRot or BF16/FP16)* | `models/text_encoders/` | **Yes** | Set `CLIPLoader` type to `krea2` |
| **VAE** | `qwen_image_vae.safetensors` | `models/vae/` | **Yes** | Official 16-channel Qwen Image VAE |
| **Identity V2 LoRA** | `krea2_identity_edit_v2_r128.safetensors` | `models/loras/krea2/` *(or `models/loras/`)* | **Yes** *(for V2 Face Lock)* | [Hugging Face `conradlocke/krea2-identity-edit`](https://huggingface.co/conradlocke/krea2-identity-edit) |
| **Outfit Transfer LoRA** | `krea_outfittransfer.safetensors` | `models/loras/krea2/` *(or `models/loras/`)* | **Yes** *(for Mode 3 / 4B)* | [Hugging Face `AliveAi/Krea-2-Edit-Outfit-Transfer`](https://huggingface.co/AliveAi/Krea-2-Edit-Outfit-Transfer) |
| **SAM Segmenter** | `sam_vit_b_01ec64.pth` | `models/sams/` | Zone 4 Detailers | ComfyUI Manager / Impact Pack |
| **YOLO Detectors** | `face_yolov8m.pt`, `Eyeful_v2-Paired.pt`, `hand_yolov8s.pt`, `foot-yolov8x-v20.pt`, `vagina-v4.2.pt` | `models/ultralytics/bbox/` | Zone 4 Detailers | Impact Pack / Civitai |
| **Upscaler** | `RealESRGAN_x2.pth` | `models/upscale_models/` | Zone 5 Upscale | [GitHub `xinntao/Real-ESRGAN`](https://github.com/xinntao/Real-ESRGAN) |
| **3D Camera LoRAs** | `camera_height_krea2_rednode.safetensors`, `camera_orbit_krea2_rednode.safetensors`, `camera_back_krea2_rednode.safetensors` | `models/loras/krea2/` | Optional | [Civitai.red #2937168](https://civitai.red/models/2937168) |
| **Auto Background Cutout** | `model.onnx` *(BRIA RMBG 1.4)* + `pip install onnxruntime` | `models/rmbg/model.onnx` | Optional | BRIA RMBG 1.4 ONNX |

### Custom LoRAs (`Power Lora Loader`)
Zone 1's `Power Lora Loader` ships **empty** so every workflow loads with **zero missing-file errors**. Drop in whatever Krea 2 LoRAs suit your style, realism, lighting, pose, or scene needs.

---

## 3. Quick Start: 4-Stage Fast Preview & Polish

### Recommended Starting Path (New to Krea 2?)
1. **Start with `Uncensored Pro Studio`**: Verify base T2I generation, `Fast Preview`, and selective detailers first.
2. **Move to `Character Factory Studio`**: Load 1 headshot (Slot 1) and/or 1 outfit photo (Slot 3) to lock a single character across poses and outfits.
3. **Scale up to `Multi-Char Reference Studio`**: Direct 2–4 characters with separated face/garment slots and background references.

### Zero-Error First Run & How the Two Switches Work (**WHICH vs. WHEN**)
* **Pure T2I Without Placeholder Images**: `Zone 2-B` (`LoadImage` + `VAEEncode` + `VAEEncodeForInpaint`) — and `Face 1` in Multi-Char — are **bypassed by default**, so pure T2I runs cleanly with **zero missing-file errors** even if `ComfyUI/input/example.png` does not exist. Toggle `Zone 2-B` ON in Step A's switch panel when using I2I, Inpaint, or Mode 4 (or `Ctrl+B` on `Face 1` after loading a portrait).
* **Step A (`Fast Groups Bypasser`) = *WHICH* Tools to Equip**: Toggle `Zone 2-B` (External Image), `Zone 4-0..4-5` (Detailers), or `Zone 5` (1.5x Upscale) ON together with their loaders in 1 click. All optional loaders start bypassed.
* **Step B (`4-Stage Preview & Polish Switch`) = *WHEN* to Run Them**:
  1. Keep **Step B Switch** on `1: [Fast Preview] Draft Roll` and queue repeatedly to preview fast drafts cached in RAM.
  2. Like what you see? Switch to `2: [Instant Save]` and queue once — it skips Stage 1 and all detailers in `0.00s` and saves immediately.
  3. Want to polish eyes, hands, face, feet, or upscale? Equip only the needed `Zone 4-0 .. 4-5` / `Zone 5` tools in **Step A**, switch **Step B** to `3: [Polish & Save]`, and queue.
  4. To refine an external image, toggle `Zone 2-B` **ON** in **Step A**, load an image in `LoadImage`, equip any detailers, and switch **Step B** to `4: [External Image]`.

---

## 4. Credits & Attribution
This pack builds upon open-source work from the Krea 2 & ComfyUI community:
- **RedNodeAI** ([ComfyUI-RedNodeStudio](https://github.com/RedNodeAI/ComfyUI-RedNodeStudio)) — `Krea2IdentityEdit`, `Krea2Moodboard`, and interactive 3D Camera Studio
- **lbouaraba** ([comfyui-krea2edit](https://github.com/lbouaraba/comfyui-krea2edit)) — V2 RoPE placement math
- **conradlocke** ([krea2-identity-edit](https://huggingface.co/conradlocke/krea2-identity-edit)) — Identity Edit V2 r128 LoRA
- **AliveAi** ([Krea-2-Edit-Outfit-Transfer](https://huggingface.co/AliveAi/Krea-2-Edit-Outfit-Transfer)) — Outfit Transfer LoRA
- **rgthree**, **ltdrdata** (Impact Pack), **kijai** (KJNodes), **ssitu** (UltimateSDUpscale), and **yolain** (Easy-Use)

## License
MIT License — see [LICENSE](LICENSE).

# ComfyUI-Krea2-Studio-Pack

![Multi-Character Reference Studio](assets/banner_multichar_studio.png)
![Character Factory Studio](assets/banner_character_factory.png)
![Uncensored Pro Studio](assets/banner_pro_studio.png)

All-in-one ComfyUI custom nodes and full-featured English workflows for **Krea 2 (12B DiT + Qwen3-VL-4B)**:

1. **Multi-Character Reference Studio** ([`workflows/Krea2_MultiChar_Reference_Studio_EN.json`](workflows/Krea2_MultiChar_Reference_Studio_EN.json))
   - Up to **4 characters** with **separated Face Headshot (`face_1..4`) and Garment (`char_1..4`) slots** (auto face-erasure on garment references) + **Background reference (`Slot 5`)**.
   - Automatic **Identity Edit V2 pixel-space locking** for 1-2 characters + **RedNode Moodboard** outfit/background fusion, and automatic **Qwen3-VL multi-slot encoding** for 3-4 characters.
   - Inline alias & DNA binding (`[1=Elena]`, `[bg=Cafe]`, `[1_dna=...]`) + headshot-grounded `detailer_positive` output.
2. **Character Factory Studio** ([`workflows/Krea2_Character_Factory_Studio_EN.json`](workflows/Krea2_Character_Factory_Studio_EN.json))
   - **4 Automatic Modes** in one node (`Krea2CharacterFactoryEncode`):
     - **Mode 1 (Pure T2I)**: New character creation with Identity/Outfit LoRAs automatically disabled.
     - **Mode 2 (V2 Face Lock)**: Auto face crop (`YOLOv8m` / `MediaPipe`) + `BRIA RMBG 1.4` cutout + Identity Edit V2 with symmetric `above`/`below` RoPE placement so close-up headshots can freely restage into full-body or turnaround sheets.
     - **Mode 3 (Outfit Transfer Only)**: Direct garment transfer onto a new character.
     - **Mode 4 (Face Lock + Outfit Transfer)**: Choose between **Moodboard Fusion** (zero LoRA collision) or **Dual-LoRA** (auto-capped at `0.65` with `isolate_refs=True`).
   - Built-in framing-to-resolution JS auto-sync (`web/krea2_factory_autosync.js`).
3. **Uncensored Pro Studio** ([`workflows/Krea2_Uncensored_Pro_Studio_EN.json`](workflows/Krea2_Uncensored_Pro_Studio_EN.json))
   - Streamlined T2I / I2I / Inpaint studio with 4-Stage Gacha Master Switch, 5-part `FaceDetailer` hub, `Detail Daemon Patcher`, and `Quality Master Finisher`.

Includes a **non-destructive runtime V2 RoPE placement patch** (`rednode_v2_patch.py`) so stock `ComfyUI-RedNodeStudio` works out of the box with zero edits to upstream files.

---

## 1. Installation

### Step 1 — Install Required Custom Nodes (via ComfyUI Manager or `git clone`)
Install these 6 public packs + this repository inside `ComfyUI/custom_nodes/`:

| Custom Node Pack | Repository | Purpose |
| :--- | :--- | :--- |
| **ComfyUI-Krea2-Studio-Pack** *(this pack)* | https://github.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack | Multi-Char Reference, Character Factory, Gacha/Studio Controllers, V2 Runtime Patch |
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

## 2. Required & Optional Models

> **Important:** Do **not** use an FP8 Qwen3-VL text encoder for image-reference workflows — ComfyUI's vision tower raises a `Float8` error on FP8 CLIP. Use **INT8 ConvRot** or **BF16/FP16** `qwen3vl_4b` with `CLIPLoader` type set to **`krea2`**.

| Category | Filename | Target Folder (`ComfyUI/models/...`) | Required? | Source |
| :--- | :--- | :--- | :---: | :--- |
| **Diffusion Model** | `KreaNoct_V6B_int8_convrot.safetensors` *(or any Krea 2 base)* | `models/diffusion_models/` | **Yes** | [Civitai #2952260](https://civitai.com/models/2952260) |
| **Text Encoder** | `qwen3vl_4b_int8_convrot.safetensors` *(or BF16/FP16)* | `models/text_encoders/` | **Yes** | Krea 2 / Qwen3-VL-4B |
| **VAE** | `qwen_image_vae.safetensors` | `models/vae/` | **Yes** | Official Qwen Image VAE |
| **Identity V2 LoRA** | `krea2_identity_edit_v2_r128.safetensors` | `models/loras/krea2/` *(or `models/loras/`)* | **Yes** *(for V2 Face Lock)* | [Hugging Face `conradlocke/krea2-identity-edit`](https://huggingface.co/conradlocke/krea2-identity-edit) |
| **Outfit Transfer LoRA** | `krea_outfittransfer.safetensors` | `models/loras/krea2/` *(or `models/loras/`)* | **Yes** *(for Mode 3 / 4B)* | [Hugging Face `AliveAi/Krea-2-Edit-Outfit-Transfer`](https://huggingface.co/AliveAi/Krea-2-Edit-Outfit-Transfer) |
| **SAM Segmenter** | `sam_vit_b_01ec64.pth` | `models/sams/` | Zone 4 Detailers | ComfyUI Manager / Impact Pack |
| **YOLO Detectors** | `face_yolov8m.pt`, `Eyeful_v2-Paired.pt`, `hand_yolov8s.pt`, `foot-yolov8x-v20.pt`, `vagina-v4.2.pt` | `models/ultralytics/bbox/` | Zone 4 Detailers | Impact Pack / Civitai |
| **Upscaler** | `RealESRGAN_x2.pth` | `models/upscale_models/` | Zone 5 Upscale | [GitHub `xinntao/Real-ESRGAN`](https://github.com/xinntao/Real-ESRGAN) |
| **3D Camera LoRAs** | `camera_height_krea2_rednode.safetensors`, `camera_orbit_krea2_rednode.safetensors`, `camera_back_krea2_rednode.safetensors` | `models/loras/krea2/` | Optional | [Civitai.red #2937168](https://civitai.red/models/2937168) |
| **Auto Background Cutout** | `model.onnx` *(BRIA RMBG 1.4)* + `pip install onnxruntime` | `models/rmbg/model.onnx` | Optional | BRIA RMBG 1.4 ONNX |

### Recommended Optional LoRAs (for `Power Lora Loader`)
The workflow ships with `Power Lora Loader` empty so you get **zero missing-file errors**. You can add any of these optional Krea 2 LoRAs:
- **Vérité V5 Realism**: https://civitai.red/models/2725430
- **Detail Slider**: https://civitai.red/models/2729908
- **Realism Slider**: https://civitai.red/models/2781697
- **Weight Slider**: https://civitai.red/models/2751675
- **Afterlight Lighting**: https://civitai.red/models/2776767
- **NSFW Helper Slider**: https://civitai.red/models/2779347
- **Anatomy / Pose Helpers**:
  - Better Pussy v4.2.1: https://civitai.red/models/2729157
  - DickTator v1: https://civitai.red/models/2732041
  - Meaty Pussy: https://civitai.red/models/2843534
  - Deepthroat v2: https://civitai.red/models/2764854

---

## 3. Quick Start: 4-Stage Gacha Workflow
1. Keep **Stage 1 Switch** on `1: [Gacha] Fast Roll (Skip Detailers & Save)` and queue repeatedly to preview fast 8-step outputs in ~3.5s (12GB VRAM).
2. Like what you see? Switch to `2: [Instant Save]` and queue once — it skips Stage 1 & all detailers in `0.00s` and saves immediately.
3. Want to fix eyes, hands, face, feet, or anatomy? Enable only the needed `Zone 4-1 .. 4-5` (or `Zone 5` 1.5x upscale) toggles in `Fast Groups Bypasser`, switch to `3: [Polish & Save]`, and queue.
4. To refine an external image, load it in Zone 2 `LoadImage` and switch to `4: [External Image]`.

---

## 4. Credits & Attribution
This pack integrates and builds upon outstanding open-source work from the Krea 2 & ComfyUI community:
- **RedNodeAI** ([ComfyUI-RedNodeStudio](https://github.com/RedNodeAI/ComfyUI-RedNodeStudio)) — `Krea2IdentityEdit`, `Krea2Moodboard`, and interactive 3D Camera Studio
- **lbouaraba** ([comfyui-krea2edit](https://github.com/lbouaraba/comfyui-krea2edit)) — V2 RoPE placement math
- **conradlocke** ([krea2-identity-edit](https://huggingface.co/conradlocke/krea2-identity-edit)) — Identity Edit V2 r128 LoRA
- **AliveAi** ([Krea-2-Edit-Outfit-Transfer](https://huggingface.co/AliveAi/Krea-2-Edit-Outfit-Transfer)) — Outfit Transfer LoRA
- **KreaNoct** ([Civitai #2952260](https://civitai.com/models/2952260)) — INT8 ConvRot base model
- **rgthree**, **ltdrdata** (Impact Pack), **kijai** (KJNodes), **ssitu** (UltimateSDUpscale), and **yolain** (Easy-Use)

## License
MIT License — see [LICENSE](LICENSE).

# ComfyUI-Krea2-Studio-Pack

![Multi-Character Reference Studio](assets/banner_multichar_studio.png)
![Character Factory Studio](assets/banner_character_factory.png)
![Krea 2 Pro Studio](assets/banner_pro_studio.png)

All-in-one ComfyUI custom nodes and production-ready workflows for **Krea 2 (12B DiT + Qwen3-VL-4B)**, supporting both quantized **INT8** models and full-precision **BF16 / FP16** checkpoints out of the box.

**What's New in v2.0:**
- **1-Click LED Cockpit UI (`web/krea2_studio_cockpit.js`)**: Visual 4-mode LED buttons, 8-card Aspect Ratio Picker with live W×H preview & swap, 3-mode T2I/I2I/Inpaint selector, and wheel-scrollable top guides.
- **SeedVR2 3B INT8 1.0x / 2K Pipeline (`Zone 5-1 & 5-2`)**: Replaces legacy tile upscaling with 1-step AI restoration + CIELAB color match (`1.0x` super-sampling by default in ~8.5s, or toggle `5-2` ON for full **2K** resolution).
- **Clean 4-Zone Bus Isolation (`#201–#205`)**: Isolates Stage 1 `Detail Daemon` and `Seed Variance` from Zone 4 detailers, and separates face-grounded conditioning (`4-1/4-2`) from clean text-only conditioning (`4-3..4-5`).
- **11-Loader 1-Click Auto-Download**: Embedded `properties.models` + `cnr_id` + standalone `download_optional_models.py`.

---

## Included Workflows (3-in-1 Pack — `v2.0`)

1. **Multi-Character Reference Studio (`workflows/Krea2_MultiChar_Studio_v2.0.json`)**
   - Up to **4 characters** with **separated Face Headshot (`face_1..4`) and Garment (`char_1..4`) slots** (auto face-erasure on garment references) + **Background reference (`Slot 5`)**.
   - Automatic **Identity Edit V2 pixel-space locking** for 1–2 characters + **RedNode Moodboard** outfit/background fusion, and automatic **Qwen3-VL multi-slot encoding** for 3–4 characters.
   - Inline alias & DNA binding (`[1=Hana]`, `[2=Mina]`, `[bg=Station]`, `[1_dna=...]`) + headshot-grounded `detailer_positive` for `4-1/4-2` and clean text-only `clean_positive` for `4-3..4-5`.

![Multi-Character Face & Outfit Separation Proof](assets/showcase_1_multichar_proof.png)

2. **Character Factory Studio (`workflows/Krea2_Character_Factory_v2.0.json`)**
   - **4 Automatic Modes** in one node (`Krea2CharacterFactoryEncode`):
     - **Mode 1 (Pure T2I)**: New character creation with Identity/Outfit LoRAs automatically disabled.
     - **Mode 2 (V2 Face Lock)**: Auto face crop (`YOLOv8m` / `MediaPipe`) + `BRIA RMBG 1.4` cutout + Identity Edit V2 with symmetric `above`/`below` RoPE placement so close-up headshots freely restage into full-body poses or 2.5D stylized scenes.
     - **Mode 3 (Outfit Transfer Only)**: Direct garment transfer onto a new character.
     - **Mode 4 (Face Lock + Outfit Transfer)**: Choose **RedNode Moodboard Fusion** (recommended, zero LoRA collision) or **Dual-LoRA** (auto-capped at `0.65` with `isolate_refs=True`).
   - Built-in framing-to-resolution JS auto-sync (`web/krea2_factory_autosync.js` supporting `Krea2StudioResolutionSelector`).

![Character Factory 4-Mode Proof](assets/showcase_2_factory_proof.png)

3. **Krea 2 Pro Studio (`workflows/Krea2_Pro_Studio_v2.0.json`)**
   - Streamlined T2I / I2I / Inpaint studio with **`[1-B] Seed Variance`** (breaks 8-step Turbo repetition with zero speed penalty), 4-Stage Fast Preview & Polish Switch, 5-slot `FaceDetailer` hub, `Detail Daemon Patcher`, and `SeedVR2 3B INT8` 1.0x/2K pipeline.

![Stage 1 Draft vs SeedVR2 2K Proof](assets/showcase_3_pro_ab_proof.png)

Includes a **non-destructive runtime V2 RoPE placement patch** (`rednode_v2_patch.py`), built-in `Krea2StudioVRAMCleanup` (zero `Easy-Use` dependency), and automatic `SageAttention` fallback (`ensure_sageattention_safe_fallback()`).

---

## Reference Tips & Visual Quick-Start

![Visual Quick-Start & Reference Tips Guide](assets/showcase_4_ref_tips_guide.png)

- **Multi-Ethnicity & Outfit Fidelity**: Works cleanly across diverse ethnicities, hairstyles, and garments. Pair clear front/3/4 face portraits with full unobstructed outfit photos (`keep_clothing=True` in Multi-Char when using garment slots).
- **Face Reference Quality**: Avoid sunglasses, extreme side profiles, heavy cast shadows, or tiny low-res faces in crowded photos.
- **Prompt Flexibility**: Keep `face_boost` around `1.8 - 2.4` so Identity V2 holds facial likeness without stiffening poses or camera angles. Keep Face/Eye `FaceDetailer` denoise low (`0.18 - 0.22`).

---

## 1. Installation

### Option 1 — ComfyUI-Manager / Comfy Registry (1-Click, Recommended)
* **ComfyUI-Manager**: Search for **`Krea 2 Studio Pack`** (or click **`Install Missing Custom Nodes`** after dropping any workflow JSON onto ComfyUI).
* **Comfy CLI**:
  ```bash
  comfy node install krea2-studio-pack
  ```

### Option 2 — Manual `git clone`
Install the required companion packs inside `ComfyUI/custom_nodes/`:

| Custom Node Pack | Repository | Purpose |
| :--- | :--- | :--- |
| **ComfyUI-Krea2-Studio-Pack** *(this pack)* | https://github.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack | Multi-Char Reference, Character Factory, `Krea2Studio*` Cockpit Controllers, V2 Runtime Patch |
| **ComfyUI-RedNodeStudio** | https://github.com/RedNodeAI/ComfyUI-RedNodeStudio | Core `Krea2IdentityEdit`, `Krea2Moodboard`, and interactive 3D Camera Studio |
| **rgthree-comfy** | https://github.com/rgthree/rgthree-comfy | `Power Lora Loader`, `Fast Groups Bypasser`, `Image Comparer`, `Context` |
| **ComfyUI-Impact-Pack** + **Impact-Subpack** | https://github.com/ltdrdata/ComfyUI-Impact-Pack & https://github.com/ltdrdata/ComfyUI-Impact-Subpack | `FaceDetailer`, `SAMLoader`, `UltralyticsDetectorProvider` |
| **ComfyUI-KJNodes** | https://github.com/kijai/ComfyUI-KJNodes | `PathchSageAttentionKJ` |

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/kama0630-cmyk/ComfyUI-Krea2-Studio-Pack.git
```
Restart ComfyUI completely after installing.

---

## 2. Models & 1-Click Auto-Download (`download_optional_models.py`)

> **Model Flexibility:** Supports both quantized **INT8** Krea 2 checkpoints and full-precision **BF16 / FP16** checkpoints seamlessly.  
> **Text Encoder Note:** Do **not** use an FP8 Qwen3-VL text encoder for image-reference workflows — ComfyUI's vision tower raises a `Float8` error on FP8 CLIP. Use **INT8 ConvRot** or **BF16 / FP16** `qwen3vl_4b` with `CLIPLoader` type set to **`krea2`**.

All 11 loaders in the `v2.0` workflows embed `properties.models` for 1-click download inside ComfyUI, or run the interactive/CLI downloader:
```bash
python download_optional_models.py --group all
```

| Category | Model Choice | Target Folder (`ComfyUI/models/...`) | Required? | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **Diffusion Model** | `krea2_turbo_int8_convrot.safetensors` *(or any Krea 2)* | `models/diffusion_models/` | **Yes** | Official [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2) INT8 Turbo default (freely swappable) |
| **Text Encoder** | `qwen3vl_4b_int8_convrot.safetensors` *(or BF16/FP16)* | `models/text_encoders/` | **Yes** | Set `CLIPLoader` type to `krea2` |
| **VAE** | `qwen_image_vae.safetensors` | `models/vae/` | **Yes** | Official 16-channel Krea 2 / Qwen Image VAE |
| **Identity V2 LoRA** | `krea2_identity_edit_v2_r128.safetensors` | `models/loras/krea2/` *(or `models/loras/`)* | **For V2 Face Lock** | [Hugging Face `conradlocke/krea2-identity-edit`](https://huggingface.co/conradlocke/krea2-identity-edit) |
| **Outfit Transfer LoRA** | `krea_outfittransfer.safetensors` | `models/loras/krea2/` *(or `models/loras/`)* | **For Mode 3 / 4B** | [Hugging Face `AliveAi/Krea-2-Edit-Outfit-Transfer`](https://huggingface.co/AliveAi/Krea-2-Edit-Outfit-Transfer) |
| **SAM Segmenter** | `sam_vit_b_01ec64.pth` | `models/sams/` | Zone 4 Detailers | ComfyUI Manager / Impact Pack |
| **YOLO Detectors** | `face_yolov8m.pt`, `Eyeful_v2-Paired.pt`, `hand_yolov8s.pt`, `foot-yolov8x-v20.pt` *(+ optional custom `4-5`)* | `models/ultralytics/bbox/` | Zone 4 Detailers | Impact Pack / Hugging Face |
| **SeedVR2 2K Restore** | `seedvr2_3b_int8_convrot.safetensors` + `seedvr2_ema_vae_fp16.safetensors` | `models/diffusion_models/` & `models/vae/` | Zone 5-1 / 5-2 | [Comfy-Org/SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2) |
| **3D Camera LoRAs** | `camera_height_krea2_rednode.safetensors`, `camera_orbit_krea2_rednode.safetensors`, `camera_back_krea2_rednode.safetensors` | `models/loras/krea2/` | Optional | RedNode 3D Camera LoRAs |
| **Auto Background Cutout** | `model.onnx` *(BRIA RMBG 1.4)* + `pip install onnxruntime` | `models/rmbg/model.onnx` | Optional | BRIA RMBG 1.4 ONNX |

### Custom Checkpoints & LoRAs (`Power Lora Loader`)
Zone 1's `Power Lora Loader` ships **empty** and every workflow uses model-agnostic loaders — freely swap in any Krea 2 checkpoint or LoRAs you prefer.

---

## 3. Quick Start: 2-Switch Workflow (**WHICH vs. WHEN**)

* **Zero-Error First Run**: Optional casting slots (`Slot 1–4` in Factory, `Face 1–4 / Outfit 1–4 / BG` in Multi-Char) and all Zone 4–5 tools start **Bypassed (OFF)** so Pure T2I runs cleanly out of the box.
* **Step A (`Fast Groups Bypasser`) = *WHICH* Tools to Equip**: Toggle `1-B` (Seed Variance in Pro Studio), `Zone 4-1..4-5` (Detailers), `Zone 5-1` (SeedVR2 1.0x Super-Sampling), or `Zone 5-2` (Keep 2K) ON in 1 click.
* **Step B (`4-Stage Preview & Polish Switch`) = *WHEN* to Run Them**:
  1. **`1: [Fast Preview] Draft Roll`**: Fast 8-step drafts cached in RAM & `ComfyUI/temp/` (rescue earlier drafts before restart!).
  2. **`2: [Instant Save]`**: `0.00s` skip — saves the last draft immediately.
  3. **`3: [Polish & Save]`**: `0.00s` skips Stage 1 and runs **only** the `Zone 4` / `Zone 5` tools you equipped in Step A.
  4. **`4: [External Image]`**: Load an image into `External Image` `LoadImage`, equip desired Zone 4/5 tools, and run.

---

## 4. Credits & Attribution
Built upon open-source work from the Krea 2 & ComfyUI community:
- **RedNodeAI** ([ComfyUI-RedNodeStudio](https://github.com/RedNodeAI/ComfyUI-RedNodeStudio)) — `Krea2IdentityEdit`, `Krea2Moodboard`, and interactive 3D Camera Studio
- **lbouaraba** ([comfyui-krea2edit](https://github.com/lbouaraba/comfyui-krea2edit)) — V2 RoPE placement math
- **conradlocke** ([krea2-identity-edit](https://huggingface.co/conradlocke/krea2-identity-edit)) — Identity Edit V2 r128 LoRA
- **AliveAi** ([Krea-2-Edit-Outfit-Transfer](https://huggingface.co/AliveAi/Krea-2-Edit-Outfit-Transfer)) — Outfit Transfer LoRA
- **Comfy-Org** (Krea-2 & SeedVR2 INT8), **rgthree**, **ltdrdata** (Impact Pack), and **kijai** (KJNodes)

## License
MIT License — see [LICENSE](LICENSE).

---

## Official Gallery & Community - Kama Pro Studio
> 🏛️ **Official 2K Artbook Gallery:** Browse and download 2K visual artbooks and wallpapers directly at [**kama0630-cmyk.github.io**](https://kama0630-cmyk.github.io/)
>
> 📣 **Follow Updates:** [**@kamaprostudio**](https://x.com/kamaprostudio) on X · [Instagram](https://www.instagram.com/kamaprostudio) · [Pinterest](https://www.pinterest.com/kamaprostudio)  
> ☕ **Optional Support:** If these open-source workflows save you time, you can optionally support the studio at [**ko-fi.com/kamaprostudio**](https://ko-fi.com/kamaprostudio).

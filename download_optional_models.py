#!/usr/bin/env python3
"""Optional & shared model downloader for ComfyUI-Krea2-Studio-Pack.

Downloads:
  - encoders   : Shared Krea 2 Qwen3-VL-4B INT8 text encoder + Qwen Image 16-ch VAE
  - loras      : Core Identity Edit V2 r128 LoRA + AliveAi Outfit Transfer LoRA
  - detailers  : Optional Zone 4-1..4-4 detailer models (SAM ViT-B, Face, Eyeful Eyes, Hands, Feet)
  - seedvr2    : Optional Zone 5-1/5-2 SeedVR2 3B INT8 1-step 2K upscaler + EMA VAE
  - intimate   : Opt-in Zone 4-5 custom anatomy YOLO detector (NOT included in --group all)

Zero third-party base checkpoints are bundled or mandatory — select any Krea 2
checkpoint (.safetensors INT8/BF16/FP16) you prefer in Zone 1 UNETLoader.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    group: str
    rel_path: str
    url: str
    description: str


MODELS: list[ModelSpec] = [
    # Group: encoders
    ModelSpec(
        key="qwen3vl_4b_int8",
        group="encoders",
        rel_path="text_encoders/qwen3vl_4b_int8_convrot.safetensors",
        url="https://huggingface.co/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_int8_convrot.safetensors",
        description="Krea 2 Qwen3-VL-4B INT8 ConvRot vision-language text encoder (Zone 1 CLIPLoader, type: krea2)",
    ),
    ModelSpec(
        key="qwen_image_vae",
        group="encoders",
        rel_path="vae/qwen_image_vae.safetensors",
        url="https://huggingface.co/Comfy-Org/Krea-2/resolve/main/vae/qwen_image_vae.safetensors",
        description="Krea 2 / Qwen Image 16-channel VAE (Zone 1 VAELoader)",
    ),
    # Group: loras
    ModelSpec(
        key="identity_edit_v2",
        group="loras",
        rel_path="loras/krea2/krea2_identity_edit_v2_r128.safetensors",
        url="https://huggingface.co/conradlocke/krea2-identity-edit/resolve/main/krea2_identity_edit_v2_r128.safetensors",
        description="Identity Edit V2 r128 LoRA for pixel-accurate face locking (Character Factory & Multi-Char)",
    ),
    ModelSpec(
        key="outfit_transfer",
        group="loras",
        rel_path="loras/krea2/krea_outfittransfer.safetensors",
        url="https://huggingface.co/AliveAi/Krea-2-Edit-Outfit-Transfer/resolve/main/krea_outfittransfer.safetensors",
        description="AliveAi Outfit Transfer LoRA for Mode 3 / 4B direct garment cloning",
    ),
    # Group: detailers (Zone 4-1..4-4)
    ModelSpec(
        key="sam_vit_b",
        group="detailers",
        rel_path="sams/sam_vit_b_01ec64.pth",
        url="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        description="Meta SAM ViT-B segmenter (seamless contour masking in Zone 1-8)",
    ),
    ModelSpec(
        key="face_yolov8m",
        group="detailers",
        rel_path="ultralytics/bbox/face_yolov8m.pt",
        url="https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8m.pt",
        description="YOLOv8m face detector (Zone 4-1 Face Detailer)",
    ),
    ModelSpec(
        key="eyeful_v2",
        group="detailers",
        rel_path="ultralytics/bbox/Eyeful_v2-Paired.pt",
        url="https://huggingface.co/ashllay/YOLO_Models/resolve/main/bbox/Eyeful_v2-Paired.pt",
        description="Eyeful v2 paired iris/lashes detector (Zone 4-2 Eyes Detailer)",
    ),
    ModelSpec(
        key="hand_yolov8s",
        group="detailers",
        rel_path="ultralytics/bbox/hand_yolov8s.pt",
        url="https://huggingface.co/Bingsu/adetailer/resolve/main/hand_yolov8s.pt",
        description="YOLOv8s hand detector (Zone 4-3 Hands Detailer)",
    ),
    ModelSpec(
        key="foot_yolov8x",
        group="detailers",
        rel_path="ultralytics/bbox/foot-yolov8x-v20.pt",
        url="https://huggingface.co/vladmandic/yolo-detailers/resolve/main/foot-yolov8x-v20.pt",
        description="YOLOv8x feet/lower-body detector (Zone 4-4 Feet Detailer)",
    ),
    # Group: seedvr2 (Zone 5-1/5-2 Next-Gen 1-Step 2K AI Upscaler)
    ModelSpec(
        key="seedvr2_3b_int8",
        group="seedvr2",
        rel_path="diffusion_models/seedvr2_3b_int8_convrot.safetensors",
        url="https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors",
        description="SeedVR2 3B INT8 1-step restoration & 2K upscaler (Zone 5-1 / 5-2)",
    ),
    ModelSpec(
        key="seedvr2_vae",
        group="seedvr2",
        rel_path="vae/seedvr2_ema_vae_fp16.safetensors",
        url="https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/vae/seedvr2_ema_vae_fp16.safetensors",
        description="SeedVR2 dedicated EMA FP16 VAE (Zone 5-1 / 5-2)",
    ),
    # Group: intimate (Opt-in Zone 4-5)
    ModelSpec(
        key="intimate_yolo",
        group="intimate",
        rel_path="ultralytics/bbox/vagina-v4.2.pt",
        url="https://huggingface.co/kuuroo/U_ltralytics/resolve/main/bbox/vagina-v4.2.pt",
        description="Optional Zone 4-5 anatomy YOLO detector (swappable with any body/chest/custom .pt)",
    ),
]

SPECIALIZED_DETECTOR_NOTE = (
    "Note on Zone 4-5 (Optional Custom / Anatomy Detailer):\n"
    "  Zone 4-5 ships bypassed by default so SFW users never experience errors or extra\n"
    "  downloads unless enabled. Use 1-click Missing Models or `--group intimate`,\n"
    "  or swap [4-5a] freely with any custom YOLO .pt inside models/ultralytics/bbox/."
)


def detect_models_dir() -> pathlib.Path:
    here = pathlib.Path(__file__).resolve()
    candidates = [
        here.parents[2] / "models",
        here.parent / "models",
        pathlib.Path.cwd() / "models",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return here.parents[2] / "models"


def format_bytes(num_bytes: int) -> str:
    units = ("B", "KB", "MB", "GB")
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def download_file(spec: ModelSpec, models_dir: pathlib.Path, force: bool = False) -> None:
    dest = models_dir / spec.rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"[SKIP] {spec.key}: already exists at {dest}")
        return

    tmp_path = dest.with_name(dest.name + ".part")
    print(f"[DOWN] {spec.key} -> {dest}")
    print(f"       URL: {spec.url}")

    req = urllib.request.Request(spec.url, headers={"User-Agent": "ComfyUI-Krea2-Studio-Pack/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out_f:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            chunk_size = 1024 * 256
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = (downloaded / total) * 100.0
                    print(
                        f"\r       {pct:5.1f}% ({format_bytes(downloaded)} / {format_bytes(total)})",
                        end="",
                        flush=True,
                    )
                else:
                    print(f"\r       {format_bytes(downloaded)}", end="", flush=True)
        print()
        tmp_path.replace(dest)
        print(f"[DONE] Saved {dest}")
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        print(f"\n[FAIL] {spec.key}: {exc}", file=sys.stderr)
        raise


def print_catalog(models_dir: pathlib.Path) -> None:
    print(f"Target models directory: {models_dir}\n")
    current_group = None
    for m in MODELS:
        if m.group != current_group:
            current_group = m.group
            print(f"[{current_group.upper()}]")
        exists = (models_dir / m.rel_path).exists()
        status = "INSTALLED" if exists else "missing"
        print(f"  - {m.key:16s} [{status:9s}] -> {m.rel_path}")
        print(f"    {m.description}")
        print(f"    {m.url}")
    print("\n" + SPECIALIZED_DETECTOR_NOTE)


def interactive_select(models_dir: pathlib.Path, force: bool) -> int:
    print("=== Krea 2 Studio Pack v2.0 — Optional & Shared Model Downloader ===")
    print(f"Models directory: {models_dir}\n")
    print("Choose a group to download:")
    print("  1. encoders   — Krea 2 Qwen3-VL-4B INT8 text encoder + qwen_image_vae")
    print("  2. loras      — Identity Edit V2 r128 + AliveAi Outfit Transfer LoRAs")
    print("  3. detailers  — Zone 4-1..4-4 Detailers (SAM ViT-B, Face, Eyeful Eyes, Hands, Feet)")
    print("  4. seedvr2    — Zone 5-1/5-2 SeedVR2 3B INT8 + EMA VAE")
    print("  5. all        — Download all 11 core/SFW models above (excludes opt-in intimate)")
    print("  6. intimate   — Opt-in Zone 4-5 custom anatomy YOLO detector")
    print("  7. list       — Show status & URLs only")
    print("  0. exit\n")

    choice = input("Enter choice [0-7]: ").strip()
    mapping = {
        "1": "encoders",
        "2": "loras",
        "3": "detailers",
        "4": "seedvr2",
        "5": "all",
        "6": "intimate",
    }
    if choice == "0" or not choice:
        return 0
    if choice == "7":
        print_catalog(models_dir)
        return 0
    if choice not in mapping:
        print(f"Invalid selection: {choice}", file=sys.stderr)
        return 1

    group = mapping[choice]
    selected = [m for m in MODELS if m.group != "intimate"] if group == "all" else [m for m in MODELS if m.group == group]
    for spec in selected:
        download_file(spec, models_dir, force=force)
    print("\n" + SPECIALIZED_DETECTOR_NOTE)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download shared Krea 2 encoders/VAE/LoRAs and optional Detailer/SeedVR2 models for ComfyUI-Krea2-Studio-Pack."
    )
    parser.add_argument("--models-dir", type=pathlib.Path, default=None, help="Path to ComfyUI/models directory.")
    parser.add_argument("--list", action="store_true", help="List all models, target paths, URLs, and status.")
    parser.add_argument(
        "--group",
        choices=["encoders", "loras", "detailers", "seedvr2", "intimate", "all"],
        default=None,
        help="Download all models in the specified group ('all' downloads all SFW groups).",
    )
    parser.add_argument("--item", action="append", choices=[m.key for m in MODELS], default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    models_dir = args.models_dir.resolve() if args.models_dir else detect_models_dir()
    if args.list:
        print_catalog(models_dir)
        return 0
    if not args.group and not args.item:
        return interactive_select(models_dir, force=args.force)

    targets: list[ModelSpec] = []
    if args.group:
        if args.group == "all":
            targets.extend(m for m in MODELS if m.group != "intimate")
        else:
            targets.extend(m for m in MODELS if m.group == args.group)
    if args.item:
        by_key = {m.key: m for m in MODELS}
        for k in args.item:
            if by_key[k] not in targets:
                targets.append(by_key[k])

    for spec in targets:
        download_file(spec, models_dir, force=args.force)
    print("\n" + SPECIALIZED_DETECTOR_NOTE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from pathlib import Path

from .rednode_v2_patch import ensure_sageattention_safe_fallback
from .studio_controllers import (
    Krea2StudioDetailDaemonPatcher,
    Krea2StudioFinalSaveGate,
    Krea2StudioModeSwitch,
    Krea2StudioOptionalRoute,
    Krea2StudioPreviewPolishSwitch,
    Krea2StudioQualityMaster,
    Krea2StudioResolutionSelector,
    Krea2StudioSeedVariance,
    Krea2StudioVRAMCleanup,
)

try:
    ensure_sageattention_safe_fallback()
except Exception:
    pass

NODE_CLASS_MAPPINGS = {
    "Krea2StudioModeSwitch": Krea2StudioModeSwitch,
    "Krea2StudioResolutionSelector": Krea2StudioResolutionSelector,
    "Krea2StudioPreviewPolishSwitch": Krea2StudioPreviewPolishSwitch,
    "Krea2StudioFinalSaveGate": Krea2StudioFinalSaveGate,
    "Krea2StudioDetailDaemonPatcher": Krea2StudioDetailDaemonPatcher,
    "Krea2StudioQualityMaster": Krea2StudioQualityMaster,
    "Krea2StudioVRAMCleanup": Krea2StudioVRAMCleanup,
    "Krea2StudioSeedVariance": Krea2StudioSeedVariance,
    "Krea2StudioOptionalRoute": Krea2StudioOptionalRoute,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2StudioModeSwitch": "Krea 2 Studio Mode Switch (T2I / I2I / Inpaint)",
    "Krea2StudioResolutionSelector": "Krea 2 Studio Resolution Preset Selector",
    "Krea2StudioPreviewPolishSwitch": "Krea 2 Studio 4-Stage Preview & Polish Switch",
    "Krea2StudioFinalSaveGate": "Krea 2 Studio Smart Final Save Gate",
    "Krea2StudioDetailDaemonPatcher": "Krea 2 Studio Detail Daemon Patcher",
    "Krea2StudioQualityMaster": "Krea 2 Studio Quality Master Finisher",
    "Krea2StudioVRAMCleanup": "Krea 2 Studio VRAM Cleanup Pass-Through",
    "Krea2StudioSeedVariance": "Krea 2 Studio Seed Variance Enhancer",
    "Krea2StudioOptionalRoute": "Krea 2 Studio Optional Branch Router",
}

# Coexist cleanly when a separate local ComfyUI-Krea2-CharacterRef pack is installed alongside this pack.
def _has_local_charref() -> bool:
    if (Path(__file__).parent.parent / "ComfyUI-Krea2-CharacterRef").is_dir():
        return True
    try:
        import folder_paths
        for custom_dir in folder_paths.get_folder_paths("custom_nodes"):
            if (Path(custom_dir) / "ComfyUI-Krea2-CharacterRef").is_dir():
                return True
    except Exception:
        pass
    return False


if not _has_local_charref():
    from .attention_assist import Krea2AttentionIdentityAssist
    from .factory import Krea2CharacterFactoryEncode, Krea2CharacterSaveName
    from .nodes import (
        Krea2CharacterPrompt,
        Krea2CharacterReferenceEncode,
        Krea2CharacterReferenceSimple,
        Krea2MultiCharacterReferenceEncode,
    )
    from .reinforcer import Krea2IdentityReinforcer

    NODE_CLASS_MAPPINGS.update({
        "Krea2CharacterReferenceEncode": Krea2CharacterReferenceEncode,
        "Krea2CharacterReferenceSimple": Krea2CharacterReferenceSimple,
        "Krea2MultiCharacterReferenceEncode": Krea2MultiCharacterReferenceEncode,
        "Krea2CharacterFactoryEncode": Krea2CharacterFactoryEncode,
        "Krea2CharacterSaveName": Krea2CharacterSaveName,
        "Krea2CharacterPrompt": Krea2CharacterPrompt,
        "Krea2IdentityReinforcer": Krea2IdentityReinforcer,
        "Krea2AttentionIdentityAssist": Krea2AttentionIdentityAssist,
    })
    NODE_DISPLAY_NAME_MAPPINGS.update({
        "Krea2CharacterReferenceEncode": "Krea 2 Character Reference Encode",
        "Krea2CharacterReferenceSimple": "Krea 2 Character Reference (Simple)",
        "Krea2MultiCharacterReferenceEncode": "Krea 2 Multi-Character Reference (Face/Outfit Split & V2 Lock)",
        "Krea2CharacterFactoryEncode": "Krea 2 Character Factory AIO (Create / Face Lock / Outfit Transfer)",
        "Krea2CharacterSaveName": "Krea 2 Character Save Prefix",
        "Krea2CharacterPrompt": "Krea 2 Character Prompt",
        "Krea2IdentityReinforcer": "Krea 2 Identity Reinforcer",
        "Krea2AttentionIdentityAssist": "Krea 2 Attention Identity Assist",
    })

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

from .nodes import (
    Krea2CharacterPrompt,
    Krea2CharacterReferenceEncode,
    Krea2CharacterReferenceSimple,
    Krea2MultiCharacterReferenceEncode,
)
from .reinforcer import Krea2IdentityReinforcer
from .attention_assist import Krea2AttentionIdentityAssist
from .factory import Krea2CharacterFactoryEncode, Krea2CharacterSaveName
from .studio_controllers import (
    ZImageAIOController,
    ZImageResolutionSelector,
    ZImageGachaMasterSwitch,
    ZImageFinalSaveGate,
    ZImageDetailDaemonPatcher,
    ZImageQualityMaster,
)
from .rednode_v2_patch import ensure_sageattention_safe_fallback

try:
    ensure_sageattention_safe_fallback()
except Exception:
    pass

NODE_CLASS_MAPPINGS = {
    "Krea2CharacterReferenceEncode": Krea2CharacterReferenceEncode,
    "Krea2CharacterReferenceSimple": Krea2CharacterReferenceSimple,
    "Krea2MultiCharacterReferenceEncode": Krea2MultiCharacterReferenceEncode,
    "Krea2CharacterFactoryEncode": Krea2CharacterFactoryEncode,
    "Krea2CharacterSaveName": Krea2CharacterSaveName,
    "Krea2CharacterPrompt": Krea2CharacterPrompt,
    "Krea2IdentityReinforcer": Krea2IdentityReinforcer,
    "Krea2AttentionIdentityAssist": Krea2AttentionIdentityAssist,
    "ZImageAIOController": ZImageAIOController,
    "ZImageResolutionSelector": ZImageResolutionSelector,
    "ZImageGachaMasterSwitch": ZImageGachaMasterSwitch,
    "ZImageFinalSaveGate": ZImageFinalSaveGate,
    "ZImageDetailDaemonPatcher": ZImageDetailDaemonPatcher,
    "ZImageQualityMaster": ZImageQualityMaster,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2CharacterReferenceEncode": "Krea 2 Character Reference Encode",
    "Krea2CharacterReferenceSimple": "Krea 2 Character Reference (Simple)",
    "Krea2MultiCharacterReferenceEncode": "Krea 2 Multi-Character Reference (Face/Outfit Split & V2 Lock)",
    "Krea2CharacterFactoryEncode": "Krea 2 Character Factory AIO (Create / Face Lock / Outfit Transfer)",
    "Krea2CharacterSaveName": "Krea 2 Character Save Prefix",
    "Krea2CharacterPrompt": "Krea 2 Character Prompt",
    "Krea2IdentityReinforcer": "Krea 2 Identity Reinforcer",
    "Krea2AttentionIdentityAssist": "Krea 2 Attention Identity Assist",
    "ZImageAIOController": "Krea 2 AIO Mode Switch (T2I / I2I / Inpaint)",
    "ZImageResolutionSelector": "Krea 2 Resolution Preset Selector",
    "ZImageGachaMasterSwitch": "Krea 2 4-Stage Preview & Polish Switch",
    "ZImageFinalSaveGate": "Krea 2 Smart Final Save Gate",
    "ZImageDetailDaemonPatcher": "Krea 2 Detail Daemon Patcher",
    "ZImageQualityMaster": "Krea 2 Quality Master Finisher",
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

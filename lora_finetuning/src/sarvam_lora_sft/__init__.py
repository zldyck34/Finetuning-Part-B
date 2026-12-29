"""LoRA fine-tuning of the Hindi to English speech model."""

import sys
from pathlib import Path

# data_preparation/ sits next to lora_finetuning/ in the repo and is not installed as a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from .audio_validation import AudioValidationConfig, AudioValidationResult, inspect_audio
from .manifest import (
    FieldPaths,
    ManifestValidationReport,
    PairRecord,
    PathRoots,
    WordSpan,
    iter_pairs,
    validate_manifest,
)

__all__ = [
    "AudioValidationConfig",
    "AudioValidationResult",
    "FieldPaths",
    "ManifestValidationReport",
    "PairRecord",
    "PathRoots",
    "WordSpan",
    "inspect_audio",
    "iter_pairs",
    "validate_manifest",
]

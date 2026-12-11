"""Modifications 1 & 2 (and their parameter-matched controls C1a/C1b/C1c/C2)
for the DCASE 2026 Task 1 CP-JKU replication. See INTEGRATION.md.

No module in this package imports an LLM/GPT client, a prompt template, or any
network call for text generation -- metadata_text.py builds plain templated
strings from raw metadata fields only.
"""
from .mamba_block import BiMambaEncoder
from .coattention import M2CoAttentionFusion
from .controls import C1aAttentionPool, C1bTransformer, C1cWithinWindowMamba, C2DeepMLP
from .metadata_text import templated_metadata_to_text, metadata_to_templated_texts
from .arm import (
    ARM_CHOICES,
    build_lclap_audio_arm_embedding_model,
    build_lclap_coattention_arm_embedding_model,
)

__all__ = [
    "ARM_CHOICES",
    "BiMambaEncoder",
    "M2CoAttentionFusion",
    "C1aAttentionPool",
    "C1bTransformer",
    "C1cWithinWindowMamba",
    "C2DeepMLP",
    "templated_metadata_to_text",
    "metadata_to_templated_texts",
    "build_lclap_audio_arm_embedding_model",
    "build_lclap_coattention_arm_embedding_model",
]

"""No-LLM metadata-text templating for Modification 2.

CP-JKU's baseline (and this proposal's first revision) fed RoBERTa a 1-2
sentence summary that GPT-5.4-mini wrote from the clip's metadata. The
course decided against any GPT/LLM step anywhere, so this module builds a
plain templated string directly from the raw metadata fields instead --
title, tags, description, concatenated with fixed connective text. No model
call, no cache, nothing to rate-limit.

This is a real quality tradeoff, not a free lunch: RoBERTa is pretrained on
natural prose, and raw title/tag text is more telegraphic than an
LLM-smoothed sentence, so this stream may carry less signal than before.
That cost is accepted as the price of the no-LLM-reliance decision.
"""
from __future__ import annotations

from typing import Any

TITLE_KEYS = ("title",)
TAGS_KEYS = ("tags", "keywords")
DESCRIPTION_KEYS = ("description", "desc")


def _first_present(metadata_item: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = metadata_item.get(key)
        if value:
            return value
    return None


def _tags_to_text(tags: Any) -> str:
    if isinstance(tags, (list, tuple)):
        return ", ".join(str(t).strip() for t in tags if str(t).strip())
    return str(tags).strip()


def templated_metadata_to_text(metadata_item: dict[str, Any] | None) -> str:
    """One clip's metadata -> one templated string. Empty/missing fields are
    simply omitted from the template (not replaced by a placeholder), so an
    all-missing clip yields the empty string -- which the caller should route
    to the same learned "missing" token used by modality dropout.
    """
    if not metadata_item:
        return ""
    title = _first_present(metadata_item, TITLE_KEYS)
    tags = _first_present(metadata_item, TAGS_KEYS)
    description = _first_present(metadata_item, DESCRIPTION_KEYS)

    parts = []
    if title:
        parts.append(str(title).strip().rstrip("."))
    if tags:
        tags_text = _tags_to_text(tags)
        if tags_text:
            parts.append(f"Tags: {tags_text}")
    if description:
        parts.append(str(description).strip())

    if not parts:
        return ""
    return ". ".join(parts) + "."


def metadata_to_templated_texts(
    metadata: list[dict[str, Any]] | None,
    *,
    batch_size: int,
) -> list[str]:
    if metadata is None:
        return [""] * batch_size
    return [templated_metadata_to_text(item) for item in metadata]

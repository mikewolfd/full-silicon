"""Joint image+transcript prompting for schema-constrained KIE, landed 2026-12-04)."""

from __future__ import annotations

JOINT_KIE_PREFIX = (
    "A dedicated OCR model produced the verbatim transcript of this same image shown below. "
    "Use the image for layout (which value belongs to which label, row, column, subtotal or total) "
    "and copy text and digits exactly from the transcript.\n"
    "OCR transcript:\n<transcript>\n{transcript}\n</transcript>\n\n"
)


def build_joint_kie_prompt(task_prompt: str, transcript: str | None) -> str:
    """Prepend the joint-KIE transcript prefix to ``task_prompt``.

    With a non-empty ``transcript`` this is the E2B KIE default for dense receipts, tables
    and forms. With ``None`` or an empty transcript the task prompt passes through
    unchanged (plain image-only KIE), so callers can wire an optional transcript source
    without branching.
    """
    if not transcript:
        return task_prompt
    return JOINT_KIE_PREFIX.format(transcript=transcript) + task_prompt


__all__ = ["JOINT_KIE_PREFIX", "build_joint_kie_prompt"]

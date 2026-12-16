"""Zero-MLX structural PDF packet boundary detector for `fast-ocr`.

Re-exports the pure-stdlib core from `fast_shared.doc_hygiene` (`aggregate="sum"`,
page-0 header-rule filtering, `< 5 ms/page`, zero MLX / `fast_decision_models`).
"""

from __future__ import annotations

from fast_shared.doc_hygiene import (
    PacketBoundaryCandidate,
    PacketBoundaryDecision,
    collect_structural_packet_candidates,
    compute_lexical_adjacent_cosines,
    detect_cohesive_single_container,
    detect_pdf_packet_boundaries,
    extract_page_number,
    is_printed_heading_line,
)

__all__ = [
    "PacketBoundaryCandidate",
    "PacketBoundaryDecision",
    "collect_structural_packet_candidates",
    "compute_lexical_adjacent_cosines",
    "detect_cohesive_single_container",
    "detect_pdf_packet_boundaries",
    "extract_page_number",
    "is_printed_heading_line",
]

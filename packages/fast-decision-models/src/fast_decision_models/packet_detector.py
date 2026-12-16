"""Zero-GPU page-to-page multi-document packet boundary detector.

Combines the shared pure-stdlib structural core in `fast_shared.doc_hygiene`
(`aggregate="max"`) with domain-specific legislative/hearing transition detectors
(bidirectional Rule XI disclosure forms, testimony/biography transitions, GAO
and budget mastheads, two-column layout ordering, optional PyMuPDF vector
dividers, and adjacent-passage embedding similarity drops).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import statistics
from typing import Any, Mapping, Sequence

import numpy as np

from fast_shared.doc_hygiene import (
    PacketBoundaryCandidate as BoundaryCandidate,
    _LETTER_SAL_RE,
    _NON_AUTHOR_STATEMENT_RE,
    collect_structural_packet_candidates as _collect_core_candidates,
    compute_lexical_adjacent_cosines,
    detect_cohesive_single_container as _detect_core_cohesive,
    extract_page_number,
    is_printed_heading_line,
    score_packet_boundary_candidates,
    strip_invisible,
)

_WIN_SPLIT_RE = re.compile(r"\n*\[\.\.\.\s*(?:p3 rescue|page\s+\d+\s+tail)\s*\.\.\.\]\n*", re.IGNORECASE)
_TRANSCRIPT_MASTHEAD_RE = re.compile(
    r"\b(?:S\.\s*HRG\.|H\.\s*HRG\.|HEARING\s+BEFORE\s+THE|MARKUP\s+BEFORE\s+THE|"
    r"U\.S\.\s+GOVERNMENT\s+(?:PRINTING|PUBLISHING)\s+OFFICE|[A-Z]+\s+MEETING\s+TRANSCRIPT)\b",
    re.IGNORECASE,
)
_TTF_RE = re.compile(r"\btruth\s+in\s+testimony\b|\bclause\s+2\s*\(\s*g\s*\)\s*\(\s*5\s*\)\s+of\s+rule\s+xi\b", re.IGNORECASE)
_TTF_SUPPORT_RE = re.compile(r"\b(?:disclosure\s+form|federal\s+grant|foreign\s+government|rule\s+xi)\b", re.IGNORECASE)
_TTF_P1_FORM_RE = re.compile(r"\bfederal\s+grants\s+or\s+contracts\b.*?\brelevant\s+to\s+the\s+subject\s+matter\b", re.IGNORECASE | re.DOTALL)
_TESTIMONY_HEAD_RE = re.compile(
    r"^\s*(?:written\s+)?(?:testimony|prepared\s+statement|written\s+statement|statement)\s+of\s+[A-Z]|"
    r"\bthank\s+you\s+for\s+(?:the\s+opportunity\s+to\s+(?:testify|appear)|inviting\s+me\s+to\s+(?:testify|appear))\b|"
    r"\bconcludes\s+my\s+(?:prepared\s+|written\s+)?(?:testimony|statement)\b",
    re.IGNORECASE | re.MULTILINE,
)
_SALUTATION_RE = re.compile(r"\b(?:chairman|chairwoman|chair|ranking\s+member)\b[^.\n]{0,60}(?:,|and\s+(?:distinguished\s+)?members)", re.IGNORECASE)
_FIRST_PERSON_RE = re.compile(r"\b(?:I\s+(?:am|have|would|urge|appreciate|welcome)|my\s+(?:testimony|statement|colleagues|name\s+is)|we\s+(?:have|urge|recommend))\b")
_BIO_HEAD_RE = re.compile(
    r"^\s*(?:biography|biographical\s+(?:sketch|information)|curriculum\s+vitae|r[\u00e9e]sum[\u00e9e]|speaker\s+bio(?:graphy)?|about\s+the\s+witness)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_BIO_CAREER_RE = re.compile(
    r"(?:\b(?:currently\s+serves\s+as|was\s+sworn\s+in\s+as|was\s+elected\s+to|previously\s+served\s+as|"
    r"most\s+recently\s+served\s+as|began\s+(?:his|her)\s+career|culminated\s+(?:his|her)\s+.*?career|"
    r"had\s+a\s+\d+-year\s+career|confirmed\s+the\s+nomination\s+of|long\s+and\s+distinguished\s+career|"
    r"graduated\s+(?:from|with)|earned\s+(?:a|his|her)\s+(?:B\.A\.|B\.S\.|M\.A\.|M\.S\.|M\.B\.A\.|J\.D\.|"
    r"Ph\.D\.|LL\.M\.|M\.D\.|bachelor|master|law\s+degree|doctorate)|Professional\s+Affiliations|"
    r"Flight\s+Information|Current\s+as\s+of)|(?:B\.A\.|B\.S\.|M\.A\.|M\.S\.|M\.B\.A\.|J\.D\.|Ph\.D\.|LL\.M\.|M\.D\.)\s+in\b)",
    re.IGNORECASE,
)
_BIO_DEGREE_RE = re.compile(r"\b(?:B\.A\.|B\.S\.|M\.A\.|M\.S\.|M\.B\.A\.|J\.D\.|Ph\.D\.|LL\.M\.|M\.D\.|magna\s+cum\s+laude|summa\s+cum\s+laude|Phi\s+Beta\s+Kappa)(?=\W|$)")
_BIO_3P_RE = re.compile(
    r"\b(?:Mr\.|Ms\.|Mrs\.|Dr\.|Gen\.|General|Admiral)\s+[A-Z][a-z]+(?:,|\s)+"
    r"(?:who\s+|is\b|was\b|has\b|serves\b|earned\b|graduated\b|received\b|joined\b|oversees\b|holds\b)|"
    r"\b(?:He|She)\s+(?:has|is|was|earned|graduated|received|serves|joined|holds)\b"
)
_BIO_NOT_LIST_RE = re.compile(r"\b(?:witness\s+list|panel\s+(?:i|ii|1|2)|summary\s+of\s+testimony|table\s+of\s+contents)\b", re.IGNORECASE)
_BIO_EDU_RE = re.compile(r"^\s*Education\s*:", re.IGNORECASE | re.MULTILINE)
_GAO_HIGHLIGHTS_RE = re.compile(r"\b(?:What\s+GAO\s+Found|Highlights\s+of\s+GAO-\d+)\b", re.IGNORECASE)
_GAO_PRINTED_MASTHEAD_RE = re.compile(
    r"^\s*(?:United\s+States\s+Government\s+Accountability\s+Office|Highlights\s+of\s+GAO-\d+-\d+[A-Z]?|GAO-\d{2}-\d+[A-Z]?\s*$)",
    re.IGNORECASE | re.MULTILINE,
)
_BUDGET_MASTHEAD_RE = re.compile(r"\bBUDGET\s+OFFICE\s+COST\s+ESTIMATE\b", re.IGNORECASE)


@dataclass(frozen=True)
class PacketDetectorProfile:
    """Development-fitted zero-GPU threshold profile for packet boundary detection."""

    decision_threshold: float = 3.0
    emb_drop_boost_threshold: float = 0.07
    lex_sim_boost_threshold: float = 0.10


@dataclass(frozen=True)
class PacketDecision:
    """Zero-GPU packet boundary decision and diagnostics for one document."""

    is_packet: bool
    score: float
    cohesive_guard: str | None
    candidates: tuple[BoundaryCandidate, ...]
    min_emb_cos: float | None
    max_emb_drop: float | None
    min_lex_cos: float | None
    max_lex_drop: float | None


DEFAULT_PACKET_DETECTOR_PROFILE = PacketDetectorProfile()


def clip_box(box: Sequence[float]) -> list[float] | None:
    """Clamp normalized [l, t, r, b] box to [0, 1]; return None for zero-area boxes."""
    l, t, r, b = (min(1.0, max(0.0, float(v))) for v in box)
    return None if (r <= l or b <= t) else [l, t, r, b]


def order_layout_units(units: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Order layout blocks in two-column reading order within bands delimited by spanning blocks."""
    ordered = sorted((dict(u) for u in units), key=lambda r: (r["bbox"][1], r["bbox"][0], str(r.get("id", ""))))
    left = [r for r in ordered if r["bbox"][2] <= 0.53]
    right = [r for r in ordered if r["bbox"][0] >= 0.47]
    if len(left) < 3 or len(right) < 3:
        return ordered
    col_ids = {id(r) for r in left} | {id(r) for r in right}
    spanning = [r for r in ordered if id(r) not in col_ids]
    remaining = [r for r in ordered if id(r) in col_ids]
    result: list[dict[str, Any]] = []
    for boundary in spanning + [None]:
        band = [r for r in remaining if boundary is None or r["bbox"][1] < boundary["bbox"][1]]
        result.extend(sorted(band, key=lambda r: (int(r["bbox"][0] >= 0.47), r["bbox"][1], r["bbox"][0])))
        band_ids = {id(r) for r in band}
        remaining = [r for r in remaining if id(r) not in band_ids]
        if boundary is not None:
            result.append(boundary)
    return result


def extract_pdf_pages_with_dividers(pdf_source: Path | bytes) -> list[dict[str, Any]] | None:
    """Extract normalized page text and horizontal vector dividers via PyMuPDF when available."""
    try:
        import fitz  # type: ignore
    except ImportError:
        return None
    open_kwargs = {"stream": pdf_source, "filetype": "pdf"} if isinstance(pdf_source, (bytes, bytearray)) else {"filename": str(pdf_source)}
    pages_out: list[dict[str, Any]] = []
    with fitz.open(**open_kwargs) as pdf:
        for idx, page in enumerate(pdf):
            w, h = float(page.rect.width), float(page.rect.height)
            if w <= 0.0 or h <= 0.0:
                continue
            transform = page.rotation_matrix
            units: list[dict[str, Any]] = []
            for block in page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT, sort=False).get("blocks", []):
                for line in block.get("lines", []):
                    text = "".join(span.get("text", "") for span in line.get("spans", []))
                    rect = fitz.Rect(line["bbox"]) * transform
                    bbox = clip_box([rect.x0 / w, rect.y0 / h, rect.x1 / w, rect.y1 / h])
                    if bbox and text.strip():
                        units.append({"id": f"n-{len(units) + 1}", "text": text, "bbox": bbox})
            ordered = order_layout_units(units)
            dividers: list[dict[str, Any]] = []
            for drawing in page.get_drawings():
                rect = fitz.Rect(drawing["rect"])
                a, b = fitz.Point(rect.x0, rect.y0) * transform, fitz.Point(rect.x1, rect.y1) * transform
                nx0, ny0, nx1, ny1 = a.x / w, a.y / h, b.x / w, b.y / h
                if abs(ny1 - ny0) <= 0.015 and abs(nx1 - nx0) >= 0.45:
                    dividers.append({"y": 0.5 * (ny0 + ny1), "x_span": [min(nx0, nx1), max(nx0, nx1)]})
            pages_out.append({
                "page_number": idx + 1,
                "text": "\n".join(u["text"] for u in ordered),
                "units": ordered,
                "horizontal_dividers": dividers,
            })
    return pages_out


def slice_pages_from_offsets(body: str, page_offsets: Sequence[int] | None) -> list[str]:
    """Split UTF-8 `body` string into non-empty cleaned page strings using UTF-8 byte offsets."""
    if not body:
        return []
    if not page_offsets:
        return [strip_invisible(body)]
    enc = body.encode("utf-8")
    n = len(enc)
    pages: list[str] = []
    for i, off in enumerate(page_offsets):
        s = max(0, min(int(off), n))
        e = max(s, min(int(page_offsets[i + 1]), n)) if i + 1 < len(page_offsets) else n
        pg = strip_invisible(enc[s:e].decode("utf-8", errors="replace"))
        if pg.strip():
            pages.append(pg)
    return pages or [strip_invisible(body)]


def pages_from_text_window(text: str) -> list[str]:
    """Split bounded text windows or form-feed text into virtual pages cleanly."""
    if not text:
        return []
    if "\f" in text:
        parts = [strip_invisible(p) for p in text.split("\f") if p.strip()]
        if len(parts) >= 2:
            return parts
    return [strip_invisible(p) for p in _WIN_SPLIT_RE.split(text) if p.strip()]


def detect_cohesive_single_container(pages: Sequence[str]) -> str | None:
    """Identify single cohesive proceedings/reports/questionnaires that must not trigger packet alerts."""
    return _detect_core_cohesive(pages, transcript_masthead_re=_TRANSCRIPT_MASTHEAD_RE)


def _is_testimony_page(pg: str) -> bool:
    if _NON_AUTHOR_STATEMENT_RE.search(pg):
        return bool(_SALUTATION_RE.search(pg) and _FIRST_PERSON_RE.search(pg))
    return bool(_TESTIMONY_HEAD_RE.search(pg) or (_SALUTATION_RE.search(pg) and _FIRST_PERSON_RE.search(pg)))


def _bio_score(pg: str) -> int:
    if _BIO_NOT_LIST_RE.search(pg[:500]) or _FIRST_PERSON_RE.search(pg):
        return 0
    head_hit = _BIO_HEAD_RE.search(pg[:500]) is not None
    career_hits = len(_BIO_CAREER_RE.findall(pg))
    deg_hits = len(_BIO_DEGREE_RE.findall(pg))
    p3_hits = len(_BIO_3P_RE.findall(pg))
    score = (3 if head_hit else 0) + min(3, career_hits) * 2 + min(2, deg_hits) + min(2, p3_hits) + (2 if _BIO_EDU_RE.search(pg) else 0)
    return score if (score >= 3 and (career_hits >= 1 or head_hit or (deg_hits >= 1 and p3_hits >= 1))) else 0


def _detect_legislative_domain_candidates(pages: Sequence[str]) -> list[BoundaryCandidate]:
    """Domain-specific disclosure-form, testimony/biography, GAO, and budget masthead detectors."""
    cands: list[BoundaryCandidate] = []
    if len(pages) == 1:
        txt = pages[0]
        m = _TTF_RE.search(txt)
        if m and m.start() >= 500:
            ctx, prefix = txt[max(0, m.start() - 300) : m.end() + 500], txt[: m.start()]
            if _TTF_SUPPORT_RE.search(ctx) and not _TTF_P1_FORM_RE.search(prefix) and (_is_testimony_page(prefix) or _LETTER_SAL_RE.search(prefix)):
                cands.append(BoundaryCandidate(0, "intra_ttf", 3.5, f"ttf_at_{m.start()}"))
        return cands

    ttf_pages = [i for i, p in enumerate(pages) if (_TTF_RE.search(p) and _TTF_SUPPORT_RE.search(p)) or (i == 0 and _TTF_P1_FORM_RE.search(p))]
    if ttf_pages:
        if 0 not in ttf_pages:
            first = ttf_pages[0]
            if sum(len(p.strip()) for p in pages[:first]) >= 150:
                cands.append(BoundaryCandidate(first, "ttf_appended", 3.5, f"ttf_page_{first + 1}"))
        else:
            for i in range(1, len(pages)):
                if i not in ttf_pages and (_is_testimony_page(pages[i]) or _bio_score(pages[i]) >= 4):
                    cands.append(BoundaryCandidate(i, "ttf_then_doc", 3.5, f"doc_page_{i + 1}"))
                    break

    test_pages = [i for i, p in enumerate(pages) if _is_testimony_page(p)]
    bio_scores = [(i, _bio_score(p)) for i, p in enumerate(pages)]
    strong_bios = [i for i, sc in bio_scores if sc >= 4]
    mod_bios = [i for i, sc in bio_scores if sc == 3]
    if test_pages and strong_bios:
        if min(test_pages) < max(strong_bios):
            b_idx = max(strong_bios)
            cands.append(BoundaryCandidate(b_idx, "testimony_to_bio", 3.0, f"test_{min(test_pages) + 1}_bio_{b_idx + 1}"))
        else:
            for b in strong_bios:
                hit = next((t for t in test_pages if b < t and len(pages[b].strip()) >= 180), None)
                if hit is not None:
                    cands.append(BoundaryCandidate(hit, "bio_to_testimony", 3.0, f"bio_{b + 1}_test_{hit + 1}"))
                    break
    elif test_pages and mod_bios and min(test_pages) < max(mod_bios):
        b_idx = max(mod_bios)
        cands.append(BoundaryCandidate(b_idx, "borderline_bio", 1.5, f"mod_bio_{b_idx + 1}"))

    if not _GAO_PRINTED_MASTHEAD_RE.search("\n".join(pages[:2])):
        for i in range(2, len(pages)):
            if _GAO_HIGHLIGHTS_RE.search(pages[i]):
                cands.append(BoundaryCandidate(i, "appended_gao", 3.0, f"gao_page_{i + 1}"))
                break

    if not _BUDGET_MASTHEAD_RE.search("\n".join(pages[:2])):
        for i in range(1, len(pages)):
            if _BUDGET_MASTHEAD_RE.search(pages[i][:600]):
                cands.append(BoundaryCandidate(i, "appended_budget_estimate", 3.0, f"budget_page_{i + 1}"))
                break
    return cands


def compute_embedding_adjacent_cosines(
    chunk_rows: Sequence[Mapping[str, Any]] | np.ndarray | None,
) -> tuple[list[tuple[int, int, float]], float | None, float | None]:
    """Compute consecutive L2-normalized cosine similarities across INT8/FP16/FP32 passage vectors."""
    if chunk_rows is None or len(chunk_rows) < 2:
        return [], None, None
    if isinstance(chunk_rows, np.ndarray):
        vecs = np.asarray(chunk_rows, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] < 2:
            return [], None, None
        ordered_pages = list(range(1, vecs.shape[0] + 1))
    else:
        ordered = sorted(chunk_rows, key=lambda r: (int(r.get("char_start", 0)), int(r.get("page", 0))))
        vecs = np.asarray([r["vector"] for r in ordered], dtype=np.float32)
        ordered_pages = [int(r.get("page", 0)) for r in ordered]
    vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    sims = np.sum(vecs[:-1] * vecs[1:], axis=1)
    pairs = [(ordered_pages[i], ordered_pages[i + 1], float(sims[i])) for i in range(len(sims))]
    min_c = float(np.min(sims))
    return pairs, min_c, float(np.median(sims)) - min_c


def collect_structural_candidates(
    pages: Sequence[str],
    *,
    layout_pages: Sequence[Mapping[str, Any]] | None = None,
) -> list[BoundaryCandidate]:
    """Extract scored page-to-page packet transition candidates from structural page cues."""
    dividers = [lp.get("horizontal_dividers") or () for lp in layout_pages] if layout_pages else None
    return _collect_core_candidates(
        pages,
        horizontal_dividers=dividers,
        exclude_page0_header_rules=False,
        correspondence_mode="honorable",
        stmt_skip_substrings=("summary of testimony", "contents"),
        extra_detectors=(_detect_legislative_domain_candidates,),
    )


def detect_packet_boundaries(
    pages: Sequence[str],
    *,
    chunk_rows: Sequence[Mapping[str, Any]] | np.ndarray | None = None,
    layout_pages: Sequence[Mapping[str, Any]] | None = None,
    profile: PacketDetectorProfile | None = None,
) -> PacketDecision:
    """Classify whether a page sequence bundles multiple distinct documents (`is_packet`)."""
    prof = profile or DEFAULT_PACKET_DETECTOR_PROFILE
    guard = detect_cohesive_single_container(pages)
    _, min_emb, max_emb_drop = compute_embedding_adjacent_cosines(chunk_rows)
    lex_sims = compute_lexical_adjacent_cosines(pages)
    min_lex = min(lex_sims) if lex_sims else None
    max_lex_drop = (float(statistics.median(lex_sims)) - min_lex) if (lex_sims and min_lex is not None) else None

    if guard is not None:
        return PacketDecision(False, 0.0, guard, (), min_emb, max_emb_drop, min_lex, max_lex_drop)
    cands = collect_structural_candidates(pages, layout_pages=layout_pages)
    if not cands:
        return PacketDecision(False, 0.0, None, (), min_emb, max_emb_drop, min_lex, max_lex_drop)

    is_pkt, total_score = score_packet_boundary_candidates(
        cands,
        aggregate="max",
        decision_threshold=prof.decision_threshold,
        min_lex_cos=min_lex,
        lex_sim_boost_threshold=prof.lex_sim_boost_threshold,
        max_emb_drop=max_emb_drop,
        emb_drop_boost_threshold=prof.emb_drop_boost_threshold,
    )
    return PacketDecision(
        is_pkt, total_score, None, tuple(cands),
        round(min_emb, 4) if min_emb is not None else None,
        round(max_emb_drop, 4) if max_emb_drop is not None else None,
        round(min_lex, 4) if min_lex is not None else None,
        round(max_lex_drop, 4) if max_lex_drop is not None else None,
    )


def fit_packet_detector_profile(
    pages_by_key: Mapping[str, Sequence[str]],
    labels_by_key: Mapping[str, bool],
    *,
    chunks_by_key: Mapping[str, Sequence[Mapping[str, Any]] | np.ndarray] | None = None,
) -> PacketDetectorProfile:
    """Fit threshold profile strictly on labelled development documents."""
    keys = sorted(labels_by_key)
    if not keys:
        raise ValueError("labels_by_key must be non-empty")
    y_true = np.array([1 if labels_by_key[k] else 0 for k in keys], dtype=np.int64)
    best = (-10**9, -1.0, 3.0, 0.07, 0.10)
    for dec_thr in (2.0, 2.5, 3.0, 3.5):
        for emb_boost in (0.04, 0.05, 0.07):
            for lex_boost in (0.10, 0.15, 0.20):
                prof = PacketDetectorProfile(dec_thr, emb_boost, lex_boost)
                preds = np.array(
                    [1 if detect_packet_boundaries(pages_by_key[k], chunk_rows=chunks_by_key.get(k) if chunks_by_key else None, profile=prof).is_packet else 0 for k in keys],
                    dtype=np.int64,
                )
                tp = int(np.sum((preds == 1) & (y_true == 1)))
                fp = int(np.sum((preds == 1) & (y_true == 0)))
                fn = int(np.sum((preds == 0) & (y_true == 1)))
                f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
                if (tp - fp, f1, dec_thr, emb_boost, -lex_boost) > (best[0], best[1], best[2], best[3], -best[4]):
                    best = (tp - fp, f1, dec_thr, emb_boost, lex_boost)
    return PacketDetectorProfile(best[2], best[3], best[4])


__all__ = [
    "BoundaryCandidate",
    "DEFAULT_PACKET_DETECTOR_PROFILE",
    "PacketDecision",
    "PacketDetectorProfile",
    "clip_box",
    "collect_structural_candidates",
    "compute_embedding_adjacent_cosines",
    "compute_lexical_adjacent_cosines",
    "detect_cohesive_single_container",
    "detect_packet_boundaries",
    "extract_page_number",
    "extract_pdf_pages_with_dividers",
    "fit_packet_detector_profile",
    "is_printed_heading_line",
    "order_layout_units",
    "pages_from_text_window",
    "slice_pages_from_offsets",
    "strip_invisible",
]

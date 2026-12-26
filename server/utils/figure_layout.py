"""Keep text inside figures via BabelDOC 0.8.2's native reference layout.

The detector reports figure regions, but the Rust paragraph finder still turns
their loose glyphs into fallback lines and draws translations over the artwork.
Characters inside a ``reference`` layout stay on the source page untouched, so
only the text lines that belong to a figure get such a box. No PDF overlay,
rasterization, installed package modification or prompt is involved.
"""
from __future__ import annotations

import copy
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache, partial
from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace

from utils import figure_fonts
from utils.hook_report import emit_marker, record as report_effect

logger = logging.getLogger(__name__)
FLAG = "--zotero-figure-text"
SUPPORTED_PAIRS = {("2.10.2", "0.8.2")}
TAG = "[FigureTextProtection]"

FIGURE_LABELS = {"figure", "picture", "image", "chart"}
CAPTION_LABELS = {"figure caption", "image caption", "chart caption", "figure title",
                  "chart title", "table caption", "table title", "table footnote"}
# Handled by the engine or by another policy. Never reclassify these.
RESERVED_LABELS = {"table", "isolate formula", "formula caption", "reference"}
# Share of a text line (not IoU: labels are tiny compared with their figure).
COVERAGE = 0.9
# A region this large relative to the figure is not a label inside it.
NESTED_AREA = 0.5
# Detector boxes can cut through a label on the border of the artwork.
EDGE_COVERAGE = 0.3
EDGE_AREA = 0.02
CAPTION_START = re.compile(
    r"^\s*(?:(?:fig(?:ure)?s?|table|scheme|algorithm)\b\.?\s*(?:\d|[IVX]+\b|[A-Z]\.?\d)|[图表]\s*\d)",
    re.IGNORECASE,
)


SUBCAPTION_START = re.compile(r"^\s*\(?[a-z]\)\s*(?=\S)", re.IGNORECASE)
NAME_WORD = re.compile(r"(?:[A-Z]\.?(?:-?[A-Z]\.)*|[A-Z][^\W\d_]*(?:[-'’.][^\W\d_]+)*\.?|d[aeiu]|del|della|van|von|der|den|bin|al|la|le)")
NOT_A_NAME = re.compile(
    r"\b(?:universit\w*|institut\w*|colleges?|schools?|departments?|dept|laborator\w*|labs?|cent(?:er|re)s?|"
    r"academy|research|inc|ltd|corp\w*|company|learning|robot\w*|vision|language|models?|control|"
    r"intelligence|science\w*|engineering|technology|usa|china|keywords?|index terms)\b", re.IGNORECASE)


def policy_supported():
    try:
        return (version("pdf2zh-next"), version("BabelDOC")) in SUPPORTED_PAIRS
    except PackageNotFoundError:
        return False


def warn_native_fallback():
    logger.warning(
        "%s enabled=true applied=false: 仅验证 pdf2zh-next 2.10.2 / BabelDOC 0.8.2；"
        "当前引擎版本未经验证，本次按原生方式翻译图片内文字。", TAG)
    report_effect("figures", "native")
    emit_marker("[ZOTERO:FIGURE-SKIP] native")


def _area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def coverage(inner, outer):
    """Share of ``inner`` lying within ``outer``."""
    area = _area(inner)
    if not area:
        return 0.0
    return _area((max(inner[0], outer[0]), max(inner[1], outer[1]),
                  min(inner[2], outer[2]), min(inner[3], outer[3]))) / area


@dataclass
class PagePlan:
    figures: int = 0
    captions: int = 0
    protected: list = field(default_factory=list)
    uncertain: int = 0
    subcaptions: int = 0
    authors: list = field(default_factory=list)


def _regions(result):
    regions = []
    for box in result.boxes:
        label = re.sub(r"[\s_-]+", " ", str(result.names[box.cls]).lower()).strip()
        regions.append((label, tuple(float(v) for v in box.xyxy)))
    return regions


def _inside_figure(bounds, figure, others):
    """True, False, or None when the evidence conflicts."""
    share = coverage(bounds, figure)
    edge = share < COVERAGE and _area(bounds) <= EDGE_AREA * _area(figure)
    for label, box in others:
        if coverage(bounds, box) < 0.5:
            continue
        if label in CAPTION_LABELS or label in RESERVED_LABELS:
            return False
        if edge and label == "abandon":
            continue
        # Prose, heading or page furniture. A small region wholly inside the
        # artwork is a label; a larger or protruding one competes with it.
        if coverage(box, figure) < COVERAGE or _area(box) > NESTED_AREA * _area(figure):
            return None
    return True if edge or share >= COVERAGE else None


def _line_text(line):
    return "".join(span.get("text", "") for span in line.get("spans", []))


def _is_subcaption(block):
    """``(a) Objects in a drawer`` describes the panel; ``(a)`` or ``(a) Fmax`` labels it."""
    text = " ".join(_line_text(line) for line in block.get("lines", []))
    # One block may hold a whole row: ``(a) Fmax (b) I0 (c) dI``.
    return bool(SUBCAPTION_START.match(text)) and any(
        len(re.findall(r"[^\W\d_]{3,}", part)) >= 2 for part in re.split(r"\(?\b[a-zA-Z]\)", text))


def _names(text):
    """Return ``(names, other)`` counts for a comma separated author line."""
    names = other = 0
    for part in re.split(r"[,;，]|\band\b|&", re.sub(r"[\d*†‡§¶∗#^]+", " ", text)):
        words = part.split()
        if not words:
            continue
        if 2 <= len(words) <= 5 and not NOT_A_NAME.search(part) and all(NAME_WORD.fullmatch(w) for w in words):
            names += 1
        else:
            other += 1
    return names, other


def author_lines(blocks, result):
    """Lines of the author list on the first page.

    Without figure labels the engine splits this area differently, and the
    translator then transliterates the names it used to copy.
    """
    lines = [(tuple(float(v) for v in line["bbox"]), _line_text(line))
             for block in blocks for line in block.get("lines", []) if _line_text(line).strip()]
    if not lines:
        return []
    limit = min((bounds[1] for bounds, text in lines if re.match(r"\s*abstract\b", text, re.IGNORECASE)),
                default=0.45 * max(bounds[3] for bounds, _ in lines))
    regions = _regions(result)
    claimed = [box for label, box in regions if label != "plain text"]
    found = []
    for bounds, text in lines:
        names, other = _names(text)
        if (bounds[3] <= limit and names >= 2 and other <= names // 3
                and not any(coverage(bounds, box) >= 0.5 for box in claimed)):
            found.append(bounds)
    kept = list(found)
    for label, box in regions:
        inside = [bounds for bounds, _ in lines if coverage(bounds, box) >= 0.5]
        # Keep a team name or homepage that belongs to the same text region.
        if label == "plain text" and 2 * sum(b in found for b in inside) > len(inside):
            kept.extend(b for b in inside if b not in kept and b[3] <= limit)
    return kept


def page_level_lines(doc, number):
    """Text drawn by the page itself, or None when nothing is nested.

    The engine erases translated glyphs from the page stream only. Text within
    a form XObject stays visible, so translating it would overlap.
    """
    import pymupdf

    with pymupdf.open() as copy_doc:
        copy_doc.insert_pdf(doc, from_page=number, to_page=number, links=False, annots=False, widgets=False)
        forms = copy_doc[0].get_xobjects()
        if not forms:
            return None
        for form in forms:
            copy_doc.update_stream(form[0], b" ")
        page = copy_doc.reload_page(copy_doc[0])
        return {(_line_text(line).strip(), round(line["bbox"][0]), round(line["bbox"][1]))
                for block in page.get_text("dict", flags=_text_flags())["blocks"] for line in block.get("lines", [])}


def _text_flags():
    import pymupdf
    # Only geometry is needed; do not decode embedded images.
    return pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES


def plan_page(blocks, result, page_lines=None):
    """Choose the source lines to keep. ``blocks`` are PyMuPDF text blocks.

    ``page_lines`` lazily returns what :func:`page_level_lines` does.
    """
    regions = _regions(result)
    figures = [box for label, box in regions if label in FIGURE_LABELS]
    others = [(label, box) for label, box in regions if label not in FIGURE_LABELS]
    plan = PagePlan(len(figures), sum(label in CAPTION_LABELS and "table" not in label
                                      for label, _ in others))
    if not figures:
        return plan
    for block in blocks:
        caption = False
        subcaption = _is_subcaption(block)
        for line in block.get("lines", []):
            text = _line_text(line)
            if not text.strip():
                continue
            bounds = tuple(float(v) for v in line["bbox"])
            figure = max(figures, key=lambda box: coverage(bounds, box))
            if coverage(bounds, figure) < EDGE_COVERAGE:
                continue
            # A caption the detector missed runs to the end of its text block.
            caption = caption or bool(CAPTION_START.match(text))
            if caption:
                continue
            decision = _inside_figure(bounds, figure, others)
            if decision and subcaption:
                erasable = page_lines() if page_lines else None
                if erasable is None or (text.strip(), round(bounds[0]), round(bounds[1])) in erasable:
                    plan.subcaptions += 1
                    continue
            if decision:
                plan.protected.append(bounds)
            elif decision is None:
                plan.uncertain += 1
    return plan


class FigureLayoutModel:
    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "model"), name)

    @property
    def font_mapper(self):
        return self.model.font_mapper

    @font_mapper.setter
    def font_mapper(self, value):
        self.model.font_mapper = value

    def handle_document(self, pages, mupdf_doc, translate_config, save_debug_image):
        import numpy as np

        totals = dict(count=0, figures=0, captions=0, uncertain=0)
        ocr = failed = False
        lines = []
        for page, original in self.model.handle_document(pages, mupdf_doc, translate_config, save_debug_image):
            number = page.page_number + 1
            config = getattr(translate_config, "_config", translate_config)
            # Automatic OCR may start after scan detection. Its text layer does
            # not describe the visible artwork.
            if getattr(config, "ocr_workaround", False):
                ocr = True
                yield page, original
                continue
            try:
                native = mupdf_doc[page.page_number]
                # The engine drops CropBox before layout, and both detector and
                # text extraction use unrotated coordinates. Refuse to guess if
                # that ever stops being true.
                if native.cropbox != native.mediabox:
                    raise ValueError("page still has a CropBox")
                blocks = native.get_text("dict", flags=_text_flags())["blocks"]
                plan = plan_page(blocks, original,
                                 lru_cache(None)(partial(page_level_lines, mupdf_doc, page.page_number)))
                if page.page_number == 0:
                    plan.authors = author_lines(blocks, original)
            except Exception:
                logger.warning("%s page=%s kept native: could not analyse figures", TAG, number, exc_info=True)
                failed = True
                yield page, original
                continue
            totals["count"] += len(plan.protected)
            totals["figures"] += plan.figures
            totals["captions"] += plan.captions
            totals["uncertain"] += plan.uncertain
            if plan.figures or plan.authors:
                lines.append(f"{TAG} page={number} figures={plan.figures} protected={len(plan.protected)} "
                             f"captions={plan.captions} uncertain={plan.uncertain} "
                             f"subcaption_lines={plan.subcaptions} author_lines={len(plan.authors)}")
            if not plan.protected and not plan.authors:
                yield page, original
                continue
            result = copy.copy(original)
            result.names = dict(original.names) if isinstance(original.names, dict) else dict(enumerate(original.names))
            class_id = max(result.names, default=-1) + 1
            result.names[class_id] = "reference"
            result.boxes = list(original.boxes) + [
                SimpleNamespace(xyxy=bounds, conf=np.float64(1.0), cls=class_id) for bounds in plan.protected + plan.authors]
            yield page, result
        status = "applied" if totals["count"] else "ocr" if ocr else "native" if failed else "none"
        report_effect("figures", status, **totals)
        # The engine hides INFO records of its worker, so print one block instead
        # of interrupting the progress display for every page.
        lines.append(f"{TAG} enabled=true status={status} figures={totals['figures']} protected={totals['count']} "
                     f"captions={totals['captions']} uncertain={totals['uncertain']} rasterized=0")
        emit_marker("\n" + "\n".join(lines))


def install_figure_layout_policy():
    """Install process-local hooks; the caller must invoke the returned restore."""
    if not policy_supported():
        warn_native_fallback()
        return lambda: None
    from babeldoc import rust_layout_service
    from pdf2zh_next import high_level

    native_needs = rust_layout_service.needs_characters
    native_config = high_level.create_babeldoc_config
    temporary_inputs = []

    def needs_characters(model):
        return native_needs(model.model if isinstance(model, FigureLayoutModel) else model)

    def create_config(*args, **kwargs):
        config = native_config(*args, **kwargs)
        try:
            temporary, renamed = figure_fonts.prepare_input(config)
        except Exception:
            logger.warning("%s could not check figure fonts; using the PDF as it is", TAG, exc_info=True)
        else:
            if temporary is not None:
                temporary_inputs.append(temporary)
                emit_marker(f"\n{TAG} renamed_fonts={renamed}")
        config.doc_layout_model = FigureLayoutModel(config.doc_layout_model)
        return config

    high_level.create_babeldoc_config = create_config
    rust_layout_service.needs_characters = needs_characters

    def restore():
        high_level.create_babeldoc_config = native_config
        rust_layout_service.needs_characters = native_needs
        for temporary in temporary_inputs:
            temporary.cleanup()
        temporary_inputs.clear()

    return restore

"""Position-aware text model shared by the PDF text layer and the OCR engine.

Both sources produce words with bounding boxes. We group them into lines and split each line
into *segments* wherever there is a wide horizontal gap. Segments keep their x-position, which
lets the rules extractor tell table columns and side-by-side blocks (Supplier | Receiver) apart.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median


@dataclass
class Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    conf: float = 100.0

    @property
    def xc(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)


@dataclass
class Segment:
    text: str
    x0: float
    x1: float
    words: list[Word]


@dataclass
class Line:
    words: list[Word]
    page: int
    segments: list[Segment] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "   ".join(seg.text for seg in self.segments)

    @property
    def y(self) -> float:
        return median(w.yc for w in self.words)


@dataclass
class PageText:
    page_number: int
    lines: list[Line]
    source: str  # "embedded" or "ocr"
    width: float
    height: float
    ocr_confidence: float | None = None
    preprocessing: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


@dataclass
class DocumentText:
    pages: list[PageText]

    @property
    def lines(self) -> list[Line]:
        return [line for page in self.pages for line in page.lines]

    @property
    def full_text(self) -> str:
        if len(self.pages) == 1:
            return self.pages[0].text
        return "\n\n".join(f"--- Page {p.page_number} ---\n{p.text}" for p in self.pages)

    @property
    def text_source(self) -> str:
        sources = {p.source for p in self.pages}
        return sources.pop() if len(sources) == 1 else "mixed"

    @property
    def ocr_confidence(self) -> float | None:
        values = [p.ocr_confidence for p in self.pages if p.ocr_confidence is not None]
        return round(sum(values) / len(values), 1) if values else None


def build_segments(words: list[Word], gap_factor: float = 1.1) -> list[Segment]:
    """Split a line's words into segments at gaps wider than ``gap_factor`` x text height."""
    if not words:
        return []
    words = sorted(words, key=lambda w: w.x0)
    height = median(w.height for w in words)
    segments: list[list[Word]] = [[words[0]]]
    for prev, word in zip(words, words[1:]):
        if word.x0 - prev.x1 > gap_factor * height:
            segments.append([word])
        else:
            segments[-1].append(word)
    return [Segment(" ".join(w.text for w in seg), seg[0].x0, seg[-1].x1, seg) for seg in segments]


def group_words_into_lines(words: list[Word], page: int, tolerance: float = 0.55) -> list[Line]:
    """Group words into text rows.

    Words are sorted by vertical centre and chained: a word joins the current row when its centre
    is within ``tolerance`` x median text height of the previous word's centre. Chaining (rather
    than comparing with the row average) keeps a label and its value together when their
    baselines differ by a few pixels, and tolerates slight residual skew in photographed pages.
    """
    words = [w for w in words if w.text.strip()]
    if not words:
        return []
    height = median(w.height for w in words)
    rows: list[list[Word]] = []
    previous_yc = None
    for word in sorted(words, key=lambda w: (w.yc, w.x0)):
        if rows and previous_yc is not None and word.yc - previous_yc <= tolerance * height:
            rows[-1].append(word)
        else:
            rows.append([word])
        previous_yc = word.yc
    lines = []
    for row in rows:
        row.sort(key=lambda w: w.x0)
        lines.append(Line(words=row, page=page, segments=build_segments(row)))
    return lines

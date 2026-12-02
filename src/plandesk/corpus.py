"""Turn the NIST PDFs into page-anchored, edition-tagged chunks.

Each chunk keeps the publication, edition and PDF page so every answer can
cite something a reader can open and check.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .editions import BY_KEY, EDITIONS

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    edition_key: str
    page: int
    text: str

    @property
    def edition(self):
        return BY_KEY[self.edition_key]

    @property
    def family(self) -> str:
        return self.edition.family

    def citation(self) -> str:
        return f"{self.edition.label}, PDF p. {self.page}"


_ALWAYS_DROP = (
    re.compile(r"^this publication is available free of charge from", re.I),
    re.compile(r"^https?://doi\.org/\S+$", re.I),
    re.compile(r"^\d{1,3}$"),  # bare page numbers
    re.compile(r"^[ivxlc]{1,6}$", re.I),  # roman page numbers
)


def normalize(text: str) -> str:
    """NFKC fixes PDF ligatures ("ﬂ" -> "fl") and odd spaces."""
    text = unicodedata.normalize("NFKC", text)
    return text.replace("­", "")


def _line_key(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def running_lines(pages: list[str], min_share: float = 0.3) -> set[str]:
    """Short lines repeated on many pages are running heads and footers."""
    seen: Counter[str] = Counter()
    for page in pages:
        seen.update({_line_key(ln) for ln in page.splitlines() if 0 < len(ln.strip()) <= 120})
    cutoff = max(3, int(min_share * len(pages)))
    return {k for k, n in seen.items() if n >= cutoff}


def clean_page(text: str, drop: set[str] | None = None) -> str:
    drop = drop or set()
    lines = []
    for ln in normalize(text).splitlines():
        s = ln.strip()
        if not s or _line_key(s) in drop or any(p.match(s) for p in _ALWAYS_DROP):
            continue
        lines.append(s)
    joined = "\n".join(lines)
    # Re-join words hyphenated across line breaks ("authenti-\ncator"), but
    # leave identifiers such as "800-\n63B" alone.
    joined = re.sub(r"([a-z])-\n([a-z])", r"\1\2", joined)
    joined = re.sub(r"\s*\n\s*", " ", joined)
    return re.sub(r"\s{2,}", " ", joined).strip()


def split_text(text: str, size: int = 1100, overlap: int = 200) -> list[str]:
    """Split on sentence boundaries into windows of roughly `size` characters."""
    sentences = re.split(r"(?<=[.;:])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > size:
            chunks.append(current.strip())
            current = current[-overlap:] if overlap else ""
            # start the carried-over tail at a word boundary
            current = current[current.find(" ") + 1 :] if " " in current else current
        current = f"{current} {sentence}" if current else sentence
    if current.strip():
        chunks.append(current.strip())
    return chunks


def build_chunks(raw_dir: Path = RAW_DIR) -> list[Chunk]:
    from pypdf import PdfReader

    out: list[Chunk] = []
    for ed in EDITIONS:
        reader = PdfReader(str(raw_dir / f"{ed.stem}.pdf"))
        pages = [normalize(p.extract_text() or "") for p in reader.pages]
        drop = running_lines(pages)
        for page_no, raw in enumerate(pages, start=1):
            text = clean_page(raw, drop)
            if len(text) < 80:
                continue
            for i, piece in enumerate(split_text(text)):
                out.append(Chunk(f"{ed.key}-p{page_no}-c{i}", ed.key, page_no, piece))
    return out


def save_chunks(chunks: list[Chunk], path: Path = CHUNKS_PATH) -> None:
    with path.open("w") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path = CHUNKS_PATH) -> list[Chunk]:
    with path.open() as fh:
        return [Chunk(**json.loads(line)) for line in fh]

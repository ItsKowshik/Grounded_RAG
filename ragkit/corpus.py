"""Load markdown documents and split them into paragraph-level chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: int
    title: str
    text: str

    @property
    def index_text(self) -> str:
        """Text used for indexing. The title helps short paragraphs match topic words."""
        return f"{self.title}. {self.text}"


def load_corpus(docs_dir: str | Path) -> list[Chunk]:
    """Read every *.md file in docs_dir. First '# ' line is the title; paragraphs become chunks."""
    docs_dir = Path(docs_dir)
    files = sorted(docs_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"no .md files found in {docs_dir}")

    chunks: list[Chunk] = []
    for path in files:
        raw = path.read_text(encoding="utf-8").strip()
        lines = raw.splitlines()
        if lines and lines[0].startswith("#"):
            title = lines[0].lstrip("# ").strip()
            body = "\n".join(lines[1:])
        else:
            title = path.stem.replace("_", " ")
            body = raw
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        for i, para in enumerate(paragraphs):
            chunks.append(Chunk(doc_id=path.stem, chunk_id=i, title=title, text=para))
    return chunks

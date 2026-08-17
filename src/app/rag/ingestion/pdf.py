from __future__ import annotations

import logging
from pathlib import Path

from pypdf import PdfReader

logger = logging.getLogger(__name__)

MAX_CHARS = 200_000


class PdfError(RuntimeError):
    """The upload could not be turned into text."""


class EmptyPdfError(PdfError):
    """The file parsed but yielded no text.
    """


def extract_pdf_text(path: Path) -> str:
    """All text in the document, pages separated by a blank line.

    Raises EmptyPdfError when nothing extractable is found. That case must not
    return "" -- an empty string handed to the extractor produces a confidently
    invented track, which then overwrites the real one.
    """
    try:
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
    except EmptyPdfError:
        raise
    except Exception as exc:
        raise PdfError(f"Could not read the PDF: {exc}") from exc

    # Page breaks are kept as blank lines. Layout is a real signal for the
    # model when it reads course tables, so this deliberately does not
    # normalise whitespace beyond trimming each page.
    text = "\n\n".join(page.strip() for page in pages if page.strip())

    if not text.strip():
        raise EmptyPdfError(
            "No text could be extracted. If this is a scanned document, it needs "
            "a text layer -- this system does not run OCR."
        )

    if len(text) > MAX_CHARS:
        logger.warning(
            "Truncating %s from %d to %d characters for extraction",
            path.name,
            len(text),
            MAX_CHARS,
        )
        text = text[:MAX_CHARS]

    return text


def looks_like_pdf(head: bytes) -> bool:
    """Whether a file's opening bytes are a PDF header.
    """
    return head.startswith(b"%PDF-")

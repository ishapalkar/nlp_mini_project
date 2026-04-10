"""
PDF text extraction utilities.
"""

from typing import BinaryIO

from PyPDF2 import PdfReader


def extract_text_from_pdf(file_obj: BinaryIO) -> str:
    """
    Extract and combine text from all PDF pages.
    """
    reader = PdfReader(file_obj)
    pages_text = []
    for page in reader.pages:
        pages_text.append((page.extract_text() or "").strip())
    combined = "\n".join([t for t in pages_text if t]).strip()
    return combined

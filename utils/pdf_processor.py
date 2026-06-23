from pypdf import PdfReader


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF file (fast, no OCR)."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"[Page {i + 1}]\n{text}")

    if not pages:
        raise ValueError(
            "No readable text found in PDF. "
            "Scanned/image-only PDFs are not supported."
        )

    return "\n\n".join(pages)

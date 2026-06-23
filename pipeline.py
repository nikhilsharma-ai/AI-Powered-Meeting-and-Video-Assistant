from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from dotenv import load_dotenv

load_dotenv()

from utils.hf_config import configure_hf_hub

configure_hf_hub()

from utils.audio_processor import (
    cleanup,
    is_media_file,
    is_pdf_file,
    process_media_input,
)
from utils.pdf_processor import extract_text_from_pdf
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_all
from core.rag_engine import build_rag_chain


def _run_stage(label: str, fn: Callable, *args, status_callback=None):
    if status_callback:
        status_callback(label)
    try:
        return fn(*args)
    except Exception as e:
        raise RuntimeError(f"Pipeline failed at [{label}]: {e}") from e


def _get_text_from_source(
    source: str,
    language: str,
    status_callback=None,
) -> tuple[str, str]:
    """Returns (text, source_type) where source_type is 'media' or 'pdf'."""
    if is_pdf_file(source):
        if status_callback:
            status_callback("Extracting text from PDF...")
        return extract_text_from_pdf(source), "pdf"

    if is_media_file(source) or source.startswith(("http://", "https://")):
        if status_callback:
            status_callback("Processing audio/video...")
        chunks, wav_path = process_media_input(source)
        try:
            if status_callback:
                status_callback(f"Transcribing ({language})...")
            text = transcribe_all(chunks, language=language)
        finally:
            cleanup(chunks, wav_path)
        return text, "media"

    raise ValueError(
        "Unsupported input. Upload a PDF, audio/video file, or provide a YouTube URL."
    )


def run_pipeline(
    source: str,
    language: str = "english",
    status_callback: Callable[[str], None] | None = None,
) -> dict:
    text, source_type = _get_text_from_source(source, language, status_callback)

    if not text.strip():
        raise ValueError("No content extracted from the input.")

    title = _run_stage("Generating title", generate_title, text, status_callback=status_callback)

    with ThreadPoolExecutor(max_workers=2) as executor:
        summary_future = executor.submit(summarize, text)
        extract_future = executor.submit(extract_all, text)
        summary = summary_future.result()
        extracted = extract_future.result()

    rag_chain = _run_stage(
        "Building knowledge base",
        build_rag_chain,
        text,
        source_type,
        status_callback=status_callback,
    )

    return {
        "title": title,
        "transcript": text,
        "summary": summary,
        "action_items": extracted["action_items"],
        "key_decisions": extracted["key_decisions"],
        "open_questions": extracted["open_questions"],
        "rag_chain": rag_chain,
        "source_type": source_type,
    }

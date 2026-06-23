import os
import glob
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from faster_whisper import WhisperModel

from utils.subprocess_utils import run_ffmpeg

SARVAM_PIECE_SECONDS = 25
SARVAM_STT_TRANSLATE_URL = "https://api.sarvam.ai/speech-to-text-translate"
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE = os.getenv("WHISPER_COMPUTE", "int8")

_whisper_model = None


def load_whisper_model() -> WhisperModel:
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = WhisperModel(
            WHISPER_MODEL,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE,
        )
    return _whisper_model


def transcribe_chunk_whisper(chunk_path: str, language: str | None = None) -> str:
    model = load_whisper_model()
    lang = None if language in (None, "auto") else language
    segments, _ = model.transcribe(
        chunk_path,
        language=lang,
        beam_size=1,
        vad_filter=True,
    )
    return " ".join(seg.text.strip() for seg in segments).strip()


def _send_to_sarvam(piece_path: str) -> str:
    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY is not set in environment / .env")

    sarvam_model = os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")
    headers = {"api-subscription-key": api_key}

    with open(piece_path, "rb") as f:
        files = {"file": (os.path.basename(piece_path), f, "audio/wav")}
        data = {"model": sarvam_model, "with_diarization": "false"}
        response = requests.post(
            SARVAM_STT_TRANSLATE_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=120,
        )

    if not response.ok:
        raise RuntimeError(
            f"Sarvam API error {response.status_code} on "
            f"{os.path.basename(piece_path)}: {response.text[:300]}"
        )

    return response.json().get("transcript", "")


def _split_chunk_for_sarvam(chunk_path: str) -> list[str]:
    base = chunk_path.replace(".wav", "")
    pattern = f"{base}_sv_%03d.wav"
    run_ffmpeg([
        "-i", chunk_path,
        "-f", "segment",
        "-segment_time", str(SARVAM_PIECE_SECONDS),
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        pattern,
    ])
    pieces = sorted(glob.glob(f"{base}_sv_*.wav"))
    return pieces


def _transcribe_sarvam_piece(piece_path: str) -> str:
    try:
        return _send_to_sarvam(piece_path)
    finally:
        if os.path.exists(piece_path):
            os.remove(piece_path)


def transcribe_chunk_sarvam(chunk_path: str, max_workers: int = 4) -> str:
    pieces = _split_chunk_for_sarvam(chunk_path)
    if not pieces:
        return _send_to_sarvam(chunk_path)

    results: list[str] = [""] * len(pieces)
    workers = min(max_workers, len(pieces))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(_transcribe_sarvam_piece, path): i
            for i, path in enumerate(pieces)
        }
        for future in as_completed(future_map):
            idx = future_map[future]
            results[idx] = future.result()

    return " ".join(r for r in results if r).strip()


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    lang = language.lower()
    if lang == "hinglish":
        return transcribe_chunk_sarvam(chunk_path)
    if lang == "hindi":
        return transcribe_chunk_whisper(chunk_path, language="hi")
    return transcribe_chunk_whisper(chunk_path, language="en")


def transcribe_all(chunks: list[str], language: str = "english") -> str:
    if not chunks:
        return ""

    parts = []
    for chunk in chunks:
        parts.append(transcribe_chunk(chunk, language=language))

    return " ".join(parts).strip()

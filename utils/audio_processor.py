import os
import re

import yt_dlp

from utils.subprocess_utils import run_ffmpeg

DOWNLOAD_DIR = "downloads"
UPLOAD_DIR = "uploads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".wma"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv", ".flv"}
MEDIA_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS


def is_media_file(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in MEDIA_EXTENSIONS


def is_pdf_file(path: str) -> bool:
    return path.lower().endswith(".pdf")


def _clean_yt_error(message: str) -> str:
    """Strip ANSI color codes and yt-dlp noise for UI-friendly errors."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", message or "")
    text = re.sub(r"\s+", " ", text).strip()
    if "HTTP Error 403" in text or "403: Forbidden" in text:
        return (
            "YouTube blocked the download (403 Forbidden). "
            "Try again in a moment, use a different video, or upload the audio file directly."
        )
    return text or "YouTube download failed."


def _youtube_opts(output_path: str, player_clients: list[str]) -> dict:
    return {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "128",
            }
        ],
        "extractor_args": {
            "youtube": {
                "player_client": player_clients,
            }
        },
        "retries": 3,
        "fragment_retries": 3,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }


def download_youtube_audio(url: str) -> str:
    # Use video id for a safe ASCII filename on Windows.
    output_path = os.path.join(DOWNLOAD_DIR, "%(id)s.%(ext)s")
    client_fallbacks = [
        ["android", "web"],
        ["ios", "web"],
        ["mweb", "web"],
        ["web"],
    ]

    last_error = "YouTube download failed."
    for clients in client_fallbacks:
        try:
            with yt_dlp.YoutubeDL(_youtube_opts(output_path, clients)) as ydl:
                info = ydl.extract_info(url, download=True)
                filename = os.path.splitext(ydl.prepare_filename(info))[0] + ".wav"
            if os.path.exists(filename):
                return filename
            raise RuntimeError("Download finished but audio file was not created.")
        except Exception as e:
            last_error = _clean_yt_error(str(e))

    raise RuntimeError(last_error)


def normalize_wav(wav_path: str) -> str:
    tmp_path = wav_path + ".norm.wav"
    run_ffmpeg(["-i", wav_path, "-ac", "1", "-ar", "16000", tmp_path])
    os.replace(tmp_path, wav_path)
    return wav_path


def convert_to_wav(input_path: str) -> str:
    base = os.path.splitext(os.path.basename(input_path))[0]
    output_path = os.path.join(UPLOAD_DIR, f"{base}_converted.wav")
    run_ffmpeg(["-i", input_path, "-ac", "1", "-ar", "16000", output_path])
    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = 8) -> list[str]:
    if not os.path.exists(wav_path):
        raise FileNotFoundError(f"WAV file not found: {wav_path}")

    base = os.path.splitext(os.path.basename(wav_path))[0]
    pattern = os.path.join(UPLOAD_DIR, f"{base}_chunk_%03d.wav")
    segment_seconds = chunk_minutes * 60

    run_ffmpeg([
        "-i", wav_path,
        "-f", "segment",
        "-segment_time", str(segment_seconds),
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        pattern,
    ])

    chunks = sorted(
        os.path.join(UPLOAD_DIR, f)
        for f in os.listdir(UPLOAD_DIR)
        if f.startswith(f"{base}_chunk_") and f.endswith(".wav")
    )
    return chunks


def cleanup(chunks: list[str], wav_path: str | None = None) -> None:
    for chunk in chunks:
        if os.path.exists(chunk):
            os.remove(chunk)
    if wav_path and os.path.exists(wav_path):
        os.remove(wav_path)


def process_media_input(source: str, chunk_minutes: int = 8) -> tuple[list[str], str]:
    if source.startswith("http://") or source.startswith("https://"):
        wav_path = download_youtube_audio(source)
        normalize_wav(wav_path)
    else:
        if not os.path.exists(source):
            raise FileNotFoundError(f"File not found: {source}")
        if not is_media_file(source):
            raise ValueError(f"Unsupported media format: {source}")
        wav_path = convert_to_wav(source)

    chunks = chunk_audio(wav_path, chunk_minutes=chunk_minutes)
    return chunks, wav_path

def _decode_output(data: bytes | None) -> str:
    if not data:
        return ""
    return data.decode("utf-8", errors="replace")


def run_ffmpeg(args: list[str]) -> None:
    """Run FFmpeg and raise a clean error on failure (Windows-safe decoding)."""
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg not found. Install FFmpeg and add it to your PATH.")

    result = subprocess.run(
        [ffmpeg, "-y", *args],
        capture_output=True,
    )
    if result.returncode != 0:
        stderr = _decode_output(result.stderr)
        raise RuntimeError(
            f"FFmpeg failed: {stderr[-500:] if stderr else 'unknown error'}"
        )

import os
import warnings


def configure_hf_hub() -> None:
    """Apply HuggingFace Hub settings from .env before model downloads."""
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token:
        os.environ["HF_TOKEN"] = token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
        return

    # Optional: silence unauthenticated-download warning when no token is configured.
    warnings.filterwarnings(
        "ignore",
        message=".*unauthenticated requests to the HF Hub.*",
        category=UserWarning,
    )

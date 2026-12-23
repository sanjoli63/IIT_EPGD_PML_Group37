"""Load persistent Kaggle credentials before KaggleHub is imported."""

import os
from pathlib import Path


def configure() -> None:
    """Set KAGGLE_API_TOKEN from the user's persistent token file."""
    if os.environ.get("KAGGLE_API_TOKEN"):
        return

    token_file = Path.home() / ".kaggle" / "access_token"
    if token_file.exists():
        token = token_file.read_text(encoding="utf-8").strip()
        if token:
            os.environ["KAGGLE_API_TOKEN"] = token

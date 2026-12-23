"""Authenticate with KaggleHub and download both project competitions.

Run once before training:
    python download_competitions.py

The first run may prompt for an API token. Generate it at:
https://www.kaggle.com/settings/api
"""

from pathlib import Path

from kaggle_auth import configure

configure()

import kagglehub


COMPETITIONS = {
    "track_a": "e-pgd-pml-fall-2026_a",
    "track_b": "hand-gesture-recognition-competition-track-b",
}


def ensure_login() -> None:
    """Require persistent credentials instead of prompting on every run."""
    try:
        user = kagglehub.whoami()
        print(f"Authenticated as: {user.get('username', 'Kaggle user')}")
    except Exception:
        raise SystemExit(
            "Kaggle authentication is not configured.\n"
            "Create a token at https://www.kaggle.com/settings/api and save it to:\n"
            f"{Path.home() / '.kaggle' / 'access_token'}"
        )


def main() -> None:
    ensure_login()
    project_dir = Path(__file__).resolve().parent
    print(f"Project directory: {project_dir}")

    for name, competition in COMPETITIONS.items():
        print(f"\nDownloading {name}: {competition}")
        path = kagglehub.competition_download(competition)
        print(f"{name} downloaded to: {path}")


if __name__ == "__main__":
    main()

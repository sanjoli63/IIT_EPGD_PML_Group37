"""Check persistent Kaggle authentication for this project."""

from pathlib import Path

from kaggle_auth import configure

configure()

import kagglehub


credentials_file = Path.home() / ".kaggle" / "kaggle.json"
access_token_file = Path.home() / ".kaggle" / "access_token"

has_access_token = access_token_file.exists() and bool(access_token_file.read_text(encoding="utf-8").strip())

if not credentials_file.exists() and not has_access_token:
    raise SystemExit(
        "Kaggle credentials were not found. Save your API token at:\n"
        f"{access_token_file}\n"
        "or place kaggle.json at:\n"
        f"{credentials_file}"
    )

print("Authenticated as:", kagglehub.whoami()["username"])

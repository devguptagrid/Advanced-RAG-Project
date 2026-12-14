"""Load local settings for OmniSearch AI."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


@dataclass(frozen=True)
class Settings:
    """Machine-specific settings shared by application components."""

    tessdata_dir: str | None = None


def load_settings(env_file: Path = Path(".env")) -> Settings:
    """Read settings, giving exported variables precedence over the file."""
    file_values = dotenv_values(env_file)
    tessdata_dir = os.environ.get(
        "OMNISEARCH_TESSDATA_DIR",
        file_values.get("OMNISEARCH_TESSDATA_DIR"),
    )
    return Settings(tessdata_dir=tessdata_dir or None)

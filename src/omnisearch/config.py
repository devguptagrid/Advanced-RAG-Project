"""Load local settings for OmniSearch AI."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


@dataclass(frozen=True)
class Settings:
    """Machine-specific settings shared by application components."""

    tesseract_cmd: str | None = None


def load_settings(env_file: Path = Path(".env")) -> Settings:
    """Read settings, giving exported variables precedence over the file."""
    file_values = dotenv_values(env_file)
    tesseract_cmd = os.environ.get(
        "OMNISEARCH_TESSERACT_CMD",
        file_values.get("OMNISEARCH_TESSERACT_CMD"),
    )
    return Settings(tesseract_cmd=tesseract_cmd or None)

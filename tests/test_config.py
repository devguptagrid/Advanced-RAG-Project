from pathlib import Path

import pytest

from omnisearch.config import load_settings


TESSERACT_ENV_VAR = "OMNISEARCH_TESSERACT_CMD"


def test_missing_setting_defaults_to_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(TESSERACT_ENV_VAR, raising=False)

    assert load_settings(tmp_path / ".env").tesseract_cmd is None


def test_load_settings_reads_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(TESSERACT_ENV_VAR, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"{TESSERACT_ENV_VAR}=/local/tesseract\n", encoding="utf-8")

    assert load_settings(env_file).tesseract_cmd == "/local/tesseract"


@pytest.mark.parametrize(
    ("exported_value", "expected_command"),
    [("/exported/tesseract", "/exported/tesseract"), ("", None)],
)
def test_exported_setting_takes_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exported_value: str,
    expected_command: str | None,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"{TESSERACT_ENV_VAR}=/local/tesseract\n", encoding="utf-8")
    monkeypatch.setenv(TESSERACT_ENV_VAR, exported_value)

    assert load_settings(env_file).tesseract_cmd == expected_command

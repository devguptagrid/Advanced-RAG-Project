from pathlib import Path

import pytest

from omnisearch.config import load_settings


TESSDATA_ENV_VAR = "OMNISEARCH_TESSDATA_DIR"


def test_missing_setting_defaults_to_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(TESSDATA_ENV_VAR, raising=False)

    assert load_settings(tmp_path / ".env").tessdata_dir is None


def test_load_settings_reads_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(TESSDATA_ENV_VAR, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"{TESSDATA_ENV_VAR}=/local/tessdata\n", encoding="utf-8")

    assert load_settings(env_file).tessdata_dir == "/local/tessdata"


@pytest.mark.parametrize(
    ("exported_value", "expected_directory"),
    [("/exported/tessdata", "/exported/tessdata"), ("", None)],
)
def test_exported_setting_takes_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exported_value: str,
    expected_directory: str | None,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"{TESSDATA_ENV_VAR}=/local/tessdata\n", encoding="utf-8")
    monkeypatch.setenv(TESSDATA_ENV_VAR, exported_value)

    assert load_settings(env_file).tessdata_dir == expected_directory

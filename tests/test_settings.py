from pathlib import Path

import pytest

from rag.settings import REPO_ROOT, Settings, SettingsError, get_settings, load_settings

VARS = [
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_CONTEXT_LENGTH",
    "DATA_DIR",
    "RUNS_DIR",
    "MLFLOW_TRACKING_URI",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """No real env vars, no cached settings: each test starts from a known state."""
    for var in VARS:
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_defaults_need_no_env_file():
    s = load_settings(env_file=None)
    assert s.llm_base_url == "http://localhost:11434/v1"
    assert s.llm_api_key.get_secret_value() == "ollama"
    assert s.llm_context_length == 8192
    assert s.data_dir == REPO_ROOT / "data"
    assert s.runs_dir == REPO_ROOT / "runs"
    assert s.mlflow_tracking_uri == f"sqlite:///{REPO_ROOT / 'mlflow.db'}"


def test_env_var_beats_env_file_beats_default(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_CONTEXT_LENGTH=2048\n")
    assert load_settings(env_file=env_file).llm_context_length == 2048
    monkeypatch.setenv("LLM_CONTEXT_LENGTH", "4096")
    assert load_settings(env_file=env_file).llm_context_length == 4096


def test_invalid_value_names_the_variable(monkeypatch):
    monkeypatch.setenv("LLM_CONTEXT_LENGTH", "banana")
    with pytest.raises(SettingsError, match="LLM_CONTEXT_LENGTH"):
        get_settings()


def test_non_positive_context_length_rejected(monkeypatch):
    monkeypatch.setenv("LLM_CONTEXT_LENGTH", "0")
    with pytest.raises(SettingsError, match="LLM_CONTEXT_LENGTH"):
        load_settings(env_file=None)


def test_absolute_paths_are_kept(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert load_settings(env_file=None).data_dir == tmp_path


def test_non_sqlite_tracking_uri_unchanged(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
    assert load_settings(env_file=None).mlflow_tracking_uri == "http://localhost:5001"


def test_api_key_hidden_in_repr():
    assert "ollama" not in repr(Settings(_env_file=None))


def test_get_settings_is_cached():
    assert get_settings() is get_settings()

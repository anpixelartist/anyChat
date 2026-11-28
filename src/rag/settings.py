"""Machine-specific settings: server address, key, paths.

Read from environment variables, then `.env` at the repository root, then defaults.
Experiment choices (including every model name) live in configs, not here.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, PositiveInt, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/rag/settings.py -> parents[2] is the repository root, wherever `rag` is run from.
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = REPO_ROOT / ".env"

_SQLITE_PREFIX = "sqlite:///"


class SettingsError(ValueError):
    """Raised at startup when a setting is invalid; the message names the variable."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: SecretStr = SecretStr("ollama")
    llm_context_length: PositiveInt = 8192
    data_dir: Path = Field(default=Path("data"))
    runs_dir: Path = Field(default=Path("runs"))
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"

    @field_validator("data_dir", "runs_dir")
    @classmethod
    def _resolve_against_repo(cls, value: Path) -> Path:
        return value if value.is_absolute() else (REPO_ROOT / value).resolve()

    @field_validator("mlflow_tracking_uri")
    @classmethod
    def _resolve_sqlite_path(cls, value: str) -> str:
        # sqlite:///mlflow.db is relative to the *current directory*; pin it to the repo root.
        if value.startswith(_SQLITE_PREFIX):
            path = Path(value.removeprefix(_SQLITE_PREFIX))
            if not path.is_absolute():
                return _SQLITE_PREFIX + str((REPO_ROOT / path).resolve())
        return value


def load_settings(env_file: Path | None = ENV_FILE) -> Settings:
    """Build Settings, turning validation errors into one message naming each variable."""
    try:
        return Settings(_env_file=env_file)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']).upper()}: {err['msg']} (got {err['input']!r})"
            for err in exc.errors()
        )
        raise SettingsError(f"Invalid setting(s) in environment or .env: {problems}") from None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings for the process. Tests that change the environment call cache_clear()."""
    return load_settings()

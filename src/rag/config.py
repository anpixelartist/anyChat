"""Experiment configs (YAML) and their hashes.

Everything that defines an experiment, including every model name, lives here, so the
config hash names every output folder and MLflow run. Machine settings live in settings.py.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, PositiveInt, field_validator, model_validator


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChunkerConfig(_Config):
    kind: Literal["fixed"]
    size: PositiveInt  # in the embedder's tokens
    overlap: int
    tokenizer: Path  # repo-relative, so the hash is the same on every machine

    @field_validator("tokenizer")
    @classmethod
    def _repo_relative(cls, value: Path) -> Path:
        if value.is_absolute():
            raise ValueError("tokenizer must be a repo-relative path (absolute paths break hashes)")
        return value

    @model_validator(mode="after")
    def _overlap_smaller_than_size(self) -> "ChunkerConfig":
        if not 0 <= self.overlap < self.size:
            raise ValueError("overlap must be >= 0 and smaller than size")
        return self


class EmbedderConfig(_Config):
    kind: Literal["ollama"]
    model: str


class RetrieverConfig(_Config):
    kind: Literal["dense", "bm25"]
    k: PositiveInt


class GeneratorConfig(_Config):
    prompt: str  # prompt template name, e.g. "answer_v1"
    model: str
    top_n: PositiveInt  # chunks shown to the model
    max_tokens: PositiveInt


class PipelineConfig(_Config):
    chunker: ChunkerConfig
    embedder: EmbedderConfig
    retriever: RetrieverConfig
    generator: GeneratorConfig

    @model_validator(mode="after")
    def _top_n_within_k(self) -> "PipelineConfig":
        if self.generator.top_n > self.retriever.k:
            raise ValueError("generator.top_n cannot exceed retriever.k")
        return self


class EvalConfig(_Config):
    qgen_model: str
    judge_candidates: list[str]
    judge_model: str | None = None
    qgen_prompt_version: str
    judge_prompt_version: str
    seed: int


def load_config[C: BaseModel](path: str | Path, model: type[C] = PipelineConfig) -> C:
    """Read a YAML file and validate it as `model` (PipelineConfig by default)."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a YAML mapping at the top level")
    return model.model_validate(data)


def config_hash(cfg: BaseModel) -> str:
    """First 10 hex characters of SHA-256 over a canonical JSON form of cfg. YOU WRITE."""
    raise NotImplementedError


def chunk_config_hash(cfg: PipelineConfig) -> str:
    """Same recipe over cfg.chunker plus PARSER_VERSION. YOU WRITE."""
    raise NotImplementedError

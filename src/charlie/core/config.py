"""Configuration management for the application.

This module handles configuration loading from environment variables,
config files, and defaults. It uses pydantic-settings for validation.
"""

from pathlib import Path
from typing import Any, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseSettings):
    """Configuration for LLM provider."""

    model_config = SettingsConfigDict(env_prefix="CHARLIE_LLM_", case_sensitive=False)

    provider: str = Field(default="ollama", description="LLM provider (ollama, openai, etc.)")
    model: str = Field(default="llama2", description="Model name")
    base_url: Optional[str] = Field(default=None, description="Base URL for API (if applicable)")
    temperature: float = Field(default=0.7, description="Default temperature")
    max_tokens: Optional[int] = Field(default=None, description="Default max tokens")


class EmbeddingConfig(BaseSettings):
    """Configuration for embedding provider."""

    model_config = SettingsConfigDict(env_prefix="CHARLIE_EMBEDDING_", case_sensitive=False)

    provider: str = Field(default="huggingface", description="Embedding provider")
    model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", description="Embedding model name"
    )
    device: str = Field(default="cpu", description="Device for embedding model (cpu, cuda)")


class VectorStoreConfig(BaseSettings):
    """Configuration for vector store."""

    model_config = SettingsConfigDict(env_prefix="CHARLIE_VECTOR_STORE_", case_sensitive=False)

    provider: str = Field(default="chromadb", description="Vector store provider")
    persist_directory: Optional[str] = Field(default=None, description="Persist directory path")
    collection_name: Optional[str] = Field(default=None, description="Collection name")


class AppConfig(BaseSettings):
    """Main application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=False
    )

    modules_directory: Path = Field(
        default=Path("modules"), description="Directory containing all modules"
    )
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)

    def model_post_init(self, __context: Any) -> None:
        """Ensure modules directory exists."""
        self.modules_directory = Path(self.modules_directory).expanduser().resolve()
        self.modules_directory.mkdir(parents=True, exist_ok=True)


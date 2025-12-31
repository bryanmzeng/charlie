"""Factory for creating embedding provider instances."""

from charlie.core.config import EmbeddingConfig
from charlie.core.interfaces import EmbeddingProvider
from charlie.providers.embeddings.huggingface import HuggingFaceProvider


def create_embedding_provider(config: EmbeddingConfig) -> EmbeddingProvider:
    """Create an embedding provider based on configuration.

    Args:
        config: Embedding configuration

    Returns:
        Embedding provider instance

    Raises:
        ValueError: If provider type is not supported
    """
    provider_name = config.provider.lower()

    if provider_name == "huggingface":
        return HuggingFaceProvider(config)
    else:
        raise ValueError(f"Unsupported embedding provider: {provider_name}")


__all__ = ["create_embedding_provider"]


"""Factory for creating LLM provider instances."""

from charlie.core.config import LLMConfig
from charlie.core.interfaces import LLMProvider
from charlie.providers.llm.ollama import OllamaProvider


def create_llm_provider(config: LLMConfig) -> LLMProvider:
    """Create an LLM provider based on configuration.

    Args:
        config: LLM configuration

    Returns:
        LLM provider instance

    Raises:
        ValueError: If provider type is not supported
    """
    provider_name = config.provider.lower()

    if provider_name == "ollama":
        return OllamaProvider(config)
    else:
        raise ValueError(f"Unsupported LLM provider: {provider_name}")


__all__ = ["create_llm_provider"]


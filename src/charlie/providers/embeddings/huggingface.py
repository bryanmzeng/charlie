"""HuggingFace embedding provider implementation."""

from typing import List, Optional

from sentence_transformers import SentenceTransformer

from charlie.core.config import EmbeddingConfig
from charlie.core.interfaces import EmbeddingProvider


class HuggingFaceProvider(EmbeddingProvider):
    """HuggingFace embedding provider using sentence-transformers."""

    def __init__(self, config: EmbeddingConfig):
        """Initialize HuggingFace embedding provider.

        Args:
            config: Embedding configuration
        """
        self.config = config
        self.model_name = config.model
        self.device = config.device
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the model."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed(self, text: str) -> List[float]:
        """Generate an embedding for a single text string.

        Args:
            text: The text to embed

        Returns:
            Embedding vector as a list of floats
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts efficiently.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()

    @property
    def dimensions(self) -> int:
        """Return the dimensionality of embeddings produced by this provider."""
        # Get dimensions from model once loaded
        if self._model is None:
            # Load a dummy embedding to get dimensions
            test_embedding = self.model.encode(["test"], convert_to_numpy=True)
            return test_embedding.shape[1]
        # Get from model dimensions
        return self.model.get_sentence_embedding_dimension()


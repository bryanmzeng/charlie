"""Core abstractions (interfaces) for all pluggable components.

This module defines abstract base classes for:
- LLM providers
- Embedding providers
- Vector stores
- Retrievers
- Ingestion pipelines

All concrete implementations should inherit from these interfaces.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel


class Document(BaseModel):
    """Represents a document with content and metadata."""

    content: str
    metadata: Dict[str, Any]
    id: Optional[str] = None


class Embedding(BaseModel):
    """Represents an embedding vector with metadata."""

    vector: List[float]
    document_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class LLMProvider(ABC):
    """Abstract interface for LLM providers.

    This abstraction allows swapping LLM implementations (Ollama, OpenAI, etc.)
    without changing core logic.
    """

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        """Generate a response from the LLM.

        Args:
            prompt: The user prompt/message
            system_prompt: Optional system prompt for context
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens to generate
            **kwargs: Additional provider-specific parameters

        Returns:
            Generated text response
        """
        pass

    @abstractmethod
    def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ):
        """Generate a streaming response from the LLM.

        Args:
            prompt: The user prompt/message
            system_prompt: Optional system prompt for context
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens to generate
            **kwargs: Additional provider-specific parameters

        Yields:
            Text chunks as they are generated
        """
        pass


class EmbeddingProvider(ABC):
    """Abstract interface for embedding providers.

    This abstraction allows swapping embedding models (HuggingFace, OpenAI, etc.)
    without changing core logic.
    """

    @abstractmethod
    def embed(self, text: str) -> List[float]:
        """Generate an embedding for a single text string.

        Args:
            text: The text to embed

        Returns:
            Embedding vector as a list of floats
        """
        pass

    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts efficiently.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        pass

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Return the dimensionality of embeddings produced by this provider."""
        pass


class VectorStore(ABC):
    """Abstract interface for vector database operations.

    This abstraction allows swapping vector databases (ChromaDB, Pinecone, etc.)
    without changing core logic.
    """

    @abstractmethod
    def add_documents(
        self, documents: Sequence[Document], embeddings: Sequence[List[float]]
    ) -> List[str]:
        """Add documents with their embeddings to the vector store.

        Args:
            documents: Documents to add
            embeddings: Corresponding embedding vectors (same length as documents)

        Returns:
            List of document IDs created in the store
        """
        pass

    @abstractmethod
    def delete_documents(self, document_ids: List[str]) -> None:
        """Delete documents from the vector store.

        Args:
            document_ids: IDs of documents to delete
        """
        pass

    @abstractmethod
    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """Search for similar documents using a query embedding.

        Args:
            query_embedding: The embedding vector to search with
            top_k: Number of top results to return
            filter_metadata: Optional metadata filters

        Returns:
            List of similar documents, ordered by relevance
        """
        pass

    @abstractmethod
    def get_all_document_ids(self) -> List[str]:
        """Get all document IDs in the store.

        Returns:
            List of all document IDs
        """
        pass

    @abstractmethod
    def delete_all(self) -> None:
        """Delete all documents from the vector store."""
        pass


class Retriever(ABC):
    """Abstract interface for document retrieval.

    This abstraction allows different retrieval strategies (semantic, hybrid, etc.)
    without changing core logic.
    """

    @abstractmethod
    def retrieve(
        self, query: str, top_k: int = 5, filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """Retrieve relevant documents for a query.

        Args:
            query: The search query
            top_k: Number of documents to retrieve
            filter_metadata: Optional metadata filters

        Returns:
            List of relevant documents
        """
        pass


class IngestionPipeline(ABC):
    """Abstract interface for document ingestion.

    This abstraction allows different ingestion strategies and formats
    without changing core logic.
    """

    @abstractmethod
    def ingest_directory(
        self,
        directory_path: str,
        vector_store: VectorStore,
        embedding_provider: EmbeddingProvider,
    ) -> Dict[str, Any]:
        """Ingest all documents from a directory into the vector store.

        Args:
            directory_path: Path to directory containing documents
            vector_store: Vector store to add documents to
            embedding_provider: Provider for generating embeddings

        Returns:
            Dictionary with ingestion statistics (e.g., {'ingested': 10, 'failed': 0})
        """
        pass

    @abstractmethod
    def ingest_file(
        self,
        file_path: str,
        vector_store: VectorStore,
        embedding_provider: EmbeddingProvider,
    ) -> Optional[str]:
        """Ingest a single file into the vector store.

        Args:
            file_path: Path to the file to ingest
            vector_store: Vector store to add document to
            embedding_provider: Provider for generating embeddings

        Returns:
            Document ID if successful, None otherwise
        """
        pass

    @abstractmethod
    def remove_file(
        self, file_path: str, vector_store: VectorStore
    ) -> bool:
        """Remove a file's documents from the vector store.

        Args:
            file_path: Path to the file to remove
            vector_store: Vector store to remove documents from

        Returns:
            True if successful, False otherwise
        """
        pass


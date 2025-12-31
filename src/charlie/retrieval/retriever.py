"""Retriever implementation for RAG."""

from typing import Any, Dict, List, Optional

from charlie.core.interfaces import Document, EmbeddingProvider, Retriever, VectorStore


class SimpleRetriever(Retriever):
    """Simple semantic retriever implementation."""

    def __init__(self, vector_store: VectorStore, embedding_provider: EmbeddingProvider):
        """Initialize the retriever.

        Args:
            vector_store: Vector store to search
            embedding_provider: Provider for generating query embeddings
        """
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider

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
        # Generate embedding for query
        query_embedding = self.embedding_provider.embed(query)

        # Search vector store
        documents = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=top_k,
            filter_metadata=filter_metadata,
        )

        return documents


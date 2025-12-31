"""Document ingestion pipeline implementation."""

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from charlie.core.interfaces import Document, EmbeddingProvider, IngestionPipeline, VectorStore
from charlie.ingestion.file_processor import FileProcessor


class SimpleIngestionPipeline(IngestionPipeline):
    """Simple implementation of the ingestion pipeline.

    Processes files from a directory, chunks them, and adds them to the vector store.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        supported_extensions: Optional[List[str]] = None,
    ):
        """Initialize the ingestion pipeline.

        Args:
            chunk_size: Size of text chunks in characters
            chunk_overlap: Overlap between chunks in characters
            supported_extensions: Optional list of supported file extensions (overrides default)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.file_processor = FileProcessor()
        if supported_extensions:
            # This would require modifying FileProcessor, skipping for MVP
            pass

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
            Dictionary with ingestion statistics
        """
        directory = Path(directory_path).resolve()

        if not directory.exists() or not directory.is_dir():
            raise ValueError(f"Directory does not exist: {directory_path}")

        # Find all supported files recursively
        files_to_process = []
        for ext in FileProcessor.TEXT_EXTENSIONS | FileProcessor.CODE_EXTENSIONS | FileProcessor.PDF_EXTENSIONS:
            files_to_process.extend(directory.rglob(f"*{ext}"))

        ingested_count = 0
        failed_count = 0
        failed_files = []

        # Process files in batches for efficiency
        batch_size = 10
        for i in range(0, len(files_to_process), batch_size):
            batch = files_to_process[i : i + batch_size]
            documents_batch = []
            file_paths_batch = []

            # Process files in batch
            for file_path in batch:
                try:
                    content, metadata = self.file_processor.process_file(file_path)
                    chunks = self.file_processor.chunk_text(
                        content, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
                    )

                    for chunk_text, start_idx in chunks:
                        doc_id = f"{file_path}:{start_idx}:{uuid.uuid4().hex[:8]}"
                        doc = Document(
                            id=doc_id,
                            content=chunk_text,
                            metadata={
                                **metadata,
                                "chunk_index": start_idx,
                                "file_hash": self.file_processor.compute_file_hash(file_path),
                            },
                        )
                        documents_batch.append(doc)
                        file_paths_batch.append(str(file_path))
                except Exception as e:
                    failed_count += 1
                    failed_files.append((str(file_path), str(e)))
                    continue

            # Generate embeddings and add to vector store
            if documents_batch:
                try:
                    texts = [doc.content for doc in documents_batch]
                    embeddings = embedding_provider.embed_batch(texts)
                    vector_store.add_documents(documents_batch, embeddings)
                    ingested_count += len(set(file_paths_batch))
                except Exception as e:
                    failed_count += len(file_paths_batch)
                    failed_files.extend([(fp, str(e)) for fp in file_paths_batch])
                    continue

        return {
            "ingested": ingested_count,
            "failed": failed_count,
            "failed_files": failed_files,
            "total_files": len(files_to_process),
        }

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
        try:
            content, metadata = self.file_processor.process_file(Path(file_path))
            chunks = self.file_processor.chunk_text(
                content, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
            )

            documents = []
            for chunk_text, start_idx in chunks:
                doc_id = f"{file_path}:{start_idx}:{uuid.uuid4().hex[:8]}"
                doc = Document(
                    id=doc_id,
                    content=chunk_text,
                    metadata={
                        **metadata,
                        "chunk_index": start_idx,
                        "file_hash": self.file_processor.compute_file_hash(Path(file_path)),
                    },
                )
                documents.append(doc)

            if documents:
                texts = [doc.content for doc in documents]
                embeddings = embedding_provider.embed_batch(texts)
                vector_store.add_documents(documents, embeddings)
                return documents[0].id  # Return first document ID as identifier

        except Exception:
            return None

        return None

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
        try:
            # Get all document IDs that match this file path
            all_ids = vector_store.get_all_document_ids()
            # Filter IDs that start with the file path
            file_path_str = str(Path(file_path).resolve())
            ids_to_delete = [doc_id for doc_id in all_ids if doc_id.startswith(file_path_str)]

            if ids_to_delete:
                vector_store.delete_documents(ids_to_delete)
                return True
        except Exception:
            return False

        return False


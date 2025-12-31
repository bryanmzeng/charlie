"""File processing utilities for different file types."""

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pypdf


class FileProcessor:
    """Processes different file types and extracts text content."""

    # Supported file extensions
    TEXT_EXTENSIONS = {".txt", ".md", ".markdown"}
    CODE_EXTENSIONS = {
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".java",
        ".cpp",
        ".c",
        ".h",
        ".hpp",
        ".cs",
        ".go",
        ".rs",
        ".rb",
        ".php",
        ".swift",
        ".kt",
        ".scala",
        ".r",
        ".sql",
        ".sh",
        ".bash",
        ".zsh",
        ".yaml",
        ".yml",
        ".json",
        ".xml",
        ".html",
        ".css",
        ".scss",
        ".less",
    }
    PDF_EXTENSIONS = {".pdf"}

    @classmethod
    def is_supported(cls, file_path: Path) -> bool:
        """Check if a file type is supported.

        Args:
            file_path: Path to the file

        Returns:
            True if file type is supported
        """
        suffix = file_path.suffix.lower()
        return suffix in cls.TEXT_EXTENSIONS | cls.CODE_EXTENSIONS | cls.PDF_EXTENSIONS

    @classmethod
    def process_file(cls, file_path: Path) -> Tuple[str, Dict[str, str]]:
        """Process a file and extract text content.

        Args:
            file_path: Path to the file

        Returns:
            Tuple of (text_content, metadata_dict)

        Raises:
            ValueError: If file type is not supported
            IOError: If file cannot be read
        """
        file_path = Path(file_path).resolve()

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if not cls.is_supported(file_path):
            raise ValueError(f"Unsupported file type: {file_path.suffix}")

        suffix = file_path.suffix.lower()
        metadata = {
            "file_path": str(file_path),
            "file_name": file_path.name,
            "file_type": suffix[1:],  # Remove the dot
        }

        if suffix in cls.TEXT_EXTENSIONS:
            content = cls._process_text_file(file_path)
        elif suffix in cls.CODE_EXTENSIONS:
            content = cls._process_code_file(file_path)
        elif suffix in cls.PDF_EXTENSIONS:
            content = cls._process_pdf_file(file_path)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

        return content, metadata

    @classmethod
    def _process_text_file(cls, file_path: Path) -> str:
        """Process a text file (txt, md, etc.).

        Args:
            file_path: Path to the text file

        Returns:
            Text content
        """
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    @classmethod
    def _process_code_file(cls, file_path: Path) -> str:
        """Process a code file.

        Args:
            file_path: Path to the code file

        Returns:
            Code content as text
        """
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    @classmethod
    def _process_pdf_file(cls, file_path: Path) -> str:
        """Process a PDF file and extract text.

        Args:
            file_path: Path to the PDF file

        Returns:
            Extracted text content
        """
        text_parts = []
        try:
            with open(file_path, "rb") as f:
                pdf_reader = pypdf.PdfReader(f)
                for page in pdf_reader.pages:
                    text = page.extract_text()
                    if text:
                        text_parts.append(text)
        except Exception as e:
            raise IOError(f"Error reading PDF {file_path}: {e}")

        return "\n\n".join(text_parts)

    @classmethod
    def compute_file_hash(cls, file_path: Path) -> str:
        """Compute SHA256 hash of a file.

        Args:
            file_path: Path to the file

        Returns:
            SHA256 hash as hex string
        """
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    @classmethod
    def chunk_text(
        cls, text: str, chunk_size: int = 1000, chunk_overlap: int = 200
    ) -> List[Tuple[str, int]]:
        """Split text into chunks with overlap.

        Args:
            text: Text to chunk
            chunk_size: Size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks

        Returns:
            List of (chunk_text, start_index) tuples
        """
        if len(text) <= chunk_size:
            return [(text, 0)]

        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]

            # Try to break at sentence or paragraph boundaries
            if end < len(text):
                # Look for newline or sentence ending within last 20% of chunk
                search_start = int(chunk_size * 0.8)
                for i in range(end - 1, start + search_start, -1):
                    if text[i] in "\n.!?":
                        end = i + 1
                        chunk = text[start:end]
                        break

            chunks.append((chunk, start))
            start = end - chunk_overlap

            if start >= len(text):
                break

        return chunks


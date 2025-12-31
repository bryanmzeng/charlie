# Charlie

A modular, extensible ChatGPT-like system with Retrieval-Augmented Generation (RAG), designed for terminal-based MVP with future frontend + cloud deployment in mind.

## Features

- **Modular Architecture**: Each module represents an isolated knowledge domain with its own vector database, ingestion state, and chat history
- **Pluggable Components**: Clean abstractions for LLM providers, embedding models, and vector stores
- **RAG Pipeline**: Explicit retrieval-augmented generation with inspectable context
- **Terminal Interface**: Full-featured CLI for module and chat management
- **Future-Proof Design**: Easy to swap providers, add frontend, or scale to cloud

## Architecture

### Core Abstractions

All components use interfaces that allow easy replacement:

- `LLMProvider`: LLM inference (default: Ollama)
- `EmbeddingProvider`: Text embeddings (default: HuggingFace)
- `VectorStore`: Vector database (default: ChromaDB)
- `Retriever`: Document retrieval for RAG
- `IngestionPipeline`: Document processing and indexing

### Module System

Each module contains:
- `config.yaml`: Module metadata
- `knowledge/`: Source documents directory
- `vector_store/`: Vector database storage
- `chats/`: Chat history JSON files

## Installation

```bash
# Install dependencies
pip install -e .

# Or install from source
pip install -e ".[dev]"
```

## Quick Start

### 1. Create a Module

```bash
charlie module create finance ./data/finance_docs --description "Finance knowledge base"
```

### 2. Ingest Documents

```bash
charlie module ingest finance
```

This processes all supported files (`.txt`, `.md`, `.pdf`, code files, etc.) from the module's knowledge directory and indexes them in the vector store.

### 3. Start a Chat

```bash
charlie chat run finance
```

This creates a new chat session and starts an interactive conversation using RAG.

### 4. List Modules

```bash
charlie module list
```

### 5. View Module Info

```bash
charlie module info finance
```

## CLI Commands

### Module Management

- `charlie module create <name> <knowledge_path> [--description]`: Create a new module
- `charlie module list`: List all modules
- `charlie module info <name>`: Show module information
- `charlie module ingest <name> [--rebuild]`: Ingest documents into a module
- `charlie module delete <name> [--force]`: Delete a module

### Chat Management

- `charlie chat create <module>`: Create a new chat session
- `charlie chat list <module>`: List all chats for a module
- `charlie chat run <module> [<chat_id>]`: Run an interactive chat session

## Configuration

Configuration can be provided via environment variables or a `.env` file:

```bash
# LLM Configuration
CHARLIE_LLM_PROVIDER=ollama
CHARLIE_LLM_MODEL=llama2
CHARLIE_LLM_BASE_URL=http://localhost:11434
CHARLIE_LLM_TEMPERATURE=0.7

# Embedding Configuration
CHARLIE_EMBEDDING_PROVIDER=huggingface
CHARLIE_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHARLIE_EMBEDDING_DEVICE=cpu

# Vector Store Configuration
CHARLIE_VECTOR_STORE_PROVIDER=chromadb
```

## Supported File Types

- Text: `.txt`, `.md`, `.markdown`
- Code: `.py`, `.js`, `.ts`, `.java`, `.cpp`, `.go`, `.rs`, `.rb`, and many more
- Documents: `.pdf`

The ingestion pipeline is designed to be extensible for future multimedia support (images, audio, video).

## Project Structure

```
charlie/
├── src/
│   └── charlie/
│       ├── core/           # Core abstractions and configuration
│       ├── modules/        # Module management
│       ├── providers/      # Provider implementations (LLM, embeddings, vector stores)
│       ├── ingestion/      # Document ingestion pipeline
│       ├── retrieval/      # RAG retrieval
│       ├── chat/           # Chat management and history
│       └── cli/            # CLI interface
├── modules/                # User modules directory (created at runtime)
└── pyproject.toml
```

## Development

### Code Quality

- Type hints throughout
- Pydantic for configuration and data validation
- Clear separation of concerns
- No hard-coded dependencies in core logic

### Extending the System

#### Adding a New LLM Provider

1. Implement the `LLMProvider` interface in `src/charlie/providers/llm/`
2. Add factory logic in `src/charlie/providers/llm/factory.py`
3. Update configuration as needed

#### Adding a New Vector Store

1. Implement the `VectorStore` interface in `src/charlie/providers/vector_store/`
2. Add factory logic in `src/charlie/providers/vector_store/factory.py`
3. Update configuration as needed

#### Adding File Type Support

1. Extend `FileProcessor` in `src/charlie/ingestion/file_processor.py`
2. Add processing logic for the new file type

## Future Enhancements

- File watching for automatic index updates
- Background ingestion jobs
- Streaming chat responses
- Frontend web interface
- Multi-user authentication
- Cloud deployment support
- Additional LLM/embedding/vector store providers

## License

MIT


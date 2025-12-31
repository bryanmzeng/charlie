"""Chat management and RAG pipeline orchestration."""

import uuid
from typing import List, Optional

from charlie.core.interfaces import LLMProvider, Retriever
from charlie.chat.history import ChatHistory, ChatHistoryStorage, Message


class ChatManager:
    """Manages chat sessions with RAG integration."""

    def __init__(
        self,
        module_name: str,
        llm_provider: LLMProvider,
        retriever: Retriever,
        history_storage: ChatHistoryStorage,
        system_prompt: Optional[str] = None,
        max_context_messages: int = 10,
        retrieval_top_k: int = 5,
    ):
        """Initialize chat manager.

        Args:
            module_name: Name of the module this chat belongs to
            llm_provider: LLM provider for generating responses
            retriever: Retriever for RAG
            history_storage: Storage for chat history
            system_prompt: Optional system prompt (defaults to generic RAG prompt)
            max_context_messages: Maximum number of recent messages to include in context
            retrieval_top_k: Number of documents to retrieve for context
        """
        self.module_name = module_name
        self.llm_provider = llm_provider
        self.retriever = retriever
        self.history_storage = history_storage
        self.max_context_messages = max_context_messages
        self.retrieval_top_k = retrieval_top_k

        self.system_prompt = system_prompt or self._default_system_prompt()

    def _default_system_prompt(self) -> str:
        """Generate default system prompt for RAG."""
        return """You are a helpful AI assistant. You have access to relevant documents through retrieval-augmented generation (RAG).

When answering questions, use the retrieved context documents to provide accurate and detailed responses. 
Cite specific information from the context when relevant.
If the context doesn't contain enough information to answer the question, say so clearly."""

    def create_chat(self, chat_id: Optional[str] = None) -> ChatHistory:
        """Create a new chat session.

        Args:
            chat_id: Optional chat ID (generated if not provided)

        Returns:
            Created ChatHistory instance
        """
        if chat_id is None:
            chat_id = str(uuid.uuid4())

        chat = ChatHistory(chat_id=chat_id, module_name=self.module_name)
        self.history_storage.save_chat(chat)
        return chat

    def get_chat(self, chat_id: str) -> Optional[ChatHistory]:
        """Get an existing chat session.

        Args:
            chat_id: Chat ID

        Returns:
            ChatHistory if found, None otherwise
        """
        return self.history_storage.load_chat(chat_id)

    def send_message(self, chat_id: str, user_message: str) -> str:
        """Send a message and get a response using RAG.

        Args:
            chat_id: Chat ID
            user_message: User's message

        Returns:
            Assistant's response

        Raises:
            ValueError: If chat not found
        """
        # Load chat history
        chat = self.history_storage.load_chat(chat_id)
        if chat is None:
            raise ValueError(f"Chat {chat_id} not found")

        # Add user message to history
        chat.add_message("user", user_message)

        # Retrieve relevant documents
        retrieved_docs = self.retriever.retrieve(user_message, top_k=self.retrieval_top_k)

        # Build context from retrieved documents
        context = self._build_context(retrieved_docs)

        # Get recent chat history
        recent_messages = chat.get_recent_messages(self.max_context_messages - 1)

        # Build prompt with context and history
        prompt = self._build_prompt(user_message, context, recent_messages)

        # Generate response
        response = self.llm_provider.generate(
            prompt=prompt,
            system_prompt=self.system_prompt,
        )

        # Add assistant response to history
        chat.add_message("assistant", response)
        self.history_storage.save_chat(chat)

        return response

    def _build_context(self, documents: List) -> str:
        """Build context string from retrieved documents.

        Args:
            documents: List of Document objects

        Returns:
            Formatted context string
        """
        if not documents:
            return "No relevant context found."

        context_parts = []
        for i, doc in enumerate(documents, 1):
            file_name = doc.metadata.get("file_name", "unknown")
            content = doc.content
            context_parts.append(f"[Document {i} from {file_name}]\n{content}\n")

        return "\n---\n\n".join(context_parts)

    def _build_prompt(
        self, user_message: str, context: str, recent_messages: List[Message]
    ) -> str:
        """Build the prompt for the LLM.

        Args:
            user_message: Current user message
            context: Retrieved context documents
            recent_messages: Recent chat history (excluding current message)

        Returns:
            Formatted prompt string
        """
        # Build conversation history
        conversation = ""
        for msg in recent_messages:
            role_label = "User" if msg.role == "user" else "Assistant"
            conversation += f"{role_label}: {msg.content}\n\n"

        # Build full prompt
        prompt = f"""Relevant Context:
{context}

Conversation History:
{conversation}

User: {user_message}

Assistant:"""

        return prompt


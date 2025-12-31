"""Chat history storage and management."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Message(BaseModel):
    """Represents a single chat message."""

    role: str = Field(description="Message role (user, assistant, system)")
    content: str = Field(description="Message content")
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class ChatHistory(BaseModel):
    """Represents a chat session with messages."""

    chat_id: str
    module_name: str
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    messages: List[Message] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def add_message(self, role: str, content: str) -> None:
        """Add a message to the chat history.

        Args:
            role: Message role (user, assistant, system)
            content: Message content
        """
        message = Message(role=role, content=content)
        self.messages.append(message)
        self.updated_at = datetime.utcnow().isoformat()

    def get_recent_messages(self, n: int = 10) -> List[Message]:
        """Get the most recent N messages.

        Args:
            n: Number of messages to return

        Returns:
            List of recent messages
        """
        return self.messages[-n:] if len(self.messages) > n else self.messages


class ChatHistoryStorage:
    """Manages chat history persistence."""

    def __init__(self, chats_directory: Path):
        """Initialize chat history storage.

        Args:
            chats_directory: Directory to store chat history files
        """
        self.chats_directory = Path(chats_directory)
        self.chats_directory.mkdir(parents=True, exist_ok=True)

    def save_chat(self, chat: ChatHistory) -> None:
        """Save a chat history to disk.

        Args:
            chat: Chat history to save
        """
        chat_file = self.chats_directory / f"{chat.chat_id}.json"
        with open(chat_file, "w") as f:
            json.dump(chat.model_dump(), f, indent=2)

    def load_chat(self, chat_id: str) -> Optional[ChatHistory]:
        """Load a chat history from disk.

        Args:
            chat_id: ID of the chat to load

        Returns:
            ChatHistory if found, None otherwise
        """
        chat_file = self.chats_directory / f"{chat_id}.json"
        if not chat_file.exists():
            return None

        try:
            with open(chat_file, "r") as f:
                data = json.load(f)
            return ChatHistory(**data)
        except Exception:
            return None

    def list_chats(self, module_name: Optional[str] = None) -> List[ChatHistory]:
        """List all chats, optionally filtered by module.

        Args:
            module_name: Optional module name to filter by

        Returns:
            List of chat histories
        """
        chats = []
        for chat_file in self.chats_directory.glob("*.json"):
            try:
                with open(chat_file, "r") as f:
                    data = json.load(f)
                chat = ChatHistory(**data)
                if module_name is None or chat.module_name == module_name:
                    chats.append(chat)
            except Exception:
                continue

        # Sort by updated_at descending
        chats.sort(key=lambda x: x.updated_at, reverse=True)
        return chats

    def delete_chat(self, chat_id: str) -> bool:
        """Delete a chat history.

        Args:
            chat_id: ID of the chat to delete

        Returns:
            True if successful, False otherwise
        """
        chat_file = self.chats_directory / f"{chat_id}.json"
        if chat_file.exists():
            chat_file.unlink()
            return True
        return False


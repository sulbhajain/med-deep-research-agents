"""
Conversation Manager

Manages conversation state, history, and context for the medical research agents.
"""

from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json
import uuid


class MessageRole(str, Enum):
    """Message roles in conversation."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


@dataclass
class Message:
    """A single message in the conversation."""
    role: MessageRole
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role.value,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
            "message_id": self.message_id,
        }
    
    def to_llm_format(self) -> Dict[str, str]:
        """Format for LLM API calls."""
        return {
            "role": self.role.value,
            "content": self.content,
        }


@dataclass
class Conversation:
    """A complete conversation thread."""
    conversation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    title: Optional[str] = None
    messages: List[Message] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_message(self, role: MessageRole, content: str, metadata: Optional[Dict] = None) -> Message:
        """Add a message to the conversation."""
        message = Message(
            role=role,
            content=content,
            metadata=metadata or {}
        )
        self.messages.append(message)
        self.updated_at = datetime.now()
        return message
    
    def get_messages_for_llm(self, limit: Optional[int] = None) -> List[Dict[str, str]]:
        """Get messages formatted for LLM API calls."""
        messages = self.messages[-limit:] if limit else self.messages
        return [m.to_llm_format() for m in messages]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "title": self.title,
            "messages": [m.to_dict() for m in self.messages],
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "metadata": self.metadata,
        }


class ConversationManager:
    """
    Manages multiple conversations and conversation state.
    
    Features:
    - Create and manage multiple conversations
    - Track conversation history
    - Provide context for agent interactions
    - Export and import conversations
    """
    
    def __init__(self, max_history: int = 100):
        """
        Initialize the conversation manager.
        
        Args:
            max_history: Maximum messages to keep per conversation
        """
        self.conversations: Dict[str, Conversation] = {}
        self.active_conversation_id: Optional[str] = None
        self.max_history = max_history
    
    def create_conversation(self, title: Optional[str] = None) -> Conversation:
        """
        Create a new conversation.
        
        Args:
            title: Optional conversation title
            
        Returns:
            The new Conversation object
        """
        conversation = Conversation(title=title)
        self.conversations[conversation.conversation_id] = conversation
        self.active_conversation_id = conversation.conversation_id
        return conversation
    
    def get_conversation(self, conversation_id: str) -> Optional[Conversation]:
        """Get a conversation by ID."""
        return self.conversations.get(conversation_id)
    
    def get_active_conversation(self) -> Optional[Conversation]:
        """Get the currently active conversation."""
        if self.active_conversation_id:
            return self.conversations.get(self.active_conversation_id)
        return None
    
    def set_active_conversation(self, conversation_id: str) -> bool:
        """
        Set the active conversation.
        
        Args:
            conversation_id: ID of conversation to activate
            
        Returns:
            True if successful
        """
        if conversation_id in self.conversations:
            self.active_conversation_id = conversation_id
            return True
        return False
    
    def add_message(
        self,
        role: MessageRole,
        content: str,
        conversation_id: Optional[str] = None,
        metadata: Optional[Dict] = None
    ) -> Optional[Message]:
        """
        Add a message to a conversation.
        
        Args:
            role: Message role
            content: Message content
            conversation_id: Target conversation (uses active if not specified)
            metadata: Optional message metadata
            
        Returns:
            The created Message or None if conversation not found
        """
        conv_id = conversation_id or self.active_conversation_id
        
        if not conv_id or conv_id not in self.conversations:
            # Create a new conversation if none exists
            conversation = self.create_conversation()
        else:
            conversation = self.conversations[conv_id]
        
        message = conversation.add_message(role, content, metadata)
        
        # Trim history if needed
        if len(conversation.messages) > self.max_history:
            conversation.messages = conversation.messages[-self.max_history:]
        
        return message
    
    def add_user_message(self, content: str, **kwargs) -> Optional[Message]:
        """Add a user message to the active conversation."""
        return self.add_message(MessageRole.USER, content, **kwargs)
    
    def add_assistant_message(self, content: str, **kwargs) -> Optional[Message]:
        """Add an assistant message to the active conversation."""
        return self.add_message(MessageRole.ASSISTANT, content, **kwargs)
    
    def add_system_message(self, content: str, **kwargs) -> Optional[Message]:
        """Add a system message to the active conversation."""
        return self.add_message(MessageRole.SYSTEM, content, **kwargs)
    
    def get_context(
        self,
        conversation_id: Optional[str] = None,
        max_messages: int = 10
    ) -> List[Dict[str, str]]:
        """
        Get conversation context for LLM calls.
        
        Args:
            conversation_id: Target conversation
            max_messages: Maximum messages to include
            
        Returns:
            List of messages formatted for LLM
        """
        conv_id = conversation_id or self.active_conversation_id
        
        if not conv_id or conv_id not in self.conversations:
            return []
        
        conversation = self.conversations[conv_id]
        return conversation.get_messages_for_llm(limit=max_messages)
    
    def clear_conversation(self, conversation_id: Optional[str] = None) -> bool:
        """
        Clear messages from a conversation.
        
        Args:
            conversation_id: Target conversation
            
        Returns:
            True if successful
        """
        conv_id = conversation_id or self.active_conversation_id
        
        if conv_id and conv_id in self.conversations:
            self.conversations[conv_id].messages = []
            return True
        return False
    
    def delete_conversation(self, conversation_id: str) -> bool:
        """
        Delete a conversation.
        
        Args:
            conversation_id: ID of conversation to delete
            
        Returns:
            True if successful
        """
        if conversation_id in self.conversations:
            del self.conversations[conversation_id]
            if self.active_conversation_id == conversation_id:
                self.active_conversation_id = None
            return True
        return False
    
    def list_conversations(self) -> List[Dict[str, Any]]:
        """
        List all conversations.
        
        Returns:
            List of conversation summaries
        """
        return [
            {
                "conversation_id": conv.conversation_id,
                "title": conv.title or f"Conversation {conv.conversation_id[:8]}",
                "message_count": len(conv.messages),
                "created_at": conv.created_at.isoformat(),
                "updated_at": conv.updated_at.isoformat(),
            }
            for conv in self.conversations.values()
        ]
    
    def export_conversation(self, conversation_id: str) -> Optional[str]:
        """
        Export a conversation as JSON.
        
        Args:
            conversation_id: ID of conversation to export
            
        Returns:
            JSON string or None if not found
        """
        if conversation_id in self.conversations:
            return json.dumps(self.conversations[conversation_id].to_dict(), indent=2)
        return None
    
    def import_conversation(self, json_data: str) -> Optional[Conversation]:
        """
        Import a conversation from JSON.
        
        Args:
            json_data: JSON string of conversation
            
        Returns:
            Imported Conversation or None on error
        """
        try:
            data = json.loads(json_data)
            
            conversation = Conversation(
                conversation_id=data.get("conversation_id", str(uuid.uuid4())),
                title=data.get("title"),
                created_at=datetime.fromisoformat(data["created_at"]) if "created_at" in data else datetime.now(),
                updated_at=datetime.fromisoformat(data["updated_at"]) if "updated_at" in data else datetime.now(),
                metadata=data.get("metadata", {})
            )
            
            for msg_data in data.get("messages", []):
                message = Message(
                    role=MessageRole(msg_data["role"]),
                    content=msg_data["content"],
                    timestamp=datetime.fromisoformat(msg_data["timestamp"]) if "timestamp" in msg_data else datetime.now(),
                    metadata=msg_data.get("metadata", {}),
                    message_id=msg_data.get("message_id", str(uuid.uuid4()))
                )
                conversation.messages.append(message)
            
            self.conversations[conversation.conversation_id] = conversation
            return conversation
            
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            return None
    
    def get_summary(self, conversation_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Get a summary of a conversation.
        
        Args:
            conversation_id: Target conversation
            
        Returns:
            Conversation summary dict
        """
        conv_id = conversation_id or self.active_conversation_id
        
        if not conv_id or conv_id not in self.conversations:
            return {"error": "Conversation not found"}
        
        conversation = self.conversations[conv_id]
        
        user_messages = sum(1 for m in conversation.messages if m.role == MessageRole.USER)
        assistant_messages = sum(1 for m in conversation.messages if m.role == MessageRole.ASSISTANT)
        
        return {
            "conversation_id": conversation.conversation_id,
            "title": conversation.title,
            "total_messages": len(conversation.messages),
            "user_messages": user_messages,
            "assistant_messages": assistant_messages,
            "created_at": conversation.created_at.isoformat(),
            "last_activity": conversation.updated_at.isoformat(),
        }

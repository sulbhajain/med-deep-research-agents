"""
Agent Memory

Manages short-term and long-term memory for agents.
Integrates with ChromaDB vector store for semantic search and retrieval.
"""

from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
from collections import deque
import json
import logging

# Try to import vector store
try:
    from .vector_store import VectorStore, MedicalKnowledgeStore
    VECTOR_STORE_AVAILABLE = True
except ImportError:
    VECTOR_STORE_AVAILABLE = False


@dataclass
class MemoryItem:
    """A single memory item."""
    content: str
    role: str
    timestamp: datetime = field(default_factory=datetime.now)
    importance: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "role": self.role,
            "timestamp": self.timestamp.isoformat(),
            "importance": self.importance,
            "metadata": self.metadata,
        }
    
    def to_message_format(self) -> Dict[str, str]:
        """Format for LLM message list."""
        return {
            "role": self.role,
            "content": self.content,
        }


class AgentMemory:
    """
    Memory management for agents.
    
    Features:
    - Short-term conversation memory (in-memory deque)
    - Long-term semantic memory (ChromaDB vector store)
    - Importance-based retention
    - Semantic context retrieval
    - Entity and fact tracking
    """
    
    def __init__(
        self,
        short_term_limit: int = 50,
        long_term_limit: int = 500,
        enable_vector_store: bool = True,
        vector_store_path: Optional[str] = None,
        use_ollama_embeddings: bool = True,  # Default to Ollama embeddings
        ollama_embedding_model: str = "nomic-embed-text",
    ):
        """
        Initialize agent memory.
        
        Args:
            short_term_limit: Maximum items in short-term memory
            long_term_limit: Maximum items in long-term memory (legacy)
            enable_vector_store: Whether to use ChromaDB for long-term memory
            vector_store_path: Path to persist vector store (None for in-memory)
            use_ollama_embeddings: Use Ollama for embeddings instead of sentence-transformers
            ollama_embedding_model: Ollama model for embeddings
        """
        self.logger = logging.getLogger("agent_memory")
        
        # Short-term memory (recent conversation context)
        self.short_term: deque = deque(maxlen=short_term_limit)
        
        # Legacy long-term memory (kept for backward compatibility)
        self.long_term: List[MemoryItem] = []
        self.long_term_limit = long_term_limit
        
        # Fact and entity storage
        self.facts: Dict[str, Any] = {}
        self.entities: Dict[str, Dict[str, Any]] = {}
        
        # Vector store for semantic long-term memory
        self._vector_store: Optional[MedicalKnowledgeStore] = None
        self._enable_vector_store = enable_vector_store
        
        if enable_vector_store and VECTOR_STORE_AVAILABLE:
            try:
                self._vector_store = MedicalKnowledgeStore(
                    persist_directory=vector_store_path,
                    use_ollama_embeddings=use_ollama_embeddings,
                    ollama_embedding_model=ollama_embedding_model,
                )
                self.logger.info("Vector store initialized for long-term memory")
            except Exception as e:
                self.logger.warning(f"Failed to initialize vector store: {e}")
                self._vector_store = None
        elif enable_vector_store and not VECTOR_STORE_AVAILABLE:
            self.logger.warning(
                "Vector store not available. Install chromadb: pip install chromadb"
            )
    
    @property
    def vector_store(self) -> Optional["MedicalKnowledgeStore"]:
        """Get the vector store instance."""
        return self._vector_store
    
    @property
    def has_vector_store(self) -> bool:
        """Check if vector store is available."""
        return self._vector_store is not None
    
    def add_message(
        self,
        role: str,
        content: str,
        importance: float = 0.5,
        metadata: Optional[Dict] = None,
        store_in_vector_db: bool = True,
    ) -> MemoryItem:
        """
        Add a message to memory.
        
        Args:
            role: Message role (user, assistant, system)
            content: Message content
            importance: Importance score (0-1)
            metadata: Optional metadata
            store_in_vector_db: Whether to also store in vector database
            
        Returns:
            The created MemoryItem
        """
        item = MemoryItem(
            content=content,
            role=role,
            importance=importance,
            metadata=metadata or {}
        )
        
        # Add to short-term memory
        self.short_term.append(item)
        
        # Promote important items to long-term memory
        if importance > 0.7:
            self._add_to_long_term(item)
        
        # Store in vector database for semantic retrieval
        if store_in_vector_db and self._vector_store and importance > 0.5:
            try:
                self._vector_store.add_conversation(
                    content=content,
                    conversation_id=metadata.get("conversation_id", "default") if metadata else "default",
                    role=role,
                    topic=metadata.get("topic") if metadata else None,
                )
            except Exception as e:
                self.logger.warning(f"Failed to store in vector DB: {e}")
        
        return item
    
    def _add_to_long_term(self, item: MemoryItem):
        """Add an item to long-term memory with deduplication."""
        # Simple deduplication check
        for existing in self.long_term:
            if existing.content == item.content:
                existing.importance = max(existing.importance, item.importance)
                existing.timestamp = datetime.now()
                return
        
        self.long_term.append(item)
        
        # Trim long-term memory if needed
        if len(self.long_term) > self.long_term_limit:
            # Remove least important items
            self.long_term.sort(key=lambda x: x.importance, reverse=True)
            self.long_term = self.long_term[:self.long_term_limit]
    
    def get_recent_messages(self, limit: int = 10) -> List[Dict[str, str]]:
        """
        Get recent messages formatted for LLM.
        
        Args:
            limit: Maximum messages to return
            
        Returns:
            List of message dicts
        """
        messages = list(self.short_term)[-limit:]
        return [m.to_message_format() for m in messages]
    
    def get_context(self, query: Optional[str] = None, limit: int = 20) -> List[MemoryItem]:
        """
        Get relevant context from memory.
        
        Args:
            query: Optional query to filter by relevance
            limit: Maximum items to return
            
        Returns:
            List of relevant MemoryItems
        """
        # Combine short-term and high-importance long-term
        all_items = list(self.short_term) + [
            item for item in self.long_term if item.importance > 0.6
        ]
        
        # Sort by recency and importance
        all_items.sort(key=lambda x: (x.timestamp, x.importance), reverse=True)
        
        return all_items[:limit]
    
    def search_memory(
        self,
        query: str,
        n_results: int = 5,
        include_conversations: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Semantic search across long-term memory using vector store.
        
        Args:
            query: Search query
            n_results: Number of results
            include_conversations: Include conversation history
            
        Returns:
            List of relevant memory items
        """
        if not self._vector_store:
            # Fallback to simple text matching
            results = []
            query_lower = query.lower()
            for item in self.long_term:
                if query_lower in item.content.lower():
                    results.append(item.to_dict())
                    if len(results) >= n_results:
                        break
            return results
        
        try:
            if include_conversations:
                return self._vector_store.search(query, n_results=n_results)
            else:
                # Exclude conversation type
                return self._vector_store.search(
                    query,
                    n_results=n_results,
                    where={"type": {"$ne": "conversation"}}
                )
        except Exception as e:
            self.logger.error(f"Vector search failed: {e}")
            return []
    
    def get_related_knowledge(
        self,
        query: str,
        n_results: int = 10,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Get related knowledge from vector store grouped by type.
        
        Args:
            query: Search query
            n_results: Total results
            
        Returns:
            Dict with results grouped by type
        """
        if not self._vector_store:
            return {"error": "Vector store not available"}
        
        return self._vector_store.get_related_knowledge(query, n_results)
    
    def store_research(
        self,
        content: str,
        title: str,
        source: str,
        **kwargs
    ) -> Optional[str]:
        """
        Store research article in long-term memory.
        
        Returns:
            Document ID or None if failed
        """
        if not self._vector_store:
            self.logger.warning("Vector store not available for research storage")
            return None
        
        return self._vector_store.add_research(
            content=content,
            title=title,
            source=source,
            **kwargs
        )
    
    def store_drug_info(
        self,
        content: str,
        drug_name: str,
        **kwargs
    ) -> Optional[str]:
        """
        Store drug information in long-term memory.
        
        Returns:
            Document ID or None if failed
        """
        if not self._vector_store:
            return None
        
        return self._vector_store.add_drug_info(
            content=content,
            drug_name=drug_name,
            **kwargs
        )
    
    def store_condition_info(
        self,
        content: str,
        condition_name: str,
        **kwargs
    ) -> Optional[str]:
        """
        Store condition information in long-term memory.
        
        Returns:
            Document ID or None if failed
        """
        if not self._vector_store:
            return None
        
        return self._vector_store.add_condition_info(
            content=content,
            condition_name=condition_name,
            **kwargs
        )
    
    def store_fact(self, key: str, value: Any, category: str = "general"):
        """
        Store a fact in memory.
        
        Args:
            key: Fact key
            value: Fact value
            category: Fact category
        """
        self.facts[key] = {
            "value": value,
            "category": category,
            "timestamp": datetime.now().isoformat(),
        }
    
    def get_fact(self, key: str) -> Optional[Any]:
        """
        Retrieve a stored fact.
        
        Args:
            key: Fact key
            
        Returns:
            Fact value or None
        """
        fact = self.facts.get(key)
        return fact["value"] if fact else None
    
    def get_facts_by_category(self, category: str) -> Dict[str, Any]:
        """
        Get all facts in a category.
        
        Args:
            category: Category to filter by
            
        Returns:
            Dict of matching facts
        """
        return {
            key: fact["value"]
            for key, fact in self.facts.items()
            if fact["category"] == category
        }
    
    def track_entity(
        self,
        entity_name: str,
        entity_type: str,
        properties: Dict[str, Any]
    ):
        """
        Track an entity mentioned in conversation.
        
        Args:
            entity_name: Name of the entity
            entity_type: Type (drug, condition, patient, etc.)
            properties: Entity properties
        """
        if entity_name not in self.entities:
            self.entities[entity_name] = {
                "type": entity_type,
                "first_mentioned": datetime.now().isoformat(),
                "properties": {},
            }
        
        self.entities[entity_name]["properties"].update(properties)
        self.entities[entity_name]["last_mentioned"] = datetime.now().isoformat()
    
    def get_entity(self, entity_name: str) -> Optional[Dict[str, Any]]:
        """Get tracked entity information."""
        return self.entities.get(entity_name)
    
    def get_entities_by_type(self, entity_type: str) -> Dict[str, Dict[str, Any]]:
        """Get all entities of a specific type."""
        return {
            name: info
            for name, info in self.entities.items()
            if info["type"] == entity_type
        }
    
    def summarize(self) -> Dict[str, Any]:
        """
        Get a summary of memory state.
        
        Returns:
            Memory summary dict
        """
        summary = {
            "short_term_count": len(self.short_term),
            "long_term_count": len(self.long_term),
            "facts_count": len(self.facts),
            "entities_count": len(self.entities),
            "entity_types": list(set(e["type"] for e in self.entities.values())),
            "vector_store_available": self.has_vector_store,
        }
        
        if self._vector_store:
            summary["vector_store_documents"] = self._vector_store.count()
        
        return summary
    
    def clear(self):
        """Clear all memory."""
        self.short_term.clear()
        self.long_term.clear()
        self.facts.clear()
        self.entities.clear()
        
        if self._vector_store:
            self._vector_store.clear()
    
    def clear_short_term(self):
        """Clear only short-term memory."""
        self.short_term.clear()
    
    def clear_vector_store(self):
        """Clear only vector store."""
        if self._vector_store:
            self._vector_store.clear()
    
    def export(self) -> str:
        """Export memory to JSON (excludes vector store)."""
        return json.dumps({
            "short_term": [item.to_dict() for item in self.short_term],
            "long_term": [item.to_dict() for item in self.long_term],
            "facts": self.facts,
            "entities": self.entities,
        }, indent=2)
    
    def import_from_json(self, json_data: str):
        """Import memory from JSON."""
        try:
            data = json.loads(json_data)
            
            self.short_term.clear()
            for item_data in data.get("short_term", []):
                item = MemoryItem(
                    content=item_data["content"],
                    role=item_data["role"],
                    timestamp=datetime.fromisoformat(item_data["timestamp"]),
                    importance=item_data.get("importance", 0.5),
                    metadata=item_data.get("metadata", {})
                )
                self.short_term.append(item)
            
            self.long_term = []
            for item_data in data.get("long_term", []):
                item = MemoryItem(
                    content=item_data["content"],
                    role=item_data["role"],
                    timestamp=datetime.fromisoformat(item_data["timestamp"]),
                    importance=item_data.get("importance", 0.5),
                    metadata=item_data.get("metadata", {})
                )
                self.long_term.append(item)
            
            self.facts = data.get("facts", {})
            self.entities = data.get("entities", {})
            
        except (json.JSONDecodeError, KeyError) as e:
            raise ValueError(f"Failed to import memory: {e}")

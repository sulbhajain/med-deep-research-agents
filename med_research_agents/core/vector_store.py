"""
Vector Store

Long-term memory storage using ChromaDB for semantic search and retrieval.
"""

import uuid
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
import logging

try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


@dataclass
class VectorDocument:
    """A document stored in the vector database."""
    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat(),
        }


class EmbeddingModel:
    """
    Wrapper for embedding models.
    
    Supports multiple embedding backends:
    - Sentence Transformers (local)
    - Ollama embeddings
    - Custom embedding functions
    """
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        use_ollama: bool = False,
        ollama_model: str = "nomic-embed-text",
        ollama_host: str = "localhost",
        ollama_port: int = 11434,
    ):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Sentence transformer model name
            use_ollama: Whether to use Ollama for embeddings
            ollama_model: Ollama embedding model name
            ollama_host: Ollama host
            ollama_port: Ollama port
        """
        self.use_ollama = use_ollama
        self.ollama_model = ollama_model
        self.ollama_base_url = f"http://{ollama_host}:{ollama_port}"
        self.logger = logging.getLogger("embedding_model")
        
        self._model = None
        self._model_name = model_name
        
        if not use_ollama and SENTENCE_TRANSFORMERS_AVAILABLE:
            self._load_sentence_transformer(model_name)
    
    def _load_sentence_transformer(self, model_name: str):
        """Load a sentence transformer model."""
        try:
            self._model = SentenceTransformer(model_name)
            self.logger.info(f"Loaded sentence transformer: {model_name}")
        except Exception as e:
            self.logger.warning(f"Failed to load sentence transformer: {e}")
            self._model = None
    
    def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for texts.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        if self.use_ollama:
            return self._embed_with_ollama(texts)
        elif self._model is not None:
            return self._embed_with_transformer(texts)
        else:
            # Fallback: return empty embeddings (will use ChromaDB's default)
            self.logger.warning("No embedding model available")
            return []
    
    def _embed_with_transformer(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using sentence transformers."""
        embeddings = self._model.encode(texts)
        return embeddings.tolist()
    
    def _embed_with_ollama(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using Ollama."""
        import requests
        
        embeddings = []
        for text in texts:
            try:
                response = requests.post(
                    f"{self.ollama_base_url}/api/embeddings",
                    json={"model": self.ollama_model, "prompt": text},
                    timeout=30
                )
                if response.status_code == 200:
                    data = response.json()
                    embeddings.append(data.get("embedding", []))
                else:
                    self.logger.warning(f"Ollama embedding failed: {response.status_code}")
                    embeddings.append([])
            except Exception as e:
                self.logger.error(f"Ollama embedding error: {e}")
                embeddings.append([])
        
        return embeddings
    
    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a single query."""
        embeddings = self.embed([query])
        return embeddings[0] if embeddings else []


class VectorStore:
    """
    Vector database for long-term memory storage.
    
    Uses ChromaDB for efficient similarity search and retrieval
    of medical knowledge and conversation history.
    """
    
    def __init__(
        self,
        collection_name: str = "medical_memory",
        persist_directory: Optional[str] = None,
        embedding_model: Optional[EmbeddingModel] = None,
        use_ollama_embeddings: bool = True,  # Default to Ollama
        ollama_embedding_model: str = "nomic-embed-text",
    ):
        """
        Initialize the vector store.
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the database (None for in-memory)
            embedding_model: Custom embedding model instance
            use_ollama_embeddings: Whether to use Ollama for embeddings
            ollama_embedding_model: Ollama model for embeddings
        """
        self.logger = logging.getLogger("vector_store")
        self.collection_name = collection_name
        
        if not CHROMADB_AVAILABLE:
            raise ImportError(
                "ChromaDB is not installed. Install it with: "
                "pip install chromadb"
            )
        
        # Initialize embedding model
        if embedding_model:
            self._embedding_model = embedding_model
        else:
            self._embedding_model = EmbeddingModel(
                use_ollama=use_ollama_embeddings,
                ollama_model=ollama_embedding_model,
            )
        
        # Initialize ChromaDB client
        if persist_directory:
            self._client = chromadb.PersistentClient(path=persist_directory)
            self.logger.info(f"Using persistent ChromaDB at: {persist_directory}")
        else:
            self._client = chromadb.Client()
            self.logger.info("Using in-memory ChromaDB")
        
        # Get or create collection
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Medical research agent memory"}
        )
        
        self.logger.info(f"Initialized collection: {collection_name}")
    
    def add(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        doc_id: Optional[str] = None,
    ) -> str:
        """
        Add a document to the vector store.
        
        Args:
            content: Document content
            metadata: Optional metadata
            doc_id: Optional document ID (generated if not provided)
            
        Returns:
            Document ID
        """
        doc_id = doc_id or str(uuid.uuid4())
        metadata = metadata or {}
        
        # Add timestamp to metadata
        metadata["timestamp"] = datetime.now().isoformat()
        metadata["content_length"] = len(content)
        
        # Ensure all metadata values are valid types for ChromaDB
        clean_metadata = self._clean_metadata(metadata)
        
        # Generate embedding
        embeddings = self._embedding_model.embed([content])
        
        if embeddings and embeddings[0]:
            self._collection.add(
                ids=[doc_id],
                documents=[content],
                embeddings=embeddings,
                metadatas=[clean_metadata]
            )
        else:
            # Let ChromaDB generate embeddings
            self._collection.add(
                ids=[doc_id],
                documents=[content],
                metadatas=[clean_metadata]
            )
        
        self.logger.debug(f"Added document: {doc_id}")
        return doc_id
    
    def add_many(
        self,
        documents: List[Dict[str, Any]],
    ) -> List[str]:
        """
        Add multiple documents to the vector store.
        
        Args:
            documents: List of dicts with 'content' and optional 'metadata', 'id'
            
        Returns:
            List of document IDs
        """
        ids = []
        contents = []
        metadatas = []
        
        for doc in documents:
            doc_id = doc.get("id") or str(uuid.uuid4())
            ids.append(doc_id)
            contents.append(doc["content"])
            
            metadata = doc.get("metadata", {})
            metadata["timestamp"] = datetime.now().isoformat()
            metadata["content_length"] = len(doc["content"])
            metadatas.append(self._clean_metadata(metadata))
        
        # Generate embeddings
        embeddings = self._embedding_model.embed(contents)
        
        if embeddings and all(e for e in embeddings):
            self._collection.add(
                ids=ids,
                documents=contents,
                embeddings=embeddings,
                metadatas=metadatas
            )
        else:
            self._collection.add(
                ids=ids,
                documents=contents,
                metadatas=metadatas
            )
        
        self.logger.info(f"Added {len(ids)} documents")
        return ids
    
    def search(
        self,
        query: str,
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            n_results: Number of results to return
            where: Metadata filter conditions
            where_document: Document content filter conditions
            
        Returns:
            List of matching documents with scores
        """
        # Generate query embedding
        query_embedding = self._embedding_model.embed_query(query)
        
        search_kwargs = {
            "n_results": n_results,
        }
        
        if query_embedding:
            search_kwargs["query_embeddings"] = [query_embedding]
        else:
            search_kwargs["query_texts"] = [query]
        
        if where:
            search_kwargs["where"] = where
        
        if where_document:
            search_kwargs["where_document"] = where_document
        
        results = self._collection.query(**search_kwargs)
        
        # Format results
        documents = []
        if results and results["ids"]:
            for i, doc_id in enumerate(results["ids"][0]):
                doc = {
                    "id": doc_id,
                    "content": results["documents"][0][i] if results["documents"] else "",
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                }
                if results.get("distances"):
                    doc["distance"] = results["distances"][0][i]
                    doc["similarity"] = 1 - doc["distance"]  # Convert distance to similarity
                documents.append(doc)
        
        return documents
    
    def search_by_type(
        self,
        query: str,
        doc_type: str,
        n_results: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Search for documents of a specific type.
        
        Args:
            query: Search query
            doc_type: Document type (e.g., 'conversation', 'research', 'drug_info')
            n_results: Number of results
            
        Returns:
            List of matching documents
        """
        return self.search(
            query=query,
            n_results=n_results,
            where={"type": doc_type}
        )
    
    def get(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a document by ID.
        
        Args:
            doc_id: Document ID
            
        Returns:
            Document dict or None
        """
        results = self._collection.get(ids=[doc_id])
        
        if results and results["ids"]:
            return {
                "id": results["ids"][0],
                "content": results["documents"][0] if results["documents"] else "",
                "metadata": results["metadatas"][0] if results["metadatas"] else {},
            }
        
        return None
    
    def update(
        self,
        doc_id: str,
        content: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Update a document.
        
        Args:
            doc_id: Document ID
            content: New content (optional)
            metadata: New metadata (optional)
            
        Returns:
            True if successful
        """
        update_kwargs = {"ids": [doc_id]}
        
        if content:
            update_kwargs["documents"] = [content]
            embeddings = self._embedding_model.embed([content])
            if embeddings and embeddings[0]:
                update_kwargs["embeddings"] = embeddings
        
        if metadata:
            metadata["updated_at"] = datetime.now().isoformat()
            update_kwargs["metadatas"] = [self._clean_metadata(metadata)]
        
        try:
            self._collection.update(**update_kwargs)
            return True
        except Exception as e:
            self.logger.error(f"Failed to update document: {e}")
            return False
    
    def delete(self, doc_ids: List[str]) -> bool:
        """
        Delete documents by IDs.
        
        Args:
            doc_ids: List of document IDs to delete
            
        Returns:
            True if successful
        """
        try:
            self._collection.delete(ids=doc_ids)
            self.logger.info(f"Deleted {len(doc_ids)} documents")
            return True
        except Exception as e:
            self.logger.error(f"Failed to delete documents: {e}")
            return False
    
    def delete_by_metadata(self, where: Dict[str, Any]) -> bool:
        """
        Delete documents matching metadata conditions.
        
        Args:
            where: Metadata filter conditions
            
        Returns:
            True if successful
        """
        try:
            self._collection.delete(where=where)
            return True
        except Exception as e:
            self.logger.error(f"Failed to delete documents: {e}")
            return False
    
    def count(self) -> int:
        """Get the number of documents in the collection."""
        return self._collection.count()
    
    def clear(self):
        """Clear all documents from the collection."""
        # Delete and recreate the collection
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Medical research agent memory"}
        )
        self.logger.info("Cleared all documents")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store."""
        return {
            "collection_name": self.collection_name,
            "document_count": self.count(),
        }
    
    def _clean_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Clean metadata to ensure valid types for ChromaDB.
        
        ChromaDB only supports str, int, float, bool for metadata values.
        """
        clean = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                clean[key] = value
            elif isinstance(value, (list, dict)):
                # Convert to string
                import json
                clean[key] = json.dumps(value)
            elif value is None:
                clean[key] = ""
            else:
                clean[key] = str(value)
        return clean


class MedicalKnowledgeStore(VectorStore):
    """
    Specialized vector store for medical knowledge.
    
    Provides methods for storing and retrieving different types
    of medical information with appropriate metadata.
    """
    
    def __init__(
        self,
        persist_directory: Optional[str] = "./medical_knowledge_db",
        **kwargs
    ):
        super().__init__(
            collection_name="medical_knowledge",
            persist_directory=persist_directory,
            **kwargs
        )
    
    def add_research(
        self,
        content: str,
        title: str,
        source: str,
        year: Optional[str] = None,
        authors: Optional[str] = None,
        pmid: Optional[str] = None,
        doi: Optional[str] = None,
    ) -> str:
        """Add a research article to the knowledge store."""
        metadata = {
            "type": "research",
            "title": title,
            "source": source,
            "year": year or "",
            "authors": authors or "",
            "pmid": pmid or "",
            "doi": doi or "",
        }
        return self.add(content, metadata)
    
    def add_drug_info(
        self,
        content: str,
        drug_name: str,
        drug_class: Optional[str] = None,
        indications: Optional[str] = None,
    ) -> str:
        """Add drug information to the knowledge store."""
        metadata = {
            "type": "drug_info",
            "drug_name": drug_name,
            "drug_class": drug_class or "",
            "indications": indications or "",
        }
        return self.add(content, metadata)
    
    def add_condition_info(
        self,
        content: str,
        condition_name: str,
        category: Optional[str] = None,
        icd_code: Optional[str] = None,
    ) -> str:
        """Add condition information to the knowledge store."""
        metadata = {
            "type": "condition_info",
            "condition_name": condition_name,
            "category": category or "",
            "icd_code": icd_code or "",
        }
        return self.add(content, metadata)
    
    def add_guideline(
        self,
        content: str,
        title: str,
        organization: str,
        year: Optional[str] = None,
        topic: Optional[str] = None,
    ) -> str:
        """Add a clinical guideline to the knowledge store."""
        metadata = {
            "type": "guideline",
            "title": title,
            "organization": organization,
            "year": year or "",
            "topic": topic or "",
        }
        return self.add(content, metadata)
    
    def add_conversation(
        self,
        content: str,
        conversation_id: str,
        role: str,
        topic: Optional[str] = None,
    ) -> str:
        """Add a conversation message for long-term reference."""
        metadata = {
            "type": "conversation",
            "conversation_id": conversation_id,
            "role": role,
            "topic": topic or "",
        }
        return self.add(content, metadata)
    
    def search_research(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Search research articles."""
        return self.search_by_type(query, "research", n_results)
    
    def search_drugs(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Search drug information."""
        return self.search_by_type(query, "drug_info", n_results)
    
    def search_conditions(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Search condition information."""
        return self.search_by_type(query, "condition_info", n_results)
    
    def search_guidelines(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Search clinical guidelines."""
        return self.search_by_type(query, "guideline", n_results)
    
    def search_conversations(
        self,
        query: str,
        conversation_id: Optional[str] = None,
        n_results: int = 5,
    ) -> List[Dict[str, Any]]:
        """Search conversation history."""
        where = {"type": "conversation"}
        if conversation_id:
            where["conversation_id"] = conversation_id
        return self.search(query, n_results, where=where)
    
    def get_related_knowledge(
        self,
        query: str,
        n_results: int = 10,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Get related knowledge across all types.
        
        Args:
            query: Search query
            n_results: Total results to return
            
        Returns:
            Dict with results grouped by type
        """
        # Search without type filter to get all related content
        all_results = self.search(query, n_results=n_results)
        
        # Group by type
        grouped = {
            "research": [],
            "drug_info": [],
            "condition_info": [],
            "guideline": [],
            "conversation": [],
            "other": [],
        }
        
        for result in all_results:
            doc_type = result.get("metadata", {}).get("type", "other")
            if doc_type in grouped:
                grouped[doc_type].append(result)
            else:
                grouped["other"].append(result)
        
        return grouped

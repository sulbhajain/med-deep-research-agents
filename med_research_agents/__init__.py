"""
Medical Research Agents Package

A deep research medical chatbot built with multi-agent architecture
using Ollama for local LLM inference.
"""

__version__ = "0.1.0"
__author__ = "Medical AI Research Team"

from .agents.orchestrator import OrchestratorAgent, Trajectory, TrajectoryStep
from .agents.researcher import ResearcherAgent
from .agents.analyzer import AnalyzerAgent
from .agents.summarizer import SummarizerAgent
from .core.ollama_client import OllamaClient
from .core.conversation import ConversationManager
from .core.memory import AgentMemory, MemoryItem

# Optional vector store imports
try:
    from .core.vector_store import VectorStore, MedicalKnowledgeStore, EmbeddingModel
    _VECTOR_STORE_AVAILABLE = True
except ImportError:
    _VECTOR_STORE_AVAILABLE = False
    VectorStore = None
    MedicalKnowledgeStore = None
    EmbeddingModel = None

# Optional MCP imports
try:
    from .mcp import MCPClient, MCPFetchTool, MCPMemoryTool
    _MCP_AVAILABLE = True
except ImportError:
    _MCP_AVAILABLE = False
    MCPClient = None
    MCPFetchTool = None
    MCPMemoryTool = None

__all__ = [
    "OrchestratorAgent",
    "Trajectory",
    "TrajectoryStep",
    "ResearcherAgent", 
    "AnalyzerAgent",
    "SummarizerAgent",
    "OllamaClient",
    "ConversationManager",
    "AgentMemory",
    "MemoryItem",
    "VectorStore",
    "MedicalKnowledgeStore",
    "EmbeddingModel",
    "MCPClient",
    "MCPFetchTool",
    "MCPMemoryTool",
]


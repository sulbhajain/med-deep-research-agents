"""
Base Agent Class

Provides the foundation for all specialized medical research agents.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
import logging

from ..core.ollama_client import OllamaClient
from ..core.memory import AgentMemory


@dataclass
class AgentResponse:
    """Structured response from an agent."""
    content: str
    agent_name: str
    confidence: float = 0.0
    sources: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "agent_name": self.agent_name,
            "confidence": self.confidence,
            "sources": self.sources,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat(),
        }


class BaseAgent(ABC):
    """
    Abstract base class for all medical research agents.
    
    Provides common functionality for LLM interaction, memory management,
    and structured response generation.
    """
    
    def __init__(
        self,
        name: str,
        model: str = "llama3.2",
        ollama_client: Optional[OllamaClient] = None,
        memory: Optional[AgentMemory] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ):
        self.name = name
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.logger = logging.getLogger(f"agent.{name}")
        
        # Initialize Ollama client
        self.client = ollama_client or OllamaClient()
        
        # Initialize memory
        self.memory = memory or AgentMemory()
        
        # Set system prompt
        self.system_prompt = system_prompt or self._default_system_prompt()
        
    @abstractmethod
    def _default_system_prompt(self) -> str:
        """Return the default system prompt for this agent type."""
        pass
    
    @abstractmethod
    async def process(self, query: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        Process a query and return a structured response.
        
        Args:
            query: The user's query or task description
            context: Optional additional context for processing
            
        Returns:
            AgentResponse with the processed result
        """
        pass
    
    async def _generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        stream: bool = False,
    ) -> str:
        """
        Generate a response using the Ollama model.
        
        Args:
            prompt: The prompt to send to the model
            context: Optional context to include
            stream: Whether to stream the response
            
        Returns:
            The generated text response
        """
        messages = [
            {"role": "system", "content": self.system_prompt}
        ]
        
        # Add conversation history from memory
        for msg in self.memory.get_recent_messages(limit=10):
            messages.append(msg)
        
        # Add context if provided
        if context:
            messages.append({
                "role": "user",
                "content": f"Context:\n{context}\n\nQuery: {prompt}"
            })
        else:
            messages.append({"role": "user", "content": prompt})
        
        response = await self.client.chat(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=stream,
        )
        
        # Store in memory
        self.memory.add_message("user", prompt)
        self.memory.add_message("assistant", response)
        
        return response
    
    def _extract_confidence(self, response: str) -> float:
        """
        Extract confidence score from response if present.
        Default implementation returns 0.8.
        """
        # Override in subclasses for specific confidence extraction
        return 0.8
    
    async def chat(self, query: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        Convenience method that wraps process() for chat-style interaction.
        
        Args:
            query: The user's query
            context: Optional additional context
            
        Returns:
            AgentResponse with the result
        """
        return await self.process(query, context)
    
    def reset_memory(self):
        """Clear the agent's conversation memory."""
        self.memory.clear()
        self.logger.info(f"Memory cleared for agent: {self.name}")
    
    async def close(self):
        """Close the agent and cleanup resources."""
        if self.client:
            await self.client.close()
        self.logger.info(f"Agent closed: {self.name}")
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', model='{self.model}')"

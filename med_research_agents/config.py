"""
Configuration Module

Configuration settings for the medical research agents.
"""

from typing import Any, Dict, Optional
from dataclasses import dataclass, field
from pathlib import Path
import os
import json


@dataclass
class OllamaSettings:
    """Ollama LLM settings."""
    host: str = "localhost"
    port: int = 11434
    default_model: str = "llama3.2"
    timeout: int = 120
    temperature: float = 0.7
    max_tokens: int = 4096


@dataclass
class AgentSettings:
    """Agent behavior settings."""
    max_memory_items: int = 100
    max_context_messages: int = 10
    enable_pubmed: bool = True
    default_audience: str = "patient"


@dataclass
class SafetySettings:
    """Safety and compliance settings."""
    include_disclaimers: bool = True
    emergency_detection: bool = True
    max_query_length: int = 10000
    content_filtering: bool = True


@dataclass
class Config:
    """
    Main configuration class for medical research agents.
    """
    ollama: OllamaSettings = field(default_factory=OllamaSettings)
    agents: AgentSettings = field(default_factory=AgentSettings)
    safety: SafetySettings = field(default_factory=SafetySettings)
    
    # API Keys (should be set via environment variables)
    pubmed_api_key: Optional[str] = None
    pubmed_email: Optional[str] = None
    
    # Logging settings
    log_level: str = "INFO"
    log_file: Optional[str] = None
    
    def __post_init__(self):
        """Load environment variables after initialization."""
        self.pubmed_api_key = os.getenv("PUBMED_API_KEY", self.pubmed_api_key)
        self.pubmed_email = os.getenv("PUBMED_EMAIL", self.pubmed_email)
    
    @classmethod
    def from_file(cls, filepath: str) -> "Config":
        """
        Load configuration from a JSON file.
        
        Args:
            filepath: Path to configuration file
            
        Returns:
            Config instance
        """
        path = Path(filepath)
        if not path.exists():
            return cls()
        
        with open(path, 'r') as f:
            data = json.load(f)
        
        return cls.from_dict(data)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        """
        Create configuration from dictionary.
        
        Args:
            data: Configuration dictionary
            
        Returns:
            Config instance
        """
        config = cls()
        
        if "ollama" in data:
            config.ollama = OllamaSettings(**data["ollama"])
        
        if "agents" in data:
            config.agents = AgentSettings(**data["agents"])
        
        if "safety" in data:
            config.safety = SafetySettings(**data["safety"])
        
        if "pubmed_api_key" in data:
            config.pubmed_api_key = data["pubmed_api_key"]
        
        if "pubmed_email" in data:
            config.pubmed_email = data["pubmed_email"]
        
        if "log_level" in data:
            config.log_level = data["log_level"]
        
        if "log_file" in data:
            config.log_file = data["log_file"]
        
        return config
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.
        
        Returns:
            Configuration dictionary
        """
        return {
            "ollama": {
                "host": self.ollama.host,
                "port": self.ollama.port,
                "default_model": self.ollama.default_model,
                "timeout": self.ollama.timeout,
                "temperature": self.ollama.temperature,
                "max_tokens": self.ollama.max_tokens,
            },
            "agents": {
                "max_memory_items": self.agents.max_memory_items,
                "max_context_messages": self.agents.max_context_messages,
                "enable_pubmed": self.agents.enable_pubmed,
                "default_audience": self.agents.default_audience,
            },
            "safety": {
                "include_disclaimers": self.safety.include_disclaimers,
                "emergency_detection": self.safety.emergency_detection,
                "max_query_length": self.safety.max_query_length,
                "content_filtering": self.safety.content_filtering,
            },
            "log_level": self.log_level,
            "log_file": self.log_file,
        }
    
    def save(self, filepath: str):
        """
        Save configuration to a JSON file.
        
        Args:
            filepath: Path to save configuration
        """
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


# Default configuration instance
default_config = Config()


def get_config() -> Config:
    """Get the default configuration."""
    return default_config


def load_config(filepath: Optional[str] = None) -> Config:
    """
    Load configuration from file or return default.
    
    Args:
        filepath: Optional path to configuration file
        
    Returns:
        Config instance
    """
    global default_config
    
    if filepath:
        default_config = Config.from_file(filepath)
    else:
        # Try to load from default locations
        default_paths = [
            "med_agents_config.json",
            "~/.med_agents/config.json",
            "/etc/med_agents/config.json",
        ]
        
        for path in default_paths:
            expanded_path = Path(path).expanduser()
            if expanded_path.exists():
                default_config = Config.from_file(str(expanded_path))
                break
    
    return default_config

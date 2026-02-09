"""
Tests for the Ollama client.
"""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from med_research_agents.core.ollama_client import OllamaClient, OllamaError


@pytest.fixture
def client():
    """Create an Ollama client for testing."""
    return OllamaClient(host="localhost", port=11434)


class TestOllamaClient:
    """Tests for OllamaClient class."""
    
    @pytest.mark.asyncio
    async def test_client_initialization(self, client):
        """Test client initializes with correct config."""
        assert client.config.host == "localhost"
        assert client.config.port == 11434
        assert client.config.base_url == "http://localhost:11434"
    
    @pytest.mark.asyncio
    async def test_chat_formats_messages_correctly(self, client):
        """Test that chat method formats messages properly."""
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]
        
        with patch.object(client, '_get_session') as mock_session:
            mock_response = AsyncMock()
            mock_response.status = 200
            mock_response.json = AsyncMock(return_value={
                "message": {"content": "Hi there!"}
            })
            
            mock_session.return_value.post = MagicMock(
                return_value=AsyncMock(__aenter__=AsyncMock(return_value=mock_response))
            )
            
            response = await client.chat("llama3.2", messages)
            assert response == "Hi there!"
    
    @pytest.mark.asyncio
    async def test_is_available_returns_true_when_connected(self, client):
        """Test is_available returns True when Ollama responds."""
        with patch.object(client, '_get_session') as mock_session:
            mock_response = AsyncMock()
            mock_response.status = 200
            
            mock_session.return_value.get = MagicMock(
                return_value=AsyncMock(__aenter__=AsyncMock(return_value=mock_response))
            )
            
            result = await client.is_available()
            assert result is True
    
    @pytest.mark.asyncio
    async def test_is_available_returns_false_on_error(self, client):
        """Test is_available returns False on connection error."""
        with patch.object(client, '_get_session') as mock_session:
            mock_session.return_value.get = MagicMock(
                side_effect=Exception("Connection refused")
            )
            
            result = await client.is_available()
            assert result is False


class TestOllamaConfig:
    """Tests for Ollama configuration."""
    
    def test_default_config(self):
        """Test default configuration values."""
        from med_research_agents.core.ollama_client import OllamaConfig
        
        config = OllamaConfig()
        assert config.host == "localhost"
        assert config.port == 11434
        assert config.timeout == 120
    
    def test_custom_config(self):
        """Test custom configuration."""
        from med_research_agents.core.ollama_client import OllamaConfig
        
        config = OllamaConfig(host="192.168.1.100", port=8080, timeout=60)
        assert config.host == "192.168.1.100"
        assert config.port == 8080
        assert config.base_url == "http://192.168.1.100:8080"

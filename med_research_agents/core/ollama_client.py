"""
Ollama Client

Async client for interacting with local Ollama LLM instances.
"""

import asyncio
import aiohttp
import json
from typing import Any, Dict, List, Optional, AsyncGenerator
from dataclasses import dataclass
import logging


@dataclass
class OllamaConfig:
    """Configuration for Ollama client."""
    host: str = "localhost"
    port: int = 11434
    timeout: int = 120
    
    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


class OllamaClient:
    """
    Async client for Ollama API.
    
    Provides methods for chat completion, embeddings, and model management
    with support for streaming responses.
    """
    
    def __init__(
        self,
        config: Optional[OllamaConfig] = None,
        host: str = "localhost",
        port: int = 11434,
        timeout: int = 120,
    ):
        """
        Initialize the Ollama client.
        
        Args:
            config: Optional OllamaConfig object
            host: Ollama server host
            port: Ollama server port
            timeout: Request timeout in seconds
        """
        if config:
            self.config = config
        else:
            self.config = OllamaConfig(host=host, port=port, timeout=timeout)
        
        self.logger = logging.getLogger("ollama_client")
        self._session: Optional[aiohttp.ClientSession] = None
    
    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create an aiohttp session."""
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session
    
    async def close(self):
        """Close the client session."""
        if self._session and not self._session.closed:
            await self._session.close()
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
    
    async def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        stream: bool = False,
        **kwargs
    ) -> str:
        """
        Send a chat completion request to Ollama.
        
        Args:
            model: Model name (e.g., "llama3.2", "mistral", "codellama")
            messages: List of message dicts with "role" and "content"
            temperature: Sampling temperature (0.0-1.0)
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            **kwargs: Additional parameters for Ollama
            
        Returns:
            Generated text response
        """
        session = await self._get_session()
        
        payload = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                **kwargs.get("options", {})
            }
        }
        
        url = f"{self.config.base_url}/api/chat"
        
        try:
            async with session.post(url, json=payload) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise OllamaError(f"Ollama API error: {response.status} - {error_text}")
                
                if stream:
                    return await self._handle_stream(response)
                else:
                    result = await response.json()
                    return result.get("message", {}).get("content", "")
                    
        except aiohttp.ClientError as e:
            self.logger.error(f"Connection error: {e}")
            raise OllamaConnectionError(f"Failed to connect to Ollama: {e}")
    
    async def _handle_stream(self, response: aiohttp.ClientResponse) -> str:
        """Handle streaming response from Ollama."""
        full_response = ""
        
        async for line in response.content:
            if line:
                try:
                    data = json.loads(line.decode('utf-8'))
                    if "message" in data:
                        content = data["message"].get("content", "")
                        full_response += content
                    if data.get("done", False):
                        break
                except json.JSONDecodeError:
                    continue
        
        return full_response
    
    async def chat_stream(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        **kwargs
    ) -> AsyncGenerator[str, None]:
        """
        Stream chat completion responses.
        
        Args:
            model: Model name
            messages: List of message dicts
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            **kwargs: Additional parameters
            
        Yields:
            Text chunks as they are generated
        """
        session = await self._get_session()
        
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                **kwargs.get("options", {})
            }
        }
        
        url = f"{self.config.base_url}/api/chat"
        
        async with session.post(url, json=payload) as response:
            if response.status != 200:
                error_text = await response.text()
                raise OllamaError(f"Ollama API error: {response.status} - {error_text}")
            
            async for line in response.content:
                if line:
                    try:
                        data = json.loads(line.decode('utf-8'))
                        if "message" in data:
                            content = data["message"].get("content", "")
                            if content:
                                yield content
                        if data.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue
    
    async def generate(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        stream: bool = False,
        **kwargs
    ) -> str:
        """
        Generate text completion (non-chat format).
        
        Args:
            model: Model name
            prompt: Input prompt
            system: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            stream: Whether to stream
            **kwargs: Additional parameters
            
        Returns:
            Generated text
        """
        session = await self._get_session()
        
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": stream,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                **kwargs.get("options", {})
            }
        }
        
        if system:
            payload["system"] = system
        
        url = f"{self.config.base_url}/api/generate"
        
        async with session.post(url, json=payload) as response:
            if response.status != 200:
                error_text = await response.text()
                raise OllamaError(f"Ollama API error: {response.status} - {error_text}")
            
            if stream:
                full_response = ""
                async for line in response.content:
                    if line:
                        try:
                            data = json.loads(line.decode('utf-8'))
                            full_response += data.get("response", "")
                            if data.get("done", False):
                                break
                        except json.JSONDecodeError:
                            continue
                return full_response
            else:
                result = await response.json()
                return result.get("response", "")
    
    async def embeddings(
        self,
        model: str,
        text: str,
    ) -> List[float]:
        """
        Generate embeddings for text.
        
        Args:
            model: Embedding model name
            text: Text to embed
            
        Returns:
            List of embedding values
        """
        session = await self._get_session()
        
        payload = {
            "model": model,
            "prompt": text,
        }
        
        url = f"{self.config.base_url}/api/embeddings"
        
        async with session.post(url, json=payload) as response:
            if response.status != 200:
                error_text = await response.text()
                raise OllamaError(f"Ollama API error: {response.status} - {error_text}")
            
            result = await response.json()
            return result.get("embedding", [])
    
    async def list_models(self) -> List[Dict[str, Any]]:
        """
        List available models.
        
        Returns:
            List of model information dicts
        """
        session = await self._get_session()
        
        url = f"{self.config.base_url}/api/tags"
        
        async with session.get(url) as response:
            if response.status != 200:
                error_text = await response.text()
                raise OllamaError(f"Ollama API error: {response.status} - {error_text}")
            
            result = await response.json()
            return result.get("models", [])
    
    async def model_info(self, model: str) -> Dict[str, Any]:
        """
        Get information about a specific model.
        
        Args:
            model: Model name
            
        Returns:
            Model information dict
        """
        session = await self._get_session()
        
        url = f"{self.config.base_url}/api/show"
        payload = {"name": model}
        
        async with session.post(url, json=payload) as response:
            if response.status != 200:
                error_text = await response.text()
                raise OllamaError(f"Ollama API error: {response.status} - {error_text}")
            
            return await response.json()
    
    async def pull_model(self, model: str) -> bool:
        """
        Pull a model from Ollama library.
        
        Args:
            model: Model name to pull
            
        Returns:
            True if successful
        """
        session = await self._get_session()
        
        url = f"{self.config.base_url}/api/pull"
        payload = {"name": model, "stream": False}
        
        self.logger.info(f"Pulling model: {model}")
        
        async with session.post(url, json=payload) as response:
            if response.status != 200:
                error_text = await response.text()
                raise OllamaError(f"Failed to pull model: {response.status} - {error_text}")
            
            self.logger.info(f"Successfully pulled model: {model}")
            return True
    
    async def is_available(self) -> bool:
        """
        Check if Ollama server is available.
        
        Returns:
            True if server is responding
        """
        try:
            session = await self._get_session()
            url = f"{self.config.base_url}/api/tags"
            
            async with session.get(url) as response:
                return response.status == 200
        except Exception:
            return False


class OllamaError(Exception):
    """Base exception for Ollama errors."""
    pass


class OllamaConnectionError(OllamaError):
    """Exception for connection errors."""
    pass


class OllamaModelError(OllamaError):
    """Exception for model-related errors."""
    pass


# Synchronous wrapper for non-async contexts
class OllamaClientSync:
    """
    Synchronous wrapper for OllamaClient.
    
    Useful for simple scripts that don't use async/await.
    """
    
    def __init__(self, **kwargs):
        self._async_client = OllamaClient(**kwargs)
    
    def _run(self, coro):
        """Run a coroutine synchronously."""
        return asyncio.get_event_loop().run_until_complete(coro)
    
    def chat(self, model: str, messages: List[Dict[str, str]], **kwargs) -> str:
        return self._run(self._async_client.chat(model, messages, **kwargs))
    
    def generate(self, model: str, prompt: str, **kwargs) -> str:
        return self._run(self._async_client.generate(model, prompt, **kwargs))
    
    def embeddings(self, model: str, text: str) -> List[float]:
        return self._run(self._async_client.embeddings(model, text))
    
    def list_models(self) -> List[Dict[str, Any]]:
        return self._run(self._async_client.list_models())
    
    def is_available(self) -> bool:
        return self._run(self._async_client.is_available())
    
    def close(self):
        self._run(self._async_client.close())

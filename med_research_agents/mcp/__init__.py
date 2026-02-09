"""
MCP (Model Context Protocol) Integration

Provides integration with MCP servers for enhanced capabilities:
- fetch: HTTP requests and web content fetching
- memory: Persistent knowledge graph storage
"""

from .client import MCPClient
from .fetch_tool import MCPFetchTool
from .memory_tool import MCPMemoryTool

__all__ = [
    "MCPClient",
    "MCPFetchTool", 
    "MCPMemoryTool",
]

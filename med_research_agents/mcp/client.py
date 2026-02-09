"""
MCP Client

A Python client for communicating with MCP (Model Context Protocol) servers
via JSON-RPC over stdio.
"""

import asyncio
import json
import logging
import subprocess
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class MCPTool:
    """Represents an MCP tool."""
    name: str
    description: str
    input_schema: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MCPResource:
    """Represents an MCP resource."""
    uri: str
    name: str
    description: str = ""
    mime_type: str = "text/plain"


class MCPClient:
    """
    Client for communicating with MCP servers.
    
    Uses JSON-RPC 2.0 over stdio to communicate with MCP server processes.
    """
    
    def __init__(
        self,
        server_command: List[str],
        server_env: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize MCP client.
        
        Args:
            server_command: Command to start the MCP server (e.g., ["npx", "-y", "@modelcontextprotocol/server-fetch"])
            server_env: Optional environment variables for the server process
        """
        self.server_command = server_command
        self.server_env = server_env or {}
        self.process: Optional[subprocess.Popen] = None
        self.logger = logging.getLogger("mcp.client")
        self._request_id = 0
        self._initialized = False
        self._tools: List[MCPTool] = []
        self._resources: List[MCPResource] = []
        self._lock = asyncio.Lock()
    
    async def start(self) -> bool:
        """Start the MCP server process."""
        try:
            import os
            env = {**os.environ, **self.server_env}
            
            self.process = subprocess.Popen(
                self.server_command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True,
                bufsize=1,
            )
            
            # Initialize the connection
            await self._initialize()
            self._initialized = True
            self.logger.info(f"MCP server started: {' '.join(self.server_command)}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to start MCP server: {e}")
            return False
    
    async def stop(self):
        """Stop the MCP server process."""
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None
            self._initialized = False
            self.logger.info("MCP server stopped")
    
    def _next_id(self) -> int:
        """Get next request ID."""
        self._request_id += 1
        return self._request_id
    
    async def _send_request(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """Send a JSON-RPC request to the server."""
        if not self.process or not self.process.stdin or not self.process.stdout:
            raise RuntimeError("MCP server not running")
        
        async with self._lock:
            request = {
                "jsonrpc": "2.0",
                "id": self._next_id(),
                "method": method,
            }
            if params:
                request["params"] = params
            
            # Send request
            request_str = json.dumps(request) + "\n"
            self.process.stdin.write(request_str)
            self.process.stdin.flush()
            
            # Read response
            response_line = await asyncio.get_event_loop().run_in_executor(
                None, self.process.stdout.readline
            )
            
            if not response_line:
                raise RuntimeError("No response from MCP server")
            
            response = json.loads(response_line)
            
            if "error" in response:
                error = response["error"]
                raise RuntimeError(f"MCP error: {error.get('message', 'Unknown error')}")
            
            return response.get("result")
    
    async def _send_notification(self, method: str, params: Optional[Dict[str, Any]] = None):
        """Send a JSON-RPC notification (no response expected)."""
        if not self.process or not self.process.stdin:
            raise RuntimeError("MCP server not running")
        
        notification = {
            "jsonrpc": "2.0",
            "method": method,
        }
        if params:
            notification["params"] = params
        
        notification_str = json.dumps(notification) + "\n"
        self.process.stdin.write(notification_str)
        self.process.stdin.flush()
    
    async def _initialize(self):
        """Initialize the MCP connection."""
        # Send initialize request
        result = await self._send_request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "roots": {"listChanged": True},
            },
            "clientInfo": {
                "name": "med-research-agents",
                "version": "0.1.0"
            }
        })
        
        # Send initialized notification
        await self._send_notification("notifications/initialized")
        
        # Get available tools
        try:
            tools_result = await self._send_request("tools/list")
            self._tools = [
                MCPTool(
                    name=t["name"],
                    description=t.get("description", ""),
                    input_schema=t.get("inputSchema", {})
                )
                for t in tools_result.get("tools", [])
            ]
        except Exception as e:
            self.logger.warning(f"Could not list tools: {e}")
        
        # Get available resources
        try:
            resources_result = await self._send_request("resources/list")
            self._resources = [
                MCPResource(
                    uri=r["uri"],
                    name=r["name"],
                    description=r.get("description", ""),
                    mime_type=r.get("mimeType", "text/plain")
                )
                for r in resources_result.get("resources", [])
            ]
        except Exception as e:
            self.logger.warning(f"Could not list resources: {e}")
    
    @property
    def tools(self) -> List[MCPTool]:
        """Get available tools."""
        return self._tools
    
    @property
    def resources(self) -> List[MCPResource]:
        """Get available resources."""
        return self._resources
    
    async def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Any:
        """
        Call an MCP tool.
        
        Args:
            name: Tool name
            arguments: Tool arguments
            
        Returns:
            Tool result
        """
        if not self._initialized:
            raise RuntimeError("MCP client not initialized")
        
        result = await self._send_request("tools/call", {
            "name": name,
            "arguments": arguments or {}
        })
        
        return result
    
    async def read_resource(self, uri: str) -> str:
        """
        Read an MCP resource.
        
        Args:
            uri: Resource URI
            
        Returns:
            Resource content
        """
        if not self._initialized:
            raise RuntimeError("MCP client not initialized")
        
        result = await self._send_request("resources/read", {
            "uri": uri
        })
        
        contents = result.get("contents", [])
        if contents:
            return contents[0].get("text", "")
        return ""
    
    async def __aenter__(self):
        await self.start()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.stop()

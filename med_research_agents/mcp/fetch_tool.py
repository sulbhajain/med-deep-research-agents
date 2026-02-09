"""
MCP Fetch Tool

Wrapper for the MCP fetch server that provides HTTP request capabilities
for fetching web content, APIs, and medical databases.
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional
from dataclasses import dataclass

from .client import MCPClient


@dataclass
class FetchResult:
    """Result from a fetch operation."""
    url: str
    content: str
    content_type: str = "text/html"
    status_code: int = 200
    error: Optional[str] = None
    
    @property
    def is_success(self) -> bool:
        return self.error is None and 200 <= self.status_code < 300


class MCPFetchTool:
    """
    Tool for fetching web content via MCP fetch server.
    
    Useful for:
    - Fetching medical articles and research papers
    - Querying medical APIs (PubMed, ClinicalTrials.gov, etc.)
    - Getting drug information from online databases
    """
    
    def __init__(
        self,
        user_agent: str = "MedicalResearchAgent/1.0",
        timeout: int = 30,
    ):
        """
        Initialize the fetch tool.
        
        Args:
            user_agent: User agent string for requests
            timeout: Request timeout in seconds
        """
        self.user_agent = user_agent
        self.timeout = timeout
        self.logger = logging.getLogger("mcp.fetch")
        self._client: Optional[MCPClient] = None
        self._started = False
    
    async def start(self) -> bool:
        """Start the MCP fetch server."""
        try:
            self._client = MCPClient(
                server_command=["npx", "-y", "@modelcontextprotocol/server-fetch"],
                server_env={}
            )
            success = await self._client.start()
            self._started = success
            
            if success:
                self.logger.info("MCP Fetch server started")
                self.logger.info(f"Available tools: {[t.name for t in self._client.tools]}")
            
            return success
        except Exception as e:
            self.logger.error(f"Failed to start fetch server: {e}")
            return False
    
    async def stop(self):
        """Stop the MCP fetch server."""
        if self._client:
            await self._client.stop()
            self._started = False
            self.logger.info("MCP Fetch server stopped")
    
    async def fetch(self, url: str, max_length: int = 50000) -> FetchResult:
        """
        Fetch content from a URL.
        
        Args:
            url: URL to fetch
            max_length: Maximum content length to return
            
        Returns:
            FetchResult with the fetched content
        """
        if not self._started:
            await self.start()
        
        if not self._client:
            return FetchResult(
                url=url,
                content="",
                error="Fetch client not initialized"
            )
        
        try:
            result = await self._client.call_tool("fetch", {
                "url": url,
                "max_length": max_length,
            })
            
            # Extract content from result
            content = ""
            content_type = "text/html"
            
            if isinstance(result, dict):
                contents = result.get("content", [])
                if contents and len(contents) > 0:
                    content = contents[0].get("text", "")
                    content_type = contents[0].get("mimeType", "text/html")
            
            return FetchResult(
                url=url,
                content=content,
                content_type=content_type,
            )
            
        except Exception as e:
            self.logger.error(f"Fetch failed for {url}: {e}")
            return FetchResult(
                url=url,
                content="",
                error=str(e)
            )
    
    async def fetch_pubmed_article(self, pmid: str) -> FetchResult:
        """
        Fetch a PubMed article by PMID.
        
        Args:
            pmid: PubMed ID
            
        Returns:
            FetchResult with article content
        """
        url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        return await self.fetch(url)
    
    async def fetch_pubmed_search(self, query: str, max_results: int = 10) -> FetchResult:
        """
        Search PubMed and fetch results.
        
        Args:
            query: Search query
            max_results: Maximum results to return
            
        Returns:
            FetchResult with search results
        """
        # Use PubMed E-utilities API
        base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
        search_url = f"{base_url}/esearch.fcgi?db=pubmed&term={query}&retmax={max_results}&retmode=json"
        return await self.fetch(search_url)
    
    async def fetch_clinical_trials(self, condition: str, max_results: int = 10) -> FetchResult:
        """
        Search ClinicalTrials.gov for trials.
        
        Args:
            condition: Medical condition to search
            max_results: Maximum results
            
        Returns:
            FetchResult with clinical trial data
        """
        url = f"https://clinicaltrials.gov/api/v2/studies?query.cond={condition}&pageSize={max_results}&format=json"
        return await self.fetch(url)
    
    async def fetch_drug_info(self, drug_name: str) -> FetchResult:
        """
        Fetch drug information from OpenFDA.
        
        Args:
            drug_name: Name of the drug
            
        Returns:
            FetchResult with drug information
        """
        url = f"https://api.fda.gov/drug/label.json?search=openfda.brand_name:{drug_name}&limit=5"
        return await self.fetch(url)
    
    async def fetch_multiple(self, urls: List[str]) -> List[FetchResult]:
        """
        Fetch multiple URLs concurrently.
        
        Args:
            urls: List of URLs to fetch
            
        Returns:
            List of FetchResults
        """
        tasks = [self.fetch(url) for url in urls]
        return await asyncio.gather(*tasks)
    
    async def __aenter__(self):
        await self.start()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.stop()

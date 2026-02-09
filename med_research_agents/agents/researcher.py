"""
Researcher Agent

Specialized agent for gathering medical research information from
various sources including PubMed, clinical databases, and medical literature.
Supports MCP fetch server for enhanced web fetching capabilities.
"""

from typing import Any, Dict, List, Optional
import logging

from .base_agent import BaseAgent, AgentResponse
from ..core.ollama_client import OllamaClient
from ..core.memory import AgentMemory
from ..tools.pubmed_search import PubMedSearch
from ..tools.medical_database import MedicalDatabaseTool

# Optional MCP import
try:
    from ..mcp.fetch_tool import MCPFetchTool
    _MCP_AVAILABLE = True
except ImportError:
    _MCP_AVAILABLE = False
    MCPFetchTool = None


class ResearcherAgent(BaseAgent):
    """
    Research specialist agent for medical information gathering.
    
    Capabilities:
    - Search PubMed and medical databases
    - Extract relevant information from research papers
    - Identify key studies and clinical evidence
    - Gather drug and treatment information
    """
    
    def __init__(
        self,
        model: str = "llama3.2",
        ollama_client: Optional[OllamaClient] = None,
        memory: Optional[AgentMemory] = None,
        enable_pubmed: bool = True,
        pubmed_api_key: Optional[str] = None,
        enable_mcp_fetch: bool = False,
        **kwargs
    ):
        super().__init__(
            name="researcher",
            model=model,
            ollama_client=ollama_client,
            memory=memory,
            **kwargs
        )
        self.logger = logging.getLogger("agent.researcher")
        
        # Initialize tools
        self.pubmed = PubMedSearch(api_key=pubmed_api_key) if enable_pubmed else None
        self.med_database = MedicalDatabaseTool()
        
        # Initialize MCP fetch tool if enabled
        self.mcp_fetch = None  # Type: Optional[MCPFetchTool]
        self._enable_mcp_fetch = enable_mcp_fetch and _MCP_AVAILABLE
        if self._enable_mcp_fetch and MCPFetchTool is not None:
            self.mcp_fetch = MCPFetchTool()
        
    def _default_system_prompt(self) -> str:
        return """You are a Medical Research Agent specialized in gathering and presenting
medical research information.

Your expertise includes:
- Searching and interpreting medical research databases
- Understanding clinical trials and study designs
- Identifying evidence quality and relevance
- Extracting key findings from medical literature
- Knowledge of drug interactions and contraindications

Guidelines:
1. Always cite sources when providing research information
2. Distinguish between established facts and emerging research
3. Note the quality and type of evidence (RCT, meta-analysis, case study, etc.)
4. Highlight any limitations or conflicting findings
5. Use appropriate medical terminology while remaining accessible

When you don't have access to specific data, clearly state what would need to be
verified through proper medical databases or healthcare professionals."""

    async def _search_literature(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """
        Search medical literature for relevant research.
        
        Args:
            query: Search query
            max_results: Maximum number of results to return
            
        Returns:
            List of research article summaries
        """
        results = []
        
        # Search PubMed if available
        if self.pubmed:
            try:
                pubmed_results = await self.pubmed.search(query, max_results=max_results)
                results.extend(pubmed_results)
            except Exception as e:
                self.logger.warning(f"PubMed search failed: {e}")
        
        # Search medical database
        try:
            db_results = await self.med_database.search(query, max_results=max_results)
            results.extend(db_results)
        except Exception as e:
            self.logger.warning(f"Medical database search failed: {e}")
        
        # Use MCP fetch for additional sources if enabled
        if self.mcp_fetch and self._enable_mcp_fetch:
            try:
                # Fetch from clinical trials
                ct_result = await self.mcp_fetch.fetch_clinical_trials(query, max_results=3)
                if ct_result.is_success and ct_result.content:
                    results.append({
                        "title": "ClinicalTrials.gov Results",
                        "source": "ClinicalTrials.gov",
                        "abstract": ct_result.content[:1000],
                        "year": "2024",
                    })
            except Exception as e:
                self.logger.warning(f"MCP fetch failed: {e}")
        
        return results
    
    async def _format_research_context(self, results: List[Dict[str, Any]]) -> str:
        """Format research results into context for the LLM."""
        if not results:
            return "No specific research results found. Providing response based on general medical knowledge."
        
        formatted = "Relevant Research Findings:\n\n"
        for i, result in enumerate(results, 1):
            formatted += f"{i}. **{result.get('title', 'Unknown Title')}**\n"
            formatted += f"   Authors: {result.get('authors', 'Unknown')}\n"
            formatted += f"   Source: {result.get('source', 'Unknown')}\n"
            formatted += f"   Year: {result.get('year', 'Unknown')}\n"
            if result.get('abstract'):
                formatted += f"   Summary: {result['abstract'][:300]}...\n"
            formatted += "\n"
        
        return formatted
    
    async def process(self, query: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        Process a research query.
        
        Args:
            query: The research query
            context: Optional additional context
            
        Returns:
            AgentResponse with research findings
        """
        self.logger.info(f"Researching: {query[:100]}...")
        
        # Search for relevant literature
        research_results = await self._search_literature(query)
        research_context = await self._format_research_context(research_results)
        
        # Generate research summary
        research_prompt = f"""Based on your medical knowledge and the following research context,
provide a comprehensive research summary for this query:

Query: {query}

{research_context}

Please provide:
1. Key findings relevant to the query
2. Quality and type of evidence available
3. Any important caveats or limitations
4. Suggestions for further research if needed"""

        response_content = await self._generate(research_prompt, context=str(context) if context else None)
        
        # Extract sources from results
        sources = [
            f"{r.get('title', 'Unknown')} ({r.get('source', 'Unknown')}, {r.get('year', 'Unknown')})"
            for r in research_results
        ]
        
        return AgentResponse(
            content=response_content,
            agent_name=self.name,
            confidence=0.85 if research_results else 0.7,
            sources=sources,
            metadata={
                "query": query,
                "num_sources": len(research_results),
                "research_results": research_results,
            }
        )
    
    async def search_drugs(self, drug_name: str) -> AgentResponse:
        """
        Search for information about a specific drug.
        
        Args:
            drug_name: Name of the drug to search
            
        Returns:
            AgentResponse with drug information
        """
        drug_prompt = f"""Provide comprehensive information about the drug: {drug_name}

Include:
1. Drug class and mechanism of action
2. Common indications and uses
3. Dosage forms and typical dosing
4. Common side effects and adverse reactions
5. Important drug interactions
6. Contraindications
7. Special populations considerations (pregnancy, elderly, etc.)

Note: This is for educational purposes. Always verify with official prescribing
information and consult healthcare professionals for medical decisions."""

        response_content = await self._generate(drug_prompt)
        
        return AgentResponse(
            content=response_content,
            agent_name=self.name,
            confidence=0.8,
            sources=["Medical knowledge base"],
            metadata={"drug_name": drug_name, "query_type": "drug_info"}
        )
    
    async def search_condition(self, condition: str) -> AgentResponse:
        """
        Search for information about a medical condition.
        
        Args:
            condition: Name of the medical condition
            
        Returns:
            AgentResponse with condition information
        """
        condition_prompt = f"""Provide comprehensive medical information about: {condition}

Include:
1. Definition and overview
2. Epidemiology (prevalence, demographics)
3. Pathophysiology
4. Signs and symptoms
5. Diagnosis criteria and methods
6. Treatment options (pharmacological and non-pharmacological)
7. Prognosis and complications
8. Prevention strategies (if applicable)

Note: This information is for educational purposes. Always consult healthcare
professionals for diagnosis and treatment decisions."""

        response_content = await self._generate(condition_prompt)
        
        return AgentResponse(
            content=response_content,
            agent_name=self.name,
            confidence=0.8,
            sources=["Medical knowledge base"],
            metadata={"condition": condition, "query_type": "condition_info"}
        )

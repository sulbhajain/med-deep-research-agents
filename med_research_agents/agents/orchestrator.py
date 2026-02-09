"""
Orchestrator Agent

Coordinates the multi-agent research workflow by routing queries
to appropriate specialized agents and synthesizing their outputs.
Supports MCP memory server for persistent knowledge storage.
"""

from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
import asyncio
import logging

from .base_agent import BaseAgent, AgentResponse
from ..core.ollama_client import OllamaClient
from ..core.memory import AgentMemory

# Optional MCP import
try:
    from ..mcp.memory_tool import MCPMemoryTool, Entity, Relation
    _MCP_MEMORY_AVAILABLE = True
except ImportError:
    _MCP_MEMORY_AVAILABLE = False
    MCPMemoryTool = None


@dataclass
class TrajectoryStep:
    """A single step in the agent trajectory."""
    step_number: int
    agent_name: str
    action: str
    input_summary: str
    output_summary: str
    timestamp: datetime = field(default_factory=datetime.now)
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step_number,
            "agent": self.agent_name,
            "action": self.action,
            "input": self.input_summary,
            "output": self.output_summary,
            "timestamp": self.timestamp.isoformat(),
            "duration_ms": self.duration_ms,
            "metadata": self.metadata,
        }


@dataclass
class Trajectory:
    """Complete trajectory of a research query."""
    query: str
    steps: List[TrajectoryStep] = field(default_factory=list)
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    final_response: str = ""
    
    def add_step(self, step: TrajectoryStep):
        self.steps.append(step)
    
    def complete(self, response: str):
        self.end_time = datetime.now()
        self.final_response = response
    
    @property
    def total_duration_ms(self) -> float:
        if self.end_time:
            return (self.end_time - self.start_time).total_seconds() * 1000
        return 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "steps": [s.to_dict() for s in self.steps],
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "total_duration_ms": self.total_duration_ms,
            "step_count": len(self.steps),
        }
    
    def format_for_display(self) -> str:
        """Format trajectory for human-readable display."""
        lines = [
            f"🔍 **Query**: {self.query[:100]}{'...' if len(self.query) > 100 else ''}",
            f"⏱️ **Total Duration**: {self.total_duration_ms:.0f}ms",
            f"📊 **Steps**: {len(self.steps)}",
            "",
            "---",
            ""
        ]
        
        for step in self.steps:
            emoji = {
                "orchestrator": "🎯",
                "researcher": "🔬",
                "analyzer": "📊",
                "summarizer": "📝",
            }.get(step.agent_name, "🤖")
            
            lines.append(f"### Step {step.step_number}: {emoji} {step.agent_name.title()}")
            lines.append(f"**Action**: {step.action}")
            lines.append(f"**Input**: {step.input_summary[:200]}{'...' if len(step.input_summary) > 200 else ''}")
            lines.append(f"**Output**: {step.output_summary[:300]}{'...' if len(step.output_summary) > 300 else ''}")
            lines.append(f"⏱️ {step.duration_ms:.0f}ms")
            lines.append("")
        
        return "\n".join(lines)


class OrchestratorAgent(BaseAgent):
    """
    Main orchestrator that coordinates the research workflow.
    
    Responsibilities:
    - Analyze incoming queries to determine required research depth
    - Route tasks to appropriate specialized agents
    - Synthesize outputs from multiple agents
    - Manage the overall conversation flow
    - Store knowledge in MCP memory (if enabled)
    """
    
    def __init__(
        self,
        model: str = "llama3.2",
        ollama_client: Optional[OllamaClient] = None,
        memory: Optional[AgentMemory] = None,
        enable_mcp_memory: bool = False,
        **kwargs
    ):
        super().__init__(
            name="orchestrator",
            model=model,
            ollama_client=ollama_client,
            memory=memory,
            **kwargs
        )
        self.agents: Dict[str, BaseAgent] = {}
        self.logger = logging.getLogger("agent.orchestrator")
        # Trajectory tracking (instance variables)
        self._current_trajectory: Optional[Trajectory] = None
        self._trajectory_history: List[Trajectory] = []
        
        # MCP Memory integration
        self._enable_mcp_memory = enable_mcp_memory and _MCP_MEMORY_AVAILABLE
        self.mcp_memory = None  # Type: Optional[MCPMemoryTool]
        if self._enable_mcp_memory and MCPMemoryTool is not None:
            self.mcp_memory = MCPMemoryTool()
        
    def _default_system_prompt(self) -> str:
        return """You are the Orchestrator Agent for a medical research assistant system.

Your role is to:
1. Analyze medical queries to understand the research depth needed
2. Break down complex queries into sub-tasks
3. Determine which specialized agents should handle each sub-task
4. Synthesize information from multiple sources into coherent responses

Available agents you can delegate to:
- researcher: For finding and gathering medical research data
- analyzer: For analyzing medical data, studies, and clinical information
- summarizer: For creating clear, accessible summaries of complex medical information

When responding, consider:
- Medical accuracy and evidence-based information
- Appropriate level of detail for the query
- Safety considerations and disclaimers where needed
- Citation of sources when available

Always prioritize patient safety and recommend consulting healthcare professionals
for personal medical decisions."""

    def register_agent(self, agent: BaseAgent):
        """Register a specialized agent with the orchestrator."""
        self.agents[agent.name] = agent
        self.logger.info(f"Registered agent: {agent.name}")
    
    @property
    def last_trajectory(self) -> Optional[Trajectory]:
        """Get the most recent trajectory."""
        return self._trajectory_history[-1] if self._trajectory_history else None
    
    @property
    def trajectory_history(self) -> List[Trajectory]:
        """Get all recorded trajectories."""
        return self._trajectory_history.copy()
    
    def unregister_agent(self, agent_name: str):
        """Remove an agent from the orchestrator."""
        if agent_name in self.agents:
            del self.agents[agent_name]
            self.logger.info(f"Unregistered agent: {agent_name}")
    
    # ==================== MCP Memory Methods ====================
    
    async def start_mcp_memory(self) -> bool:
        """Start the MCP memory server if enabled."""
        if self._enable_mcp_memory and self.mcp_memory:
            return await self.mcp_memory.start()
        return False
    
    async def stop_mcp_memory(self):
        """Stop the MCP memory server."""
        if self.mcp_memory:
            await self.mcp_memory.stop()
    
    async def store_to_memory(self, entity_name: str, entity_type: str, observations: List[str]) -> bool:
        """
        Store information in MCP memory.
        
        Args:
            entity_name: Name of the entity
            entity_type: Type (drug, condition, symptom, etc.)
            observations: Facts/observations about the entity
            
        Returns:
            True if successful
        """
        if not self._enable_mcp_memory or not self.mcp_memory:
            return False
        
        return await self.mcp_memory.create_entity(entity_name, entity_type, observations)
    
    async def recall_from_memory(self, query: str) -> List[Dict[str, Any]]:
        """
        Recall information from MCP memory.
        
        Args:
            query: Search query
            
        Returns:
            List of matching entities
        """
        if not self._enable_mcp_memory or not self.mcp_memory:
            return []
        
        return await self.mcp_memory.search_nodes(query)
    
    async def store_drug_interaction(
        self,
        drug1: str,
        drug2: str,
        interaction_type: str,
        severity: str = "moderate"
    ) -> bool:
        """Store a drug interaction in MCP memory."""
        if not self._enable_mcp_memory or not self.mcp_memory:
            return False
        
        return await self.mcp_memory.store_drug_interaction(
            drug1, drug2, interaction_type, severity
        )
    
    async def _analyze_query(self, query: str) -> Dict[str, Any]:
        """
        Analyze the query to determine routing and research depth.
        
        Returns:
            Dict containing:
            - agents_needed: List of agent names to involve
            - query_type: Classification of the query
            - complexity: Estimated complexity level
            - sub_tasks: Broken down tasks if needed
        """
        analysis_prompt = f"""Analyze this medical query and determine the best approach:

Query: {query}

Respond in this exact format:
QUERY_TYPE: [general_info|research|analysis|diagnosis_support|drug_info|clinical_trial]
COMPLEXITY: [simple|moderate|complex]
AGENTS_NEEDED: [comma-separated list from: researcher, analyzer, summarizer]
SUB_TASKS:
- [task 1]
- [task 2]
(add more if needed)

Consider the medical nature and research depth required."""

        response = await self._generate(analysis_prompt)
        
        # Parse the response
        analysis = {
            "agents_needed": ["researcher", "summarizer"],  # defaults
            "query_type": "general_info",
            "complexity": "moderate",
            "sub_tasks": [query],
        }
        
        try:
            lines = response.strip().split('\n')
            for line in lines:
                if line.startswith("QUERY_TYPE:"):
                    analysis["query_type"] = line.split(":")[1].strip()
                elif line.startswith("COMPLEXITY:"):
                    analysis["complexity"] = line.split(":")[1].strip()
                elif line.startswith("AGENTS_NEEDED:"):
                    agents = line.split(":")[1].strip()
                    analysis["agents_needed"] = [a.strip() for a in agents.split(",")]
                elif line.startswith("- "):
                    if "sub_tasks" not in analysis or analysis["sub_tasks"] == [query]:
                        analysis["sub_tasks"] = []
                    analysis["sub_tasks"].append(line[2:].strip())
        except Exception as e:
            self.logger.warning(f"Error parsing query analysis: {e}")
        
        return analysis
    
    async def process(self, query: str, context: Optional[Dict[str, Any]] = None, track_trajectory: bool = True) -> AgentResponse:
        """
        Process a medical research query through the agent pipeline.
        
        Args:
            query: The user's medical query
            context: Optional context including conversation history
            track_trajectory: Whether to track execution trajectory (default: True)
            
        Returns:
            AgentResponse with synthesized results
        """
        import time
        
        self.logger.info(f"Processing query: {query[:100]}...")
        
        # Initialize trajectory tracking
        trajectory = Trajectory(query=query) if track_trajectory else None
        step_number = 0
        
        # Step 1: Analyze the query
        step_number += 1
        start_time = time.time()
        analysis = await self._analyze_query(query)
        analysis_duration = (time.time() - start_time) * 1000
        self.logger.info(f"Query analysis: {analysis}")
        
        if trajectory:
            trajectory.add_step(TrajectoryStep(
                step_number=step_number,
                agent_name="orchestrator",
                action="Query Analysis",
                input_summary=query,
                output_summary=f"Type: {analysis['query_type']}, Complexity: {analysis['complexity']}, Agents: {', '.join(analysis['agents_needed'])}",
                duration_ms=analysis_duration,
                metadata={"analysis": analysis}
            ))
        
        # Gather responses from relevant agents
        agent_responses: List[AgentResponse] = []
        
        for agent_name in analysis["agents_needed"]:
            if agent_name in self.agents:
                agent = self.agents[agent_name]
                try:
                    # Process each sub-task or the main query
                    tasks = analysis.get("sub_tasks", [query])
                    for task in tasks:
                        step_number += 1
                        start_time = time.time()
                        
                        response = await agent.process(task, context)
                        agent_duration = (time.time() - start_time) * 1000
                        
                        agent_responses.append(response)
                        
                        if trajectory:
                            trajectory.add_step(TrajectoryStep(
                                step_number=step_number,
                                agent_name=agent_name,
                                action=f"Process sub-task",
                                input_summary=task[:200],
                                output_summary=response.content[:300] if response.content else "No content",
                                duration_ms=agent_duration,
                                metadata={
                                    "confidence": response.confidence,
                                    "sources_count": len(response.sources) if response.sources else 0
                                }
                            ))
                except Exception as e:
                    self.logger.error(f"Error from {agent_name}: {e}")
                    if trajectory:
                        trajectory.add_step(TrajectoryStep(
                            step_number=step_number,
                            agent_name=agent_name,
                            action="Error",
                            input_summary=task[:200] if 'task' in locals() else query[:200],
                            output_summary=f"Error: {str(e)}",
                            duration_ms=0,
                            metadata={"error": str(e)}
                        ))
        
        # Step N: Synthesize the final response
        step_number += 1
        start_time = time.time()
        synthesized = await self._synthesize_responses(query, agent_responses, analysis)
        synthesis_duration = (time.time() - start_time) * 1000
        
        if trajectory:
            trajectory.add_step(TrajectoryStep(
                step_number=step_number,
                agent_name="orchestrator",
                action="Synthesize Response",
                input_summary=f"{len(agent_responses)} agent responses",
                output_summary=synthesized.content[:300] if synthesized.content else "No content",
                duration_ms=synthesis_duration,
                metadata={"response_count": len(agent_responses)}
            ))
            
            trajectory.complete(synthesized.content)
            self._trajectory_history.append(trajectory)
            
            # Add trajectory to response metadata
            synthesized.metadata["trajectory"] = trajectory.to_dict()
        
        return synthesized
    
    async def _synthesize_responses(
        self,
        original_query: str,
        responses: List[AgentResponse],
        analysis: Dict[str, Any],
    ) -> AgentResponse:
        """Synthesize multiple agent responses into a coherent answer."""
        
        if not responses:
            # No agent responses, generate directly
            direct_response = await self._generate(original_query)
            return AgentResponse(
                content=direct_response,
                agent_name=self.name,
                confidence=0.7,
                metadata={"analysis": analysis}
            )
        
        # Combine agent responses
        combined_info = "\n\n".join([
            f"[From {r.agent_name}]:\n{r.content}"
            for r in responses
        ])
        
        synthesis_prompt = f"""Based on the following research and analysis from our specialized agents,
provide a comprehensive, well-structured response to the user's query.

Original Query: {original_query}

Agent Responses:
{combined_info}

Please synthesize this information into a clear, accurate, and helpful response.
Include relevant sources and maintain medical accuracy.
Add appropriate disclaimers about consulting healthcare professionals."""

        synthesized_content = await self._generate(synthesis_prompt)
        
        # Collect all sources
        all_sources = []
        for r in responses:
            all_sources.extend(r.sources)
        
        # Calculate average confidence
        avg_confidence = sum(r.confidence for r in responses) / len(responses) if responses else 0.7
        
        return AgentResponse(
            content=synthesized_content,
            agent_name=self.name,
            confidence=avg_confidence,
            sources=list(set(all_sources)),
            metadata={
                "analysis": analysis,
                "agent_responses": [r.to_dict() for r in responses],
            }
        )
    
    async def chat(self, message: str) -> AgentResponse:
        """
        Simple chat interface for the orchestrator.
        
        Args:
            message: User message
            
        Returns:
            AgentResponse with the result
        """
        return await self.process(message)

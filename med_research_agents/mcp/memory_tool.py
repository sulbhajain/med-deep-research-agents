"""
MCP Memory Tool

Wrapper for the MCP memory server that provides persistent knowledge graph
storage for medical research data.
"""

import logging
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime

from .client import MCPClient


@dataclass
class Entity:
    """Represents an entity in the knowledge graph."""
    name: str
    entity_type: str
    observations: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "entityType": self.entity_type,
            "observations": self.observations,
        }


@dataclass
class Relation:
    """Represents a relation between entities."""
    source: str  # Source entity name
    target: str  # Target entity name
    relation_type: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "from": self.source,
            "to": self.target,
            "relationType": self.relation_type,
        }


@dataclass
class KnowledgeGraph:
    """Represents a knowledge graph snapshot."""
    entities: List[Entity] = field(default_factory=list)
    relations: List[Relation] = field(default_factory=list)


class MCPMemoryTool:
    """
    Tool for persistent knowledge storage via MCP memory server.
    
    Provides a knowledge graph for storing:
    - Medical entities (drugs, conditions, symptoms, treatments)
    - Relations between entities (treats, causes, interacts_with)
    - Observations and facts about entities
    
    This enables long-term memory across sessions for the medical research agents.
    """
    
    def __init__(self):
        """Initialize the memory tool."""
        self.logger = logging.getLogger("mcp.memory")
        self._client: Optional[MCPClient] = None
        self._started = False
    
    async def start(self) -> bool:
        """Start the MCP memory server."""
        try:
            self._client = MCPClient(
                server_command=["npx", "-y", "@modelcontextprotocol/server-memory"],
                server_env={}
            )
            success = await self._client.start()
            self._started = success
            
            if success:
                self.logger.info("MCP Memory server started")
                self.logger.info(f"Available tools: {[t.name for t in self._client.tools]}")
            
            return success
        except Exception as e:
            self.logger.error(f"Failed to start memory server: {e}")
            return False
    
    async def stop(self):
        """Stop the MCP memory server."""
        if self._client:
            await self._client.stop()
            self._started = False
            self.logger.info("MCP Memory server stopped")
    
    async def _ensure_started(self):
        """Ensure the server is started."""
        if not self._started:
            await self.start()
    
    # ==================== Entity Operations ====================
    
    async def create_entities(self, entities: List[Entity]) -> bool:
        """
        Create multiple entities in the knowledge graph.
        
        Args:
            entities: List of entities to create
            
        Returns:
            True if successful
        """
        await self._ensure_started()
        
        if not self._client:
            return False
        
        try:
            await self._client.call_tool("create_entities", {
                "entities": [e.to_dict() for e in entities]
            })
            self.logger.info(f"Created {len(entities)} entities")
            return True
        except Exception as e:
            self.logger.error(f"Failed to create entities: {e}")
            return False
    
    async def create_entity(
        self,
        name: str,
        entity_type: str,
        observations: Optional[List[str]] = None
    ) -> bool:
        """
        Create a single entity.
        
        Args:
            name: Entity name
            entity_type: Type (e.g., "drug", "condition", "symptom")
            observations: Initial observations
            
        Returns:
            True if successful
        """
        entity = Entity(
            name=name,
            entity_type=entity_type,
            observations=observations or []
        )
        return await self.create_entities([entity])
    
    # ==================== Relation Operations ====================
    
    async def create_relations(self, relations: List[Relation]) -> bool:
        """
        Create relations between entities.
        
        Args:
            relations: List of relations to create
            
        Returns:
            True if successful
        """
        await self._ensure_started()
        
        if not self._client:
            return False
        
        try:
            await self._client.call_tool("create_relations", {
                "relations": [r.to_dict() for r in relations]
            })
            self.logger.info(f"Created {len(relations)} relations")
            return True
        except Exception as e:
            self.logger.error(f"Failed to create relations: {e}")
            return False
    
    async def create_relation(
        self,
        source: str,
        target: str,
        relation_type: str
    ) -> bool:
        """
        Create a single relation.
        
        Args:
            source: Source entity name
            target: Target entity name
            relation_type: Type of relation (e.g., "treats", "causes", "interacts_with")
            
        Returns:
            True if successful
        """
        relation = Relation(
            source=source,
            target=target,
            relation_type=relation_type
        )
        return await self.create_relations([relation])
    
    # ==================== Observation Operations ====================
    
    async def add_observations(
        self,
        entity_name: str,
        observations: List[str]
    ) -> bool:
        """
        Add observations to an entity.
        
        Args:
            entity_name: Name of the entity
            observations: List of observations to add
            
        Returns:
            True if successful
        """
        await self._ensure_started()
        
        if not self._client:
            return False
        
        try:
            await self._client.call_tool("add_observations", {
                "observations": [
                    {"entityName": entity_name, "contents": observations}
                ]
            })
            self.logger.info(f"Added {len(observations)} observations to {entity_name}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to add observations: {e}")
            return False
    
    # ==================== Query Operations ====================
    
    async def search_nodes(self, query: str) -> List[Dict[str, Any]]:
        """
        Search for nodes in the knowledge graph.
        
        Args:
            query: Search query
            
        Returns:
            List of matching nodes
        """
        await self._ensure_started()
        
        if not self._client:
            return []
        
        try:
            result = await self._client.call_tool("search_nodes", {
                "query": query
            })
            
            if isinstance(result, dict):
                content = result.get("content", [])
                if content and len(content) > 0:
                    import json
                    text = content[0].get("text", "[]")
                    return json.loads(text)
            return []
        except Exception as e:
            self.logger.error(f"Failed to search nodes: {e}")
            return []
    
    async def open_nodes(self, names: List[str]) -> List[Dict[str, Any]]:
        """
        Get detailed information about specific nodes.
        
        Args:
            names: List of entity names
            
        Returns:
            List of node details
        """
        await self._ensure_started()
        
        if not self._client:
            return []
        
        try:
            result = await self._client.call_tool("open_nodes", {
                "names": names
            })
            
            if isinstance(result, dict):
                content = result.get("content", [])
                if content and len(content) > 0:
                    import json
                    text = content[0].get("text", "[]")
                    return json.loads(text)
            return []
        except Exception as e:
            self.logger.error(f"Failed to open nodes: {e}")
            return []
    
    async def read_graph(self) -> KnowledgeGraph:
        """
        Read the entire knowledge graph.
        
        Returns:
            KnowledgeGraph with all entities and relations
        """
        await self._ensure_started()
        
        if not self._client:
            return KnowledgeGraph()
        
        try:
            result = await self._client.call_tool("read_graph", {})
            
            entities = []
            relations = []
            
            if isinstance(result, dict):
                content = result.get("content", [])
                if content and len(content) > 0:
                    import json
                    data = json.loads(content[0].get("text", "{}"))
                    
                    for e in data.get("entities", []):
                        entities.append(Entity(
                            name=e.get("name", ""),
                            entity_type=e.get("entityType", ""),
                            observations=e.get("observations", [])
                        ))
                    
                    for r in data.get("relations", []):
                        relations.append(Relation(
                            source=r.get("from", ""),
                            target=r.get("to", ""),
                            relation_type=r.get("relationType", "")
                        ))
            
            return KnowledgeGraph(entities=entities, relations=relations)
            
        except Exception as e:
            self.logger.error(f"Failed to read graph: {e}")
            return KnowledgeGraph()
    
    # ==================== Delete Operations ====================
    
    async def delete_entities(self, names: List[str]) -> bool:
        """
        Delete entities from the knowledge graph.
        
        Args:
            names: List of entity names to delete
            
        Returns:
            True if successful
        """
        await self._ensure_started()
        
        if not self._client:
            return False
        
        try:
            await self._client.call_tool("delete_entities", {
                "entityNames": names
            })
            self.logger.info(f"Deleted entities: {names}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to delete entities: {e}")
            return False
    
    async def delete_observations(
        self,
        entity_name: str,
        observations: List[str]
    ) -> bool:
        """
        Delete specific observations from an entity.
        
        Args:
            entity_name: Name of the entity
            observations: Observations to delete
            
        Returns:
            True if successful
        """
        await self._ensure_started()
        
        if not self._client:
            return False
        
        try:
            await self._client.call_tool("delete_observations", {
                "deletions": [
                    {"entityName": entity_name, "observations": observations}
                ]
            })
            return True
        except Exception as e:
            self.logger.error(f"Failed to delete observations: {e}")
            return False
    
    async def delete_relations(self, relations: List[Relation]) -> bool:
        """
        Delete relations from the knowledge graph.
        
        Args:
            relations: List of relations to delete
            
        Returns:
            True if successful
        """
        await self._ensure_started()
        
        if not self._client:
            return False
        
        try:
            await self._client.call_tool("delete_relations", {
                "relations": [r.to_dict() for r in relations]
            })
            return True
        except Exception as e:
            self.logger.error(f"Failed to delete relations: {e}")
            return False
    
    # ==================== Medical-Specific Helpers ====================
    
    async def store_drug(
        self,
        name: str,
        drug_class: Optional[str] = None,
        mechanism: Optional[str] = None,
        indications: Optional[List[str]] = None,
        side_effects: Optional[List[str]] = None,
    ) -> bool:
        """
        Store drug information in the knowledge graph.
        
        Args:
            name: Drug name
            drug_class: Drug class (e.g., "SSRI", "Beta-blocker")
            mechanism: Mechanism of action
            indications: List of indications
            side_effects: List of side effects
            
        Returns:
            True if successful
        """
        observations = []
        if drug_class:
            observations.append(f"Drug class: {drug_class}")
        if mechanism:
            observations.append(f"Mechanism: {mechanism}")
        if indications:
            observations.append(f"Indications: {', '.join(indications)}")
        if side_effects:
            observations.append(f"Side effects: {', '.join(side_effects)}")
        
        return await self.create_entity(
            name=name,
            entity_type="drug",
            observations=observations
        )
    
    async def store_condition(
        self,
        name: str,
        description: Optional[str] = None,
        symptoms: Optional[List[str]] = None,
        treatments: Optional[List[str]] = None,
    ) -> bool:
        """
        Store medical condition information.
        
        Args:
            name: Condition name
            description: Description of the condition
            symptoms: Common symptoms
            treatments: Common treatments
            
        Returns:
            True if successful
        """
        observations = []
        if description:
            observations.append(f"Description: {description}")
        if symptoms:
            observations.append(f"Symptoms: {', '.join(symptoms)}")
        if treatments:
            observations.append(f"Treatments: {', '.join(treatments)}")
        
        return await self.create_entity(
            name=name,
            entity_type="condition",
            observations=observations
        )
    
    async def store_drug_interaction(
        self,
        drug1: str,
        drug2: str,
        interaction_type: str,
        severity: str = "moderate",
        description: Optional[str] = None,
    ) -> bool:
        """
        Store a drug interaction.
        
        Args:
            drug1: First drug
            drug2: Second drug
            interaction_type: Type of interaction
            severity: Severity level
            description: Description of the interaction
            
        Returns:
            True if successful
        """
        # Create relation
        success = await self.create_relation(
            source=drug1,
            target=drug2,
            relation_type=f"interacts_with_{severity}"
        )
        
        # Add observation about the interaction
        if success and description:
            await self.add_observations(
                drug1,
                [f"Interaction with {drug2}: {description}"]
            )
        
        return success
    
    async def find_treatments_for_condition(self, condition: str) -> List[str]:
        """
        Find treatments for a condition.
        
        Args:
            condition: Condition name
            
        Returns:
            List of treatment names
        """
        results = await self.search_nodes(condition)
        treatments = []
        
        for node in results:
            # Look for "treats" relations
            if node.get("entityType") == "drug":
                treatments.append(node.get("name", ""))
        
        return treatments
    
    async def find_drug_interactions(self, drug: str) -> List[Dict[str, str]]:
        """
        Find interactions for a drug.
        
        Args:
            drug: Drug name
            
        Returns:
            List of interactions with details
        """
        nodes = await self.open_nodes([drug])
        interactions = []
        
        for node in nodes:
            for obs in node.get("observations", []):
                if "Interaction with" in obs:
                    interactions.append({"observation": obs})
        
        return interactions
    
    async def __aenter__(self):
        await self.start()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.stop()

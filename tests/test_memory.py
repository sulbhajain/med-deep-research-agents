"""
Tests for agent memory.
"""

import pytest
from med_research_agents.core.memory import AgentMemory, MemoryItem


class TestAgentMemory:
    """Tests for AgentMemory class."""
    
    @pytest.fixture
    def memory(self):
        """Create a memory instance for testing."""
        return AgentMemory(short_term_limit=10, long_term_limit=50)
    
    def test_add_message(self, memory):
        """Test adding a message to memory."""
        item = memory.add_message("user", "Hello")
        assert item.content == "Hello"
        assert item.role == "user"
        assert len(list(memory.short_term)) == 1
    
    def test_high_importance_promoted_to_long_term(self, memory):
        """Test that high importance items go to long-term memory."""
        memory.add_message("user", "Important info", importance=0.9)
        assert len(memory.long_term) == 1
    
    def test_get_recent_messages(self, memory):
        """Test getting recent messages."""
        memory.add_message("user", "Message 1")
        memory.add_message("assistant", "Response 1")
        memory.add_message("user", "Message 2")
        
        recent = memory.get_recent_messages(limit=2)
        assert len(recent) == 2
        assert recent[0]["content"] == "Response 1"
        assert recent[1]["content"] == "Message 2"
    
    def test_store_and_get_fact(self, memory):
        """Test storing and retrieving facts."""
        memory.store_fact("patient_age", 45, "demographics")
        assert memory.get_fact("patient_age") == 45
    
    def test_get_facts_by_category(self, memory):
        """Test getting facts by category."""
        memory.store_fact("patient_age", 45, "demographics")
        memory.store_fact("patient_weight", 70, "demographics")
        memory.store_fact("condition", "diabetes", "diagnosis")
        
        demographics = memory.get_facts_by_category("demographics")
        assert len(demographics) == 2
        assert "patient_age" in demographics
    
    def test_track_entity(self, memory):
        """Test entity tracking."""
        memory.track_entity(
            "metformin",
            "drug",
            {"dosage": "500mg", "frequency": "twice daily"}
        )
        
        entity = memory.get_entity("metformin")
        assert entity is not None
        assert entity["type"] == "drug"
        assert entity["properties"]["dosage"] == "500mg"
    
    def test_get_entities_by_type(self, memory):
        """Test getting entities by type."""
        memory.track_entity("metformin", "drug", {"dosage": "500mg"})
        memory.track_entity("lisinopril", "drug", {"dosage": "10mg"})
        memory.track_entity("diabetes", "condition", {})
        
        drugs = memory.get_entities_by_type("drug")
        assert len(drugs) == 2
    
    def test_clear_memory(self, memory):
        """Test clearing all memory."""
        memory.add_message("user", "Hello")
        memory.store_fact("key", "value")
        memory.track_entity("entity", "type", {})
        
        memory.clear()
        
        assert len(list(memory.short_term)) == 0
        assert len(memory.long_term) == 0
        assert len(memory.facts) == 0
        assert len(memory.entities) == 0
    
    def test_memory_summarize(self, memory):
        """Test memory summary."""
        memory.add_message("user", "Hello")
        memory.add_message("assistant", "Hi", importance=0.8)
        memory.store_fact("key", "value")
        memory.track_entity("entity", "drug", {})
        
        summary = memory.summarize()
        
        assert summary["short_term_count"] == 2
        assert summary["long_term_count"] == 1
        assert summary["facts_count"] == 1
        assert summary["entities_count"] == 1
    
    def test_export_import(self, memory):
        """Test export and import functionality."""
        memory.add_message("user", "Hello")
        memory.store_fact("key", "value")
        
        exported = memory.export()
        
        new_memory = AgentMemory()
        new_memory.import_from_json(exported)
        
        assert len(list(new_memory.short_term)) == 1
        assert new_memory.get_fact("key") == "value"


class TestMemoryItem:
    """Tests for MemoryItem class."""
    
    def test_to_dict(self):
        """Test converting memory item to dict."""
        item = MemoryItem(content="Hello", role="user", importance=0.8)
        data = item.to_dict()
        
        assert data["content"] == "Hello"
        assert data["role"] == "user"
        assert data["importance"] == 0.8
    
    def test_to_message_format(self):
        """Test converting to LLM message format."""
        item = MemoryItem(content="Hello", role="user")
        message = item.to_message_format()
        
        assert message == {"role": "user", "content": "Hello"}

"""
MCP Integration Example

Demonstrates how to use the MCP fetch and memory servers with the
medical research agents.

Requirements:
- Node.js and npx installed (for MCP servers)
- Run: npx -y @modelcontextprotocol/server-fetch
- Run: npx -y @modelcontextprotocol/server-memory
"""

import asyncio
import logging
from med_research_agents import (
    OrchestratorAgent,
    ResearcherAgent,
    AnalyzerAgent,
    SummarizerAgent,
)
from med_research_agents.mcp import MCPFetchTool, MCPMemoryTool

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def demo_fetch_tool():
    """Demonstrate the MCP fetch tool for medical data retrieval."""
    print("\n" + "="*60)
    print("🔍 MCP Fetch Tool Demo")
    print("="*60 + "\n")
    
    async with MCPFetchTool() as fetch:
        # Fetch drug information from OpenFDA
        print("Fetching drug info for 'metformin'...")
        result = await fetch.fetch_drug_info("metformin")
        
        if result.is_success:
            print(f"✅ Successfully fetched drug information")
            print(f"Content preview: {result.content[:500]}...")
        else:
            print(f"❌ Fetch failed: {result.error}")
        
        print("\n" + "-"*40 + "\n")
        
        # Search clinical trials
        print("Searching ClinicalTrials.gov for 'diabetes'...")
        result = await fetch.fetch_clinical_trials("diabetes", max_results=3)
        
        if result.is_success:
            print(f"✅ Successfully fetched clinical trials")
            print(f"Content preview: {result.content[:500]}...")
        else:
            print(f"❌ Fetch failed: {result.error}")


async def demo_memory_tool():
    """Demonstrate the MCP memory tool for knowledge storage."""
    print("\n" + "="*60)
    print("🧠 MCP Memory Tool Demo")
    print("="*60 + "\n")
    
    async with MCPMemoryTool() as memory:
        # Store drug information
        print("Storing drug: Metformin...")
        await memory.store_drug(
            name="Metformin",
            drug_class="Biguanide",
            mechanism="Decreases hepatic glucose production, improves insulin sensitivity",
            indications=["Type 2 Diabetes", "PCOS", "Prediabetes"],
            side_effects=["Nausea", "Diarrhea", "Lactic acidosis (rare)"]
        )
        print("✅ Metformin stored")
        
        # Store another drug
        print("Storing drug: Lisinopril...")
        await memory.store_drug(
            name="Lisinopril",
            drug_class="ACE Inhibitor",
            mechanism="Inhibits angiotensin-converting enzyme",
            indications=["Hypertension", "Heart failure", "Diabetic nephropathy"],
            side_effects=["Dry cough", "Hyperkalemia", "Angioedema"]
        )
        print("✅ Lisinopril stored")
        
        # Store a condition
        print("Storing condition: Type 2 Diabetes...")
        await memory.store_condition(
            name="Type 2 Diabetes",
            description="Chronic metabolic disease characterized by insulin resistance",
            symptoms=["Polyuria", "Polydipsia", "Weight loss", "Fatigue"],
            treatments=["Metformin", "Lifestyle modifications", "Insulin"]
        )
        print("✅ Type 2 Diabetes stored")
        
        # Create a relation
        print("Creating relation: Metformin treats Type 2 Diabetes...")
        await memory.create_relation(
            source="Metformin",
            target="Type 2 Diabetes",
            relation_type="treats"
        )
        print("✅ Relation created")
        
        # Store a drug interaction
        print("Storing drug interaction: Metformin + Contrast dye...")
        await memory.store_drug_interaction(
            drug1="Metformin",
            drug2="Iodinated contrast",
            interaction_type="Increased risk of lactic acidosis",
            severity="major"
        )
        print("✅ Drug interaction stored")
        
        print("\n" + "-"*40 + "\n")
        
        # Search the knowledge graph
        print("Searching for 'diabetes'...")
        results = await memory.search_nodes("diabetes")
        print(f"Found {len(results)} results:")
        for r in results:
            print(f"  - {r}")
        
        print("\n" + "-"*40 + "\n")
        
        # Read the full graph
        print("Reading full knowledge graph...")
        graph = await memory.read_graph()
        print(f"Entities: {len(graph.entities)}")
        for e in graph.entities:
            print(f"  - {e.name} ({e.entity_type})")
        print(f"Relations: {len(graph.relations)}")
        for r in graph.relations:
            print(f"  - {r.source} --[{r.relation_type}]--> {r.target}")


async def demo_integrated_agents():
    """Demonstrate agents with MCP integration."""
    print("\n" + "="*60)
    print("🤖 Integrated Agents with MCP Demo")
    print("="*60 + "\n")
    
    # Create orchestrator with MCP memory enabled
    orchestrator = OrchestratorAgent(
        model="llama3.2",
        enable_mcp_memory=True
    )
    
    # Create researcher with MCP fetch enabled
    researcher = ResearcherAgent(
        model="llama3.2",
        enable_mcp_fetch=True
    )
    
    orchestrator.register_agent(researcher)
    orchestrator.register_agent(AnalyzerAgent(model="llama3.2"))
    orchestrator.register_agent(SummarizerAgent(model="llama3.2"))
    
    # Start MCP memory
    print("Starting MCP memory server...")
    await orchestrator.start_mcp_memory()
    
    # Process a query
    print("\nProcessing query: 'What are the treatment options for type 2 diabetes?'")
    response = await orchestrator.chat("What are the treatment options for type 2 diabetes?")
    
    print("\n📝 Response:")
    print("-" * 40)
    print(response.content[:1000] if response.content else "No response")
    print("-" * 40)
    
    # Store key findings in memory
    print("\nStoring findings in MCP memory...")
    await orchestrator.store_to_memory(
        entity_name="T2D_Treatment_Query",
        entity_type="research_query",
        observations=[
            f"Query processed on {asyncio.get_event_loop().time()}",
            "Topic: Type 2 Diabetes treatment options",
            "Status: Completed"
        ]
    )
    
    # Recall from memory
    print("\nRecalling from memory...")
    memories = await orchestrator.recall_from_memory("diabetes treatment")
    print(f"Found {len(memories)} relevant memories")
    
    # Cleanup
    await orchestrator.stop_mcp_memory()
    await orchestrator.close()
    
    print("\n✅ Demo complete!")


async def main():
    """Run all demos."""
    print("╔════════════════════════════════════════════════════════════╗")
    print("║      MCP Integration for Medical Research Agents          ║")
    print("╚════════════════════════════════════════════════════════════╝")
    
    # Check if Node.js/npx is available
    import shutil
    if not shutil.which("npx"):
        print("\n⚠️  Warning: npx not found. Please install Node.js to use MCP servers.")
        print("   Install from: https://nodejs.org/")
        return
    
    print("\nThis demo requires MCP servers. They will be started automatically.")
    print("Make sure you have internet access for the fetch operations.\n")
    
    # Run demos
    try:
        # Demo 1: Fetch tool
        await demo_fetch_tool()
        
        # Demo 2: Memory tool
        await demo_memory_tool()
        
        # Demo 3: Integrated agents
        await demo_integrated_agents()
        
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(main())

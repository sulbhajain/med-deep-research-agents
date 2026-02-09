"""
Vector Memory Example

Demonstrates long-term memory storage and retrieval using ChromaDB.
"""

import asyncio
from pathlib import Path

# Add parent to path for imports when running as script
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from med_research_agents import AgentMemory, OrchestratorAgent
from med_research_agents.core import MedicalKnowledgeStore


def basic_vector_store_example():
    """Demonstrate basic vector store operations."""
    print("=" * 60)
    print("Basic Vector Store Example")
    print("=" * 60)
    
    # Initialize the knowledge store (in-memory for this example)
    store = MedicalKnowledgeStore(
        persist_directory=None,  # Use None for in-memory (no persistence)
        use_ollama_embeddings=False,  # Use sentence-transformers
    )
    
    # Add some research articles
    print("\n📚 Adding research articles...")
    
    store.add_research(
        content="""
        Metformin is a first-line medication for the treatment of type 2 diabetes.
        Studies show it reduces HbA1c by 1.0-1.5% and has beneficial effects on weight.
        It works by decreasing hepatic glucose production and improving insulin sensitivity.
        Common side effects include gastrointestinal issues like nausea and diarrhea.
        """,
        title="Metformin in Type 2 Diabetes Treatment",
        source="Journal of Clinical Endocrinology",
        authors=["Smith J", "Johnson M"],
        year=2023
    )
    
    store.add_research(
        content="""
        GLP-1 receptor agonists like semaglutide show significant efficacy in weight loss
        and glycemic control. SUSTAIN trials demonstrated HbA1c reductions of 1.5-1.8%
        and weight loss of 4-6 kg over 30 weeks. Cardiovascular benefits were also observed.
        """,
        title="GLP-1 Agonists: A Review of Clinical Efficacy",
        source="Diabetes Care",
        authors=["Williams A", "Brown K"],
        year=2024
    )
    
    # Add drug information
    print("💊 Adding drug information...")
    
    store.add_drug_info(
        content="""
        Lisinopril is an ACE inhibitor used primarily for hypertension and heart failure.
        It works by blocking the conversion of angiotensin I to angiotensin II.
        Common side effects include dry cough, dizziness, and hyperkalemia.
        Contraindicated in pregnancy and angioedema history.
        """,
        drug_name="Lisinopril",
        drug_class="ACE Inhibitor",
        indications=["Hypertension", "Heart Failure", "Diabetic Nephropathy"]
    )
    
    store.add_drug_info(
        content="""
        Atorvastatin is a statin medication that reduces LDL cholesterol by inhibiting
        HMG-CoA reductase. It reduces cardiovascular events by 25-35% in high-risk patients.
        Side effects include muscle pain, liver enzyme elevation, and rarely rhabdomyolysis.
        """,
        drug_name="Atorvastatin",
        drug_class="Statin",
        indications=["Hyperlipidemia", "Cardiovascular Risk Reduction"]
    )
    
    # Add condition information
    print("🏥 Adding condition information...")
    
    store.add_condition_info(
        content="""
        Type 2 Diabetes Mellitus is characterized by insulin resistance and relative insulin
        deficiency. Diagnostic criteria include fasting glucose ≥126 mg/dL, HbA1c ≥6.5%,
        or 2-hour glucose ≥200 mg/dL during OGTT. Complications include retinopathy,
        nephropathy, neuropathy, and increased cardiovascular risk.
        """,
        condition_name="Type 2 Diabetes",
        category="Endocrine",
        icd10_code="E11"
    )
    
    store.add_condition_info(
        content="""
        Essential Hypertension is persistently elevated blood pressure (≥130/80 mmHg).
        It's a major risk factor for stroke, heart disease, and kidney disease.
        Treatment includes lifestyle modifications and antihypertensive medications.
        Target BP varies by patient risk factors and comorbidities.
        """,
        condition_name="Hypertension",
        category="Cardiovascular",
        icd10_code="I10"
    )
    
    print(f"\n📊 Total documents stored: {store.count()}")
    
    # Perform semantic searches
    print("\n" + "=" * 60)
    print("Semantic Search Examples")
    print("=" * 60)
    
    queries = [
        "diabetes medication side effects",
        "blood pressure treatment options",
        "weight loss drugs",
    ]
    
    for query in queries:
        print(f"\n🔍 Query: '{query}'")
        print("-" * 40)
        
        results = store.search(query, n_results=2)
        
        for i, result in enumerate(results, 1):
            doc_type = result.get("type", "unknown")
            content = result.get("content", "")[:150] + "..."
            print(f"  {i}. [{doc_type}] {content}")
    
    # Get related knowledge grouped by type
    print("\n" + "=" * 60)
    print("Related Knowledge Retrieval")
    print("=" * 60)
    
    query = "managing diabetes and hypertension together"
    print(f"\n🔍 Query: '{query}'")
    
    related = store.get_related_knowledge(query, n_results=6)
    
    for doc_type, docs in related.items():
        if docs:
            print(f"\n📂 {doc_type.upper()} ({len(docs)} results):")
            for doc in docs:
                if doc_type == "research":
                    print(f"   - {doc.get('title', 'Unknown')}")
                elif doc_type == "drugs":
                    print(f"   - {doc.get('drug_name', 'Unknown')}")
                elif doc_type == "conditions":
                    print(f"   - {doc.get('condition_name', 'Unknown')}")


def memory_with_vector_store_example():
    """Demonstrate AgentMemory with vector store integration."""
    print("\n" + "=" * 60)
    print("Agent Memory with Vector Store")
    print("=" * 60)
    
    # Create memory with vector store enabled
    memory = AgentMemory(
        short_term_limit=20,
        enable_vector_store=True,
        vector_store_path=None,  # In-memory for demo
    )
    
    # Simulate a conversation
    print("\n💬 Simulating conversation...")
    
    memory.add_message(
        role="user",
        content="What medications are commonly used for type 2 diabetes?",
        importance=0.8,
        metadata={"topic": "diabetes treatment"}
    )
    
    memory.add_message(
        role="assistant",
        content="Common medications for type 2 diabetes include metformin (first-line), "
                "GLP-1 agonists like semaglutide, SGLT2 inhibitors, and sulfonylureas. "
                "The choice depends on individual patient factors.",
        importance=0.9,
        metadata={"topic": "diabetes treatment"}
    )
    
    memory.add_message(
        role="user",
        content="What are the side effects of metformin?",
        importance=0.7,
        metadata={"topic": "metformin side effects"}
    )
    
    memory.add_message(
        role="assistant",
        content="Metformin's common side effects include gastrointestinal issues such as "
                "nausea, diarrhea, and abdominal discomfort. These often improve over time. "
                "Rare but serious side effects include lactic acidosis and vitamin B12 deficiency.",
        importance=0.9,
        metadata={"topic": "metformin side effects"}
    )
    
    # Store some research in long-term memory
    print("\n📚 Storing research in long-term memory...")
    
    memory.store_research(
        content="Recent studies show that combining metformin with GLP-1 agonists "
                "provides superior glycemic control compared to either agent alone.",
        title="Combination Therapy in T2DM",
        source="Diabetes Journal 2024"
    )
    
    memory.store_drug_info(
        content="Jardiance (empagliflozin) is an SGLT2 inhibitor shown to reduce "
                "cardiovascular events in diabetic patients.",
        drug_name="Empagliflozin"
    )
    
    # Get memory summary
    print("\n📊 Memory Summary:")
    summary = memory.summarize()
    for key, value in summary.items():
        print(f"   {key}: {value}")
    
    # Search memory semantically
    print("\n🔍 Searching memory for 'diabetes medication combinations'...")
    
    results = memory.search_memory("diabetes medication combinations", n_results=3)
    
    for i, result in enumerate(results, 1):
        content = result.get("content", "")[:100] + "..."
        print(f"   {i}. {content}")


async def full_agent_example():
    """Demonstrate full agent usage with long-term memory."""
    print("\n" + "=" * 60)
    print("Full Agent with Long-Term Memory (requires Ollama)")
    print("=" * 60)
    
    try:
        # Create memory with persistent vector store
        memory = AgentMemory(
            enable_vector_store=True,
            vector_store_path="./demo_medical_db",
        )
        
        # Pre-populate with some knowledge
        if memory.has_vector_store:
            print("\n📚 Pre-populating knowledge base...")
            
            memory.store_research(
                content="The EMPA-REG OUTCOME trial demonstrated that empagliflozin "
                        "significantly reduced cardiovascular death by 38% in patients "
                        "with type 2 diabetes and established cardiovascular disease.",
                title="EMPA-REG OUTCOME Trial Results",
                source="New England Journal of Medicine"
            )
            
            memory.store_drug_info(
                content="Ozempic (semaglutide) is a once-weekly GLP-1 receptor agonist "
                        "that provides significant HbA1c reduction and weight loss benefits.",
                drug_name="Semaglutide"
            )
        
        # Initialize orchestrator with memory
        orchestrator = OrchestratorAgent(
            model="llama3.2",
            memory=memory
        )
        
        print("\n💬 Starting conversation (type 'quit' to exit)...")
        
        while True:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ["quit", "exit", "q"]:
                break
            
            if not user_input:
                continue
            
            response = await orchestrator.chat(user_input)
            print(f"\nAssistant: {response.content}")
            
            # Show memory stats
            summary = memory.summarize()
            print(f"\n[Memory: {summary['short_term_count']} short-term, "
                  f"{summary.get('vector_store_documents', 0)} in vector store]")
    
    except Exception as e:
        print(f"\n⚠️  Error: {e}")
        print("Make sure Ollama is running with 'ollama serve'")


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("Med Research Agents - Vector Memory Examples")
    print("=" * 60)
    
    # Check if vector store is available
    try:
        from med_research_agents.core import VectorStore
        print("\n✅ ChromaDB vector store is available")
    except ImportError:
        print("\n⚠️  ChromaDB not installed. Install with:")
        print("   pip install chromadb sentence-transformers")
        return
    
    # Run basic examples
    basic_vector_store_example()
    memory_with_vector_store_example()
    
    # Ask about running the full agent example
    print("\n" + "=" * 60)
    print("Would you like to run the interactive agent example?")
    print("This requires Ollama to be running.")
    
    response = input("Run agent example? (y/n): ").strip().lower()
    
    if response == "y":
        asyncio.run(full_agent_example())
    
    print("\n✅ Examples complete!")


if __name__ == "__main__":
    main()

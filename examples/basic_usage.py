"""
Example: Basic Usage of Medical Research Agents

This example demonstrates how to use the medical research agents
with Ollama for local LLM inference.
"""

import asyncio
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


async def basic_chat_example():
    """Basic chat example with the orchestrator."""
    from med_research_agents import OrchestratorAgent, ResearcherAgent, SummarizerAgent, AnalyzerAgent
    
    print("=" * 60)
    print("Medical Research Agents - Basic Chat Example")
    print("=" * 60)
    
    # Initialize the orchestrator
    orchestrator = OrchestratorAgent(model="llama3.2")
    
    # Register specialized agents
    orchestrator.register_agent(ResearcherAgent(model="llama3.2"))
    orchestrator.register_agent(AnalyzerAgent(model="llama3.2"))
    orchestrator.register_agent(SummarizerAgent(model="llama3.2"))
    
    # Example queries
    queries = [
        "What are the main treatment options for type 2 diabetes?",
        "Explain the mechanism of action of metformin.",
        "What lifestyle changes can help manage hypertension?",
    ]
    
    for query in queries:
        print(f"\n📝 Query: {query}")
        print("-" * 40)
        
        try:
            response = await orchestrator.chat(query)
            print(f"🤖 Response:\n{response}")
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print()


async def researcher_example():
    """Example using the researcher agent directly."""
    from med_research_agents import ResearcherAgent
    
    print("=" * 60)
    print("Medical Research Agents - Researcher Example")
    print("=" * 60)
    
    researcher = ResearcherAgent(model="llama3.2")
    
    # Search for drug information
    print("\n📊 Drug Information Search")
    print("-" * 40)
    
    response = await researcher.search_drugs("metformin")
    print(response.content)
    print(f"\nConfidence: {response.confidence}")
    print(f"Sources: {response.sources}")
    
    # Search for condition information
    print("\n📊 Condition Information Search")
    print("-" * 40)
    
    response = await researcher.search_condition("hypertension")
    print(response.content)


async def analyzer_example():
    """Example using the analyzer agent."""
    from med_research_agents import AnalyzerAgent
    
    print("=" * 60)
    print("Medical Research Agents - Analyzer Example")
    print("=" * 60)
    
    analyzer = AnalyzerAgent(model="llama3.2")
    
    # Drug interaction analysis
    print("\n💊 Drug Interaction Analysis")
    print("-" * 40)
    
    drugs = ["metformin", "lisinopril", "aspirin"]
    patient_context = {
        "age": 65,
        "conditions": ["type 2 diabetes", "hypertension"],
        "renal_function": "mild impairment"
    }
    
    response = await analyzer.analyze_drug_interactions(
        drugs=drugs,
        patient_context=patient_context
    )
    print(response.content)
    
    # Treatment comparison
    print("\n⚖️ Treatment Comparison")
    print("-" * 40)
    
    response = await analyzer.compare_treatments(
        condition="type 2 diabetes",
        treatments=["metformin", "sulfonylureas", "SGLT2 inhibitors"]
    )
    print(response.content)


async def summarizer_example():
    """Example using the summarizer agent."""
    from med_research_agents import SummarizerAgent
    from med_research_agents.agents.summarizer import AudienceLevel
    
    print("=" * 60)
    print("Medical Research Agents - Summarizer Example")
    print("=" * 60)
    
    summarizer = SummarizerAgent(model="llama3.2")
    
    # Create a patient handout
    print("\n📄 Patient Education Handout")
    print("-" * 40)
    
    response = await summarizer.create_patient_handout("Type 2 Diabetes")
    print(response.content)
    
    # Simplify medical text
    print("\n📝 Simplify Medical Text")
    print("-" * 40)
    
    complex_text = """
    Metformin hydrochloride is a biguanide antihyperglycemic agent that 
    decreases hepatic glucose production, decreases intestinal absorption 
    of glucose, and improves insulin sensitivity by increasing peripheral 
    glucose uptake and utilization. The primary mechanism involves 
    activation of AMP-activated protein kinase (AMPK).
    """
    
    response = await summarizer.simplify_medical_text(complex_text)
    print(response.content)


async def conversation_example():
    """Example of managing a conversation."""
    from med_research_agents import OrchestratorAgent, ResearcherAgent, ConversationManager
    
    print("=" * 60)
    print("Medical Research Agents - Conversation Example")
    print("=" * 60)
    
    # Create conversation manager
    conv_manager = ConversationManager()
    conversation = conv_manager.create_conversation(title="Diabetes Discussion")
    
    orchestrator = OrchestratorAgent(model="llama3.2")
    orchestrator.register_agent(ResearcherAgent(model="llama3.2"))
    
    # Simulate a conversation
    messages = [
        "What is type 2 diabetes?",
        "What are the main medications used to treat it?",
        "Can you explain how metformin works?",
    ]
    
    for message in messages:
        print(f"\n👤 User: {message}")
        
        # Add to conversation history
        conv_manager.add_user_message(message)
        
        # Get response
        response = await orchestrator.chat(message)
        
        # Add response to history
        conv_manager.add_assistant_message(response)
        
        print(f"🤖 Assistant: {response}")
    
    # Show conversation summary
    print("\n📊 Conversation Summary")
    print("-" * 40)
    summary = conv_manager.get_summary()
    for key, value in summary.items():
        print(f"  {key}: {value}")


async def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("Medical Research Agents - Examples")
    print("Make sure Ollama is running with llama3.2 model")
    print("=" * 60 + "\n")
    
    # Check if Ollama is available
    from med_research_agents.core.ollama_client import OllamaClient
    
    client = OllamaClient()
    if not await client.is_available():
        print("❌ Ollama is not available. Please make sure it's running:")
        print("   1. Install Ollama: brew install ollama")
        print("   2. Start Ollama: ollama serve")
        print("   3. Pull a model: ollama pull llama3.2")
        await client.close()
        return
    
    await client.close()
    print("✅ Ollama is available\n")
    
    # Run examples
    try:
        await basic_chat_example()
    except Exception as e:
        print(f"Basic chat example failed: {e}")
    
    # Uncomment to run other examples:
    # await researcher_example()
    # await analyzer_example()
    # await summarizer_example()
    # await conversation_example()


if __name__ == "__main__":
    asyncio.run(main())

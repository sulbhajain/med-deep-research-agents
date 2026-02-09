"""
Example: Interactive Medical Research CLI

A simple interactive command-line interface for the medical research agents.
"""

import asyncio
import sys

async def interactive_chat():
    """Run an interactive chat session."""
    from med_research_agents import OrchestratorAgent, ResearcherAgent, AnalyzerAgent, SummarizerAgent
    from med_research_agents.core.ollama_client import OllamaClient
    from med_research_agents.utils.validators import InputValidator
    
    print("=" * 60)
    print("  Medical Research Assistant")
    print("  Powered by Ollama & Multi-Agent Architecture")
    print("=" * 60)
    print()
    
    # Check Ollama availability
    print("Checking Ollama connection...")
    client = OllamaClient()
    
    if not await client.is_available():
        print("\n❌ Cannot connect to Ollama. Please ensure it's running:")
        print("   ollama serve")
        print("\nAnd that you have a model installed:")
        print("   ollama pull llama3.2")
        await client.close()
        return
    
    # List available models
    try:
        models = await client.list_models()
        if models:
            print(f"✅ Ollama connected. Available models:")
            for model in models[:5]:  # Show first 5
                print(f"   - {model.get('name', 'unknown')}")
        else:
            print("⚠️ No models found. Please pull a model:")
            print("   ollama pull llama3.2")
            await client.close()
            return
    except Exception as e:
        print(f"Warning: Could not list models: {e}")
    
    await client.close()
    
    # Initialize agents
    print("\nInitializing agents...")
    model = "llama3.2"  # Change this to your preferred model
    
    orchestrator = OrchestratorAgent(model=model)
    orchestrator.register_agent(ResearcherAgent(model=model))
    orchestrator.register_agent(AnalyzerAgent(model=model))
    orchestrator.register_agent(SummarizerAgent(model=model))
    
    print("✅ Agents ready!")
    print()
    print("-" * 60)
    print("Commands:")
    print("  /help     - Show this help message")
    print("  /clear    - Clear conversation history")
    print("  /quit     - Exit the program")
    print("-" * 60)
    print()
    print("Ask any medical research question. Remember: This is for")
    print("educational purposes only, not medical advice.")
    print()
    
    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() == "/quit":
                print("\nGoodbye! Stay healthy! 👋")
                break
            
            if user_input.lower() == "/help":
                print("\nCommands:")
                print("  /help     - Show this help message")
                print("  /clear    - Clear conversation history")
                print("  /quit     - Exit the program")
                print("\nExample questions:")
                print("  - What are the symptoms of type 2 diabetes?")
                print("  - Explain how ACE inhibitors work")
                print("  - Compare statins vs lifestyle changes for cholesterol")
                print()
                continue
            
            if user_input.lower() == "/clear":
                orchestrator.reset_memory()
                print("✓ Conversation cleared\n")
                continue
            
            # Validate input
            validation = InputValidator.validate_query(user_input)
            
            if not validation.is_valid:
                for error in validation.errors:
                    print(f"⚠️ {error}")
                continue
            
            # Show warnings if any
            for warning in validation.warnings:
                print(f"⚠️ {warning}")
            
            # Process the query
            print("\n🔍 Researching...\n")
            
            try:
                response = await orchestrator.chat(validation.sanitized_value)
                print(f"Assistant: {response}\n")
            except Exception as e:
                print(f"❌ Error processing query: {e}\n")
                
        except KeyboardInterrupt:
            print("\n\nGoodbye! Stay healthy! 👋")
            break
        except EOFError:
            print("\n\nGoodbye! Stay healthy! 👋")
            break


def main():
    """Entry point for the CLI."""
    asyncio.run(interactive_chat())


if __name__ == "__main__":
    main()

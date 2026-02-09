"""
CLI Entry Point

Command-line interface for the medical research agents.
"""

import argparse
import asyncio
import sys


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Medical Research Agents CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  med-agents chat                    Start interactive chat
  med-agents query "What is diabetes?"   One-shot query
  med-agents check-ollama            Check Ollama connection
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Chat command
    chat_parser = subparsers.add_parser("chat", help="Start interactive chat")
    chat_parser.add_argument(
        "--model", "-m",
        default="llama3.2",
        help="Ollama model to use (default: llama3.2)"
    )
    
    # Query command
    query_parser = subparsers.add_parser("query", help="Run a single query")
    query_parser.add_argument("question", help="The medical question to ask")
    query_parser.add_argument(
        "--model", "-m",
        default="llama3.2",
        help="Ollama model to use (default: llama3.2)"
    )
    
    # Check Ollama command
    subparsers.add_parser("check-ollama", help="Check Ollama connection")
    
    args = parser.parse_args()
    
    if args.command == "chat":
        from examples.interactive_cli import interactive_chat
        asyncio.run(interactive_chat())
    
    elif args.command == "query":
        asyncio.run(run_query(args.question, args.model))
    
    elif args.command == "check-ollama":
        asyncio.run(check_ollama())
    
    else:
        parser.print_help()


async def run_query(question: str, model: str):
    """Run a single query."""
    from med_research_agents import OrchestratorAgent, ResearcherAgent, SummarizerAgent
    
    print(f"🔍 Processing: {question}\n")
    
    orchestrator = OrchestratorAgent(model=model)
    orchestrator.register_agent(ResearcherAgent(model=model))
    orchestrator.register_agent(SummarizerAgent(model=model))
    
    try:
        response = await orchestrator.chat(question)
        print(response)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


async def check_ollama():
    """Check Ollama connection and list models."""
    from med_research_agents.core.ollama_client import OllamaClient
    
    print("Checking Ollama connection...")
    
    client = OllamaClient()
    
    if await client.is_available():
        print("✅ Ollama is running")
        
        try:
            models = await client.list_models()
            if models:
                print("\nAvailable models:")
                for model in models:
                    name = model.get("name", "unknown")
                    size = model.get("size", 0)
                    size_gb = size / (1024**3) if size else 0
                    print(f"  - {name} ({size_gb:.1f} GB)")
            else:
                print("\n⚠️ No models installed")
                print("Install a model with: ollama pull llama3.2")
        except Exception as e:
            print(f"Warning: Could not list models: {e}")
    else:
        print("❌ Ollama is not running")
        print("\nTo start Ollama:")
        print("  1. Install: brew install ollama")
        print("  2. Start: ollama serve")
        print("  3. Pull model: ollama pull llama3.2")
    
    await client.close()


if __name__ == "__main__":
    main()

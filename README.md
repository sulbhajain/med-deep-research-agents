# Med Research Agents

A deep research medical chatbot built with multi-agent architecture using Ollama for local LLM inference.

## 🏥 Overview

Med Research Agents is a Python package that provides an intelligent multi-agent system for medical research and information retrieval. It uses local LLMs through Ollama, ensuring privacy and control over your data.

### Key Features

- **Multi-Agent Architecture**: Specialized agents for different tasks (research, analysis, summarization)
- **Local LLM Integration**: Uses Ollama for privacy-preserving, local model inference
- **Medical Knowledge Tools**: PubMed search, medical database queries, citation management
- **Configurable**: Flexible configuration for different use cases
- **Safety First**: Built-in validation, disclaimers, and emergency detection

## 📦 Installation

### Prerequisites

1. **Python 3.9+**
2. **Ollama** installed and running locally
   ```bash
   # Install Ollama (macOS)
   brew install ollama
   
   # Start Ollama service
   ollama serve
   
   # Pull a model
   ollama pull llama3.2
   ```

### Install the Package

#### Option 1: Using uv (Recommended - Fast)

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Navigate to project directory
cd deep_research_agent

# Create virtual environment and install with uv
uv venv
source .venv/bin/activate  # On macOS/Linux
# .venv\Scripts\activate   # On Windows

# Install the package
uv pip install -e .

# Or install with all dependencies
uv pip install -e ".[all]"
```

#### Option 2: Using pip with venv

```bash
# Navigate to project directory
cd deep_research_agent

# Create virtual environment
python -m venv .venv

# Activate virtual environment
source .venv/bin/activate  # On macOS/Linux
# .venv\Scripts\activate   # On Windows

# Upgrade pip
pip install --upgrade pip

# Install in development mode
pip install -e .

# Or install with all dependencies
pip install -e ".[all]"
```

#### Option 3: Using conda

```bash
# Create conda environment
conda create -n med-agents python=3.11
conda activate med-agents

# Navigate to project and install
cd deep_research_agent
pip install -e ".[all]"
```

## 🚀 Quick Start

### Basic Usage

```python
import asyncio
from med_research_agents import OrchestratorAgent, ResearcherAgent, SummarizerAgent

async def main():
    # Initialize the orchestrator
    orchestrator = OrchestratorAgent(model="llama3.2")
    
    # Register specialized agents
    orchestrator.register_agent(ResearcherAgent(model="llama3.2"))
    orchestrator.register_agent(SummarizerAgent(model="llama3.2"))
    
    # Ask a medical question
    response = await orchestrator.chat(
        "What are the latest treatment options for type 2 diabetes?"
    )
    
    print(response)

asyncio.run(main())
```

### Using Individual Agents

```python
from med_research_agents import ResearcherAgent

async def research_example():
    researcher = ResearcherAgent(model="llama3.2")
    
    # Search for drug information
    response = await researcher.search_drugs("metformin")
    print(response.content)
    
    # Search for condition information
    response = await researcher.search_condition("hypertension")
    print(response.content)

asyncio.run(research_example())
```

### Analyzing Drug Interactions

```python
from med_research_agents import AnalyzerAgent

async def interaction_check():
    analyzer = AnalyzerAgent(model="llama3.2")
    
    drugs = ["metformin", "lisinopril", "aspirin"]
    
    response = await analyzer.analyze_drug_interactions(
        drugs=drugs,
        patient_context={"age": 65, "conditions": ["diabetes", "hypertension"]}
    )
    
    print(response.content)

asyncio.run(interaction_check())
```

## 🏗️ Architecture

```
med_research_agents/
├── agents/
│   ├── base_agent.py      # Abstract base class for all agents
│   ├── orchestrator.py    # Main coordinator agent
│   ├── researcher.py      # Research and information gathering
│   ├── analyzer.py        # Clinical analysis and comparisons
│   └── summarizer.py      # Patient-friendly summaries
├── core/
│   ├── ollama_client.py   # Async Ollama API client
│   ├── conversation.py    # Conversation management
│   ├── memory.py          # Agent memory management
│   └── vector_store.py    # ChromaDB vector store for long-term memory
├── tools/
│   ├── pubmed_search.py   # PubMed literature search
│   ├── medical_database.py # Medical knowledge base
│   └── citation_manager.py # Citation formatting
├── utils/
│   ├── prompts.py         # Prompt templates
│   ├── validators.py      # Input validation
│   └── formatters.py      # Output formatting
└── config.py              # Configuration management
```

## 🤖 Available Agents

### OrchestratorAgent
The main coordinator that routes queries to appropriate specialized agents and synthesizes their outputs.

### ResearcherAgent
Specializes in gathering medical research information:
- PubMed literature search
- Drug information lookup
- Condition information retrieval
- Clinical trial searches

### AnalyzerAgent
Performs medical analysis tasks:
- Clinical study evaluation
- Drug interaction analysis
- Treatment comparisons
- Evidence quality assessment

### SummarizerAgent
Creates accessible summaries:
- Patient-friendly explanations
- Research paper summaries
- Patient education handouts
- Multi-audience content adaptation

## 🖥️ Streamlit Web App

Med Research Agents includes a full-featured web interface built with Streamlit.

### Installation

```bash
# Install with Streamlit support
pip install -e ".[streamlit]"

# Or install all optional dependencies
pip install -e ".[all]"
```

### Running the App

```bash
# From the project root
streamlit run app/streamlit_app.py
```

The app will open in your browser at `http://localhost:8501`.

### Features

| Tab | Description |
|-----|-------------|
| 💬 **Chat** | Interactive conversation with the medical research assistant |
| 🔍 **PubMed Search** | Direct literature search in PubMed database |
| 💊 **Drug Check** | Analyze drug interactions with patient context |
| 🧠 **Memory** | Explore stored knowledge and conversation history |

### App Settings

- **Model Selection**: Choose from various Ollama models
- **Long-Term Memory**: Enable/disable ChromaDB vector store
- **Persistent Storage**: Save knowledge base to disk
- **Memory Management**: View stats and clear memory

![Streamlit App](https://via.placeholder.com/800x400?text=Medical+Research+Assistant+UI)

## 🧠 Long-Term Memory with ChromaDB

Med Research Agents supports persistent long-term memory using ChromaDB, an open-source vector database. This enables:

- **Semantic search** across previous conversations and research
- **Knowledge accumulation** - agents learn and remember relevant information
- **Context retrieval** - find related information from past interactions

### Installation with Vector Store

```bash
# Install with vector database support
pip install -e ".[vectordb]"

# Or install all optional dependencies
pip install -e ".[all]"
```

### Using Long-Term Memory

```python
import asyncio
from med_research_agents import OrchestratorAgent, AgentMemory

async def main():
    # Create memory with vector store persistence
    memory = AgentMemory(
        enable_vector_store=True,
        vector_store_path="./medical_knowledge_db",  # Persistent storage
    )
    
    # Initialize orchestrator with memory
    orchestrator = OrchestratorAgent(
        model="llama3.2",
        memory=memory
    )
    
    # Ask questions - knowledge is automatically stored
    response = await orchestrator.chat(
        "What are the side effects of metformin?"
    )
    print(response)
    
    # Later, the agent can retrieve relevant context
    related = memory.search_memory("diabetes medication side effects")
    print(f"Found {len(related)} related memories")

asyncio.run(main())
```

### Direct Vector Store Usage

```python
from med_research_agents import MedicalKnowledgeStore

# Initialize the knowledge store
store = MedicalKnowledgeStore(
    persist_directory="./medical_db",
    use_ollama_embeddings=False,  # Use sentence-transformers (default)
)

# Store research articles
store.add_research(
    content="Metformin reduces HbA1c by 1-1.5% in patients with T2DM...",
    title="Metformin Efficacy Review",
    source="Journal of Diabetes Research",
    authors=["Smith J", "Jones M"],
    year=2023
)

# Store drug information
store.add_drug_info(
    content="Metformin is a first-line medication for type 2 diabetes...",
    drug_name="Metformin",
    drug_class="Biguanide",
    indications=["Type 2 Diabetes", "PCOS"]
)

# Store condition information
store.add_condition_info(
    content="Type 2 diabetes is characterized by insulin resistance...",
    condition_name="Type 2 Diabetes",
    category="Endocrine",
    icd10_code="E11"
)

# Semantic search across all knowledge
results = store.search("diabetes treatment options", n_results=5)

# Get related knowledge grouped by type
related = store.get_related_knowledge("metformin side effects")
print(f"Research: {len(related['research'])} articles")
print(f"Drugs: {len(related['drugs'])} entries")
print(f"Conditions: {len(related['conditions'])} entries")
```

### Embedding Options

#### Option 1: Sentence Transformers (Default)

```python
# Uses all-MiniLM-L6-v2 by default - fast and efficient
store = MedicalKnowledgeStore(
    use_ollama_embeddings=False,  # Default
)
```

#### Option 2: Ollama Embeddings

```bash
# First, pull an embedding model
ollama pull nomic-embed-text
```

```python
# Use Ollama for embeddings (runs locally)
store = MedicalKnowledgeStore(
    use_ollama_embeddings=True,
    ollama_embedding_model="nomic-embed-text",
)
```

### Memory Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     AgentMemory                         │
├─────────────────────────────────────────────────────────┤
│  Short-Term Memory (deque)                              │
│  - Recent conversation context                          │
│  - Fast access, limited size                            │
├─────────────────────────────────────────────────────────┤
│  Long-Term Memory (ChromaDB Vector Store)               │
│  - Semantic search across all stored knowledge          │
│  - Persistent storage                                   │
│  - Research articles, drug info, conditions, guidelines │
├─────────────────────────────────────────────────────────┤
│  Fact Storage (Dict)                                    │
│  - Key-value pairs for quick lookup                     │
│  - Categorized facts                                    │
├─────────────────────────────────────────────────────────┤
│  Entity Tracking (Dict)                                 │
│  - Track mentioned drugs, conditions, patients          │
│  - Properties and relationships                         │
└─────────────────────────────────────────────────────────┘
```

## ⚙️ Configuration

Create a configuration file (`med_agents_config.json`):

## 🔌 MCP (Model Context Protocol) Integration

Med Research Agents supports MCP servers for enhanced capabilities:

- **fetch**: HTTP requests and web content fetching (PubMed, ClinicalTrials.gov, OpenFDA)
- **memory**: Persistent knowledge graph storage for medical entities and relations

### Prerequisites

Install Node.js (required for MCP servers):

```bash
# macOS
brew install node

# Linux
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt-get install -y nodejs
```

### Using MCP Fetch Tool

The fetch tool enables web requests for medical data:

```python
import asyncio
from med_research_agents.mcp import MCPFetchTool

async def main():
    async with MCPFetchTool() as fetch:
        # Fetch drug information from OpenFDA
        result = await fetch.fetch_drug_info("metformin")
        print(result.content)
        
        # Search clinical trials
        result = await fetch.fetch_clinical_trials("diabetes", max_results=5)
        print(result.content)
        
        # Search PubMed
        result = await fetch.fetch_pubmed_search("SGLT2 inhibitors")
        print(result.content)

asyncio.run(main())
```

### Using MCP Memory Tool

The memory tool provides a persistent knowledge graph:

```python
import asyncio
from med_research_agents.mcp import MCPMemoryTool

async def main():
    async with MCPMemoryTool() as memory:
        # Store drug information
        await memory.store_drug(
            name="Metformin",
            drug_class="Biguanide",
            mechanism="Decreases hepatic glucose production",
            indications=["Type 2 Diabetes", "PCOS"],
            side_effects=["Nausea", "Diarrhea"]
        )
        
        # Store a condition
        await memory.store_condition(
            name="Type 2 Diabetes",
            description="Chronic metabolic disease",
            symptoms=["Polyuria", "Polydipsia"],
            treatments=["Metformin", "Lifestyle modifications"]
        )
        
        # Create relations
        await memory.create_relation(
            source="Metformin",
            target="Type 2 Diabetes", 
            relation_type="treats"
        )
        
        # Store drug interactions
        await memory.store_drug_interaction(
            drug1="Metformin",
            drug2="Iodinated contrast",
            interaction_type="Increased risk of lactic acidosis",
            severity="major"
        )
        
        # Search the knowledge graph
        results = await memory.search_nodes("diabetes")
        print(f"Found {len(results)} related entities")
        
        # Read the full graph
        graph = await memory.read_graph()
        print(f"Entities: {len(graph.entities)}")
        print(f"Relations: {len(graph.relations)}")

asyncio.run(main())
```

### Enabling MCP in Agents

```python
from med_research_agents import OrchestratorAgent, ResearcherAgent

# Enable MCP memory in orchestrator
orchestrator = OrchestratorAgent(
    model="llama3.2",
    enable_mcp_memory=True  # Enables knowledge graph storage
)

# Enable MCP fetch in researcher
researcher = ResearcherAgent(
    model="llama3.2",
    enable_mcp_fetch=True  # Enables web fetching via MCP
)

orchestrator.register_agent(researcher)

# Start MCP memory server
await orchestrator.start_mcp_memory()

# Use the agents...
response = await orchestrator.chat("What treats type 2 diabetes?")

# Store findings in knowledge graph
await orchestrator.store_to_memory(
    entity_name="Query_Result",
    entity_type="research",
    observations=["Treatment options for T2D include metformin..."]
)

# Recall from memory
memories = await orchestrator.recall_from_memory("diabetes treatment")

# Cleanup
await orchestrator.stop_mcp_memory()
```

### MCP Server Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   Medical Research Agents                    │
├─────────────────────────────────────────────────────────────┤
│  OrchestratorAgent          │  ResearcherAgent               │
│  ├─ MCP Memory Tool ────────┼──────────────────────────────┐│
│  │  (Knowledge Graph)       │  ├─ MCP Fetch Tool            ││
│  │                          │  │  (Web Requests)            ││
│  └──────────────────────────┼──┴────────────────────────────┘│
├─────────────────────────────┴───────────────────────────────┤
│                     MCP Protocol Layer                       │
│                    (JSON-RPC over stdio)                     │
├─────────────────────────────────────────────────────────────┤
│  @modelcontextprotocol/     │  @modelcontextprotocol/        │
│  server-memory              │  server-fetch                  │
│  (npx auto-install)         │  (npx auto-install)            │
└─────────────────────────────┴───────────────────────────────┘
```

```json
{
  "ollama": {
    "host": "localhost",
    "port": 11434,
    "default_model": "llama3.2",
    "temperature": 0.7,
    "max_tokens": 4096
  },
  "agents": {
    "max_memory_items": 100,
    "enable_pubmed": true,
    "default_audience": "patient"
  },
  "safety": {
    "include_disclaimers": true,
    "emergency_detection": true
  }
}
```

Load configuration in code:

```python
from med_research_agents.config import load_config

config = load_config("med_agents_config.json")
```

## 🔧 Ollama Models

Recommended models for medical research:

| Model | Size | Best For |
|-------|------|----------|
| `llama3.2` | 3B | General queries, fast responses |
| `llama3.2:70b` | 70B | Complex analysis, detailed research |
| `mistral` | 7B | Good balance of speed and quality |
| `medllama2` | 7B | Medical-specific (if available) |

## ⚠️ Safety and Disclaimers

This package includes built-in safety features:

- **Emergency Detection**: Identifies potential medical emergencies and provides appropriate guidance
- **Input Validation**: Validates and sanitizes all user inputs
- **Automatic Disclaimers**: Adds appropriate medical disclaimers to responses
- **Content Filtering**: Prevents misuse of the system

**Important**: This tool is for educational and research purposes only. It should not be used for medical diagnosis or treatment decisions. Always consult qualified healthcare professionals.

## 🧪 Development

### Running Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run with coverage
pytest --cov=med_research_agents
```

### Code Formatting

```bash
# Format code
black med_research_agents/
isort med_research_agents/

# Lint
ruff check med_research_agents/
mypy med_research_agents/
```

## 📄 License

MIT License - see LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Please read the contributing guidelines before submitting pull requests.

## 📚 Resources

- [Ollama Documentation](https://ollama.ai/docs)
- [PubMed API Guide](https://www.ncbi.nlm.nih.gov/books/NBK25501/)
- [NCBI E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25499/)

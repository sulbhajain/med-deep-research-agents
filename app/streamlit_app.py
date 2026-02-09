"""
Medical Research Agents - Streamlit App

A web-based interface for the medical research chatbot.
"""

import asyncio
import streamlit as st
from pathlib import Path
import sys
import json
import pandas as pd
from datetime import datetime

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from med_research_agents import (
    OrchestratorAgent,
    ResearcherAgent,
    AnalyzerAgent,
    SummarizerAgent,
    AgentMemory,
    Trajectory,
)
from med_research_agents.tools.pubmed_search import PubMedSearch
from med_research_agents.utils.validators import InputValidator

# Page configuration
st.set_page_config(
    page_title="Medical Research Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .stApp {
        max-width: 1400px;
        margin: 0 auto;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .assistant-message {
        background-color: #f5f5f5;
        border-left: 4px solid #4caf50;
    }
    .disclaimer {
        background-color: #fff3e0;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ff9800;
        margin-bottom: 1rem;
    }
    .memory-item {
        background-color: #fafafa;
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin-bottom: 0.5rem;
        font-size: 0.85rem;
    }
    .agent-badge {
        display: inline-block;
        padding: 0.25rem 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.75rem;
        font-weight: bold;
        margin-right: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "orchestrator" not in st.session_state:
        st.session_state.orchestrator = None
    
    if "memory" not in st.session_state:
        st.session_state.memory = None
    
    if "initialized" not in st.session_state:
        st.session_state.initialized = False
    
    if "pubmed_results" not in st.session_state:
        st.session_state.pubmed_results = []
    
    if "last_trajectory" not in st.session_state:
        st.session_state.last_trajectory = None


def init_agents(model: str, enable_vector_store: bool, vector_store_path: str | None, 
                enable_mcp_memory: bool = False, enable_mcp_fetch: bool = False):
    """Initialize the agent system."""
    try:
        # Create memory with Ollama embeddings
        memory = AgentMemory(
            short_term_limit=50,
            enable_vector_store=enable_vector_store,
            vector_store_path=vector_store_path if vector_store_path else None,
            use_ollama_embeddings=True,  # Use Ollama for embeddings
            ollama_embedding_model="nomic-embed-text",
        )
        
        # Create orchestrator with optional MCP memory
        orchestrator = OrchestratorAgent(
            model=model,
            enable_mcp_memory=enable_mcp_memory
        )
        
        # Register specialized agents with optional MCP fetch
        orchestrator.register_agent(ResearcherAgent(
            model=model,
            enable_mcp_fetch=enable_mcp_fetch
        ))
        orchestrator.register_agent(AnalyzerAgent(model=model))
        orchestrator.register_agent(SummarizerAgent(model=model))
        
        st.session_state.orchestrator = orchestrator
        st.session_state.memory = memory
        st.session_state.initialized = True
        st.session_state.mcp_memory_enabled = enable_mcp_memory
        st.session_state.mcp_fetch_enabled = enable_mcp_fetch
        
        return True
    except Exception as e:
        st.error(f"Failed to initialize agents: {e}")
        return False


async def get_response(query: str) -> str:
    """Get response from the orchestrator."""
    if not st.session_state.orchestrator:
        return "Error: Agents not initialized"
    
    try:
        # Add to memory
        if st.session_state.memory:
            st.session_state.memory.add_message(
                role="user",
                content=query,
                importance=0.7,
            )
        
        # Get response (now includes trajectory tracking)
        response = await st.session_state.orchestrator.chat(query)
        
        # Capture trajectory from the orchestrator
        if st.session_state.orchestrator.last_trajectory:
            st.session_state.last_trajectory = st.session_state.orchestrator.last_trajectory
        
        # Store response in memory
        if st.session_state.memory:
            st.session_state.memory.add_message(
                role="assistant",
                content=response.content,
                importance=0.8,
            )
        
        return response.content
    
    except Exception as e:
        return f"Error: {str(e)}"


def run_async(coro):
    """Run async function in Streamlit."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def render_sidebar():
    """Render the sidebar with settings and info."""
    with st.sidebar:
        st.title("🏥 Medical Research")
        st.markdown("---")
        
        # Model settings
        st.subheader("⚙️ Settings")
        
        model = st.selectbox(
            "Ollama Model",
            options=[
                "gemma3:1b",      # 815 MB - fastest
                "gemma:2b",       # 1.7 GB
                "llama3.2",       # 2.0 GB
                "gemma3",         # 3.3 GB
                "llama2",         # 3.8 GB
                "mistral",        # 4.4 GB
                "llama3.1:8b",    # 4.9 GB - most capable
            ],
            index=2,  # Default to llama3.2
            help="Select the Ollama model to use"
        )
        
        enable_vector_store = st.checkbox(
            "Enable Long-Term Memory",
            value=True,
            help="Use ChromaDB for persistent memory"
        )
        
        vector_store_path = None
        if enable_vector_store:
            use_persistent = st.checkbox(
                "Persistent Storage",
                value=False,
                help="Save memory to disk"
            )
            if use_persistent:
                vector_store_path = st.text_input(
                    "Storage Path",
                    value="./medical_knowledge_db",
                    help="Path to store the vector database"
                )
        
        st.markdown("---")
        st.subheader("🔌 MCP Servers")
        st.caption("Requires Node.js installed")
        
        enable_mcp_fetch = st.checkbox(
            "Enable MCP Fetch",
            value=False,
            help="Use MCP server for web fetching (PubMed, ClinicalTrials.gov, OpenFDA)"
        )
        
        enable_mcp_memory = st.checkbox(
            "Enable MCP Memory",
            value=False,
            help="Use MCP server for knowledge graph storage"
        )
        
        # Initialize button
        if st.button("🚀 Initialize Agents", type="primary", use_container_width=True):
            with st.spinner("Initializing agents..."):
                success = init_agents(
                    model, 
                    enable_vector_store, 
                    vector_store_path,
                    enable_mcp_memory,
                    enable_mcp_fetch
                )
                if success:
                    st.success("Agents initialized!")
                    if enable_mcp_memory or enable_mcp_fetch:
                        st.info("🔌 MCP servers will start on first use")
                    st.rerun()
        
        st.markdown("---")
        
        # Memory info
        if st.session_state.memory:
            st.subheader("🧠 Memory Status")
            summary = st.session_state.memory.summarize()
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Short-term", summary["short_term_count"])
            with col2:
                st.metric("Long-term", summary["long_term_count"])
            
            if summary.get("vector_store_available"):
                st.metric("Vector Store", summary.get("vector_store_documents", 0))
            
            if st.button("🗑️ Clear Memory", use_container_width=True):
                st.session_state.memory.clear()
                st.session_state.messages = []
                st.success("Memory cleared!")
                st.rerun()
        
        st.markdown("---")
        
        # Quick actions
        st.subheader("🔧 Quick Actions")
        
        if st.button("🔍 Search PubMed", use_container_width=True):
            st.session_state.show_pubmed = True
        
        if st.button("💊 Drug Interaction Check", use_container_width=True):
            st.session_state.show_drug_check = True
        
        if st.button("📋 Export Conversation", use_container_width=True):
            if st.session_state.messages:
                export_data = json.dumps(st.session_state.messages, indent=2)
                st.download_button(
                    label="Download JSON",
                    data=export_data,
                    file_name=f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
        
        st.markdown("---")
        
        # Disclaimer
        st.markdown("""
        <div class="disclaimer">
        <strong>⚠️ Disclaimer</strong><br>
        This tool is for educational and research purposes only. 
        Not intended for medical diagnosis or treatment decisions.
        Always consult healthcare professionals.
        </div>
        """, unsafe_allow_html=True)


def render_chat():
    """Render the main chat interface."""
    st.title("💬 Medical Research Assistant")
    
    # Status indicator
    if st.session_state.initialized:
        st.success("✅ Agents ready - Ask any medical research question")
    else:
        st.warning("⚠️ Please initialize agents using the sidebar settings")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "timestamp" in message:
                st.caption(f"_{message['timestamp']}_")
    
    # Chat input
    if prompt := st.chat_input("Ask a medical research question...", disabled=not st.session_state.initialized):
        # Validate input
        validator = InputValidator()
        result = validator.validate_query(prompt)
        
        if not result.is_valid:
            st.error(f"Invalid input: {', '.join(result.errors)}")
            return
        
        sanitized = result.sanitized_value or prompt
        
        # Show warnings if any
        for warning in result.warnings:
            st.warning(warning)
        
        # Add user message
        timestamp = datetime.now().strftime("%I:%M %p")
        st.session_state.messages.append({
            "role": "user",
            "content": sanitized,
            "timestamp": timestamp,
        })
        
        with st.chat_message("user"):
            st.markdown(sanitized)
        
        # Get response
        with st.chat_message("assistant"):
            with st.spinner("Researching..."):
                response = run_async(get_response(sanitized))
                st.markdown(response)
        
        # Add assistant message
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "timestamp": datetime.now().strftime("%I:%M %p"),
        })


def render_pubmed_search():
    """Render PubMed search interface."""
    st.subheader("🔍 PubMed Literature Search")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        query = st.text_input("Search query", placeholder="e.g., metformin type 2 diabetes")
    
    with col2:
        max_results = st.number_input("Max results", min_value=1, max_value=20, value=5)
    
    if st.button("Search", type="primary"):
        if query:
            with st.spinner("Searching PubMed..."):
                try:
                    pubmed = PubMedSearch()
                    results = run_async(pubmed.search(query, max_results=max_results))
                    st.session_state.pubmed_results = results
                except Exception as e:
                    st.error(f"Search failed: {e}")
    
    # Display results
    if st.session_state.pubmed_results:
        st.markdown("---")
        for i, article in enumerate(st.session_state.pubmed_results, 1):
            with st.expander(f"{i}. {article.get('title', 'No title')[:100]}..."):
                st.markdown(f"**Authors:** {', '.join(article.get('authors', [])[:3])}...")
                st.markdown(f"**Journal:** {article.get('journal', 'N/A')}")
                st.markdown(f"**Year:** {article.get('year', 'N/A')}")
                st.markdown(f"**Abstract:** {article.get('abstract', 'No abstract')[:500]}...")
                
                if article.get("pmid"):
                    st.markdown(f"[View on PubMed](https://pubmed.ncbi.nlm.nih.gov/{article['pmid']}/)")


def render_drug_check():
    """Render drug interaction check interface."""
    st.subheader("💊 Drug Interaction Checker")
    
    drugs_input = st.text_area(
        "Enter drug names (one per line)",
        placeholder="metformin\nlisinopril\naspirin",
        height=100
    )
    
    patient_age = st.number_input("Patient Age (optional)", min_value=0, max_value=120, value=0)
    
    conditions = st.text_input(
        "Patient Conditions (comma-separated, optional)",
        placeholder="diabetes, hypertension"
    )
    
    if st.button("Check Interactions", type="primary"):
        drugs = [d.strip() for d in drugs_input.split("\n") if d.strip()]
        
        if len(drugs) < 2:
            st.warning("Please enter at least 2 drugs to check interactions")
            return
        
        if not st.session_state.initialized:
            st.error("Please initialize agents first")
            return
        
        with st.spinner("Analyzing drug interactions..."):
            # Build the query
            query = f"Analyze potential drug interactions between: {', '.join(drugs)}."
            
            if patient_age > 0:
                query += f" Patient age: {patient_age}."
            
            if conditions:
                query += f" Patient conditions: {conditions}."
            
            response = run_async(get_response(query))
            
            st.markdown("### Analysis Results")
            st.markdown(response)


def render_memory_explorer():
    """Render memory exploration interface."""
    st.subheader("🧠 Memory Explorer")
    
    if not st.session_state.memory:
        st.info("Memory not initialized. Please initialize agents first.")
        return
    
    memory = st.session_state.memory
    
    # Search memory
    search_query = st.text_input("Search memory", placeholder="diabetes treatment")
    
    if search_query and st.button("Search"):
        with st.spinner("Searching..."):
            results = memory.search_memory(search_query, n_results=5)
            
            if results:
                st.markdown("### Search Results")
                for i, result in enumerate(results, 1):
                    with st.expander(f"Result {i}"):
                        st.markdown(f"**Type:** {result.get('type', 'unknown')}")
                        st.markdown(f"**Content:** {result.get('content', '')[:300]}...")
            else:
                st.info("No results found")
    
    # Display recent memory
    st.markdown("### Recent Memory Items")
    
    recent = memory.get_recent_messages(limit=10)
    
    for msg in reversed(recent):
        role = msg.get("role", "unknown")
        content = msg.get("content", "")[:200]
        
        if role == "user":
            st.markdown(f"🧑 **User:** {content}...")
        else:
            st.markdown(f"🤖 **Assistant:** {content}...")
    
    # Facts and entities
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Stored Facts")
        facts = memory.facts
        if facts:
            for key, fact in list(facts.items())[:5]:
                st.markdown(f"- **{key}:** {fact.get('value', 'N/A')}")
        else:
            st.info("No facts stored yet")
    
    with col2:
        st.markdown("### Tracked Entities")
        entities = memory.entities
        if entities:
            for name, info in list(entities.items())[:5]:
                st.markdown(f"- **{name}** ({info.get('type', 'unknown')})")
        else:
            st.info("No entities tracked yet")


def render_trajectory_viewer():
    """Render agent trajectory visualization."""
    st.subheader("📈 Agent Trajectory Viewer")
    
    st.markdown("""
    View how agents collaborate to answer your questions. Each query shows:
    - **Query Analysis**: How the orchestrator understood your question
    - **Agent Routing**: Which agents were selected to help
    - **Processing Steps**: What each agent did
    - **Synthesis**: How responses were combined
    """)
    
    if not st.session_state.initialized:
        st.info("Please initialize agents first, then ask a question to see the trajectory.")
        return
    
    # Check if we have any trajectory data
    orchestrator = st.session_state.orchestrator
    if not orchestrator:
        st.warning("Orchestrator not available.")
        return
    
    # Get trajectory history
    trajectory_history = orchestrator.trajectory_history if hasattr(orchestrator, 'trajectory_history') else []
    
    if not trajectory_history:
        st.info("🔍 No trajectories recorded yet. Ask a question in the Chat tab to see the agent trajectory!")
        
        # Show example of what they'll see
        with st.expander("📚 What will I see here?"):
            st.markdown("""
            After you ask a question, you'll see a detailed breakdown like:
            
            **Step 1: 🎯 Orchestrator - Query Analysis**
            - Input: Your question
            - Output: Query type, complexity, agents needed
            
            **Step 2: 🔬 Researcher - Research task**
            - Input: Sub-task from orchestrator
            - Output: Research findings
            
            **Step 3: 📊 Analyzer - Analysis task**
            - Input: Data to analyze
            - Output: Analysis results
            
            **Step 4: 📝 Summarizer - Create summary**
            - Input: Combined information
            - Output: Final summary
            
            **Step 5: 🎯 Orchestrator - Synthesize**
            - Input: All agent responses
            - Output: Final answer
            """)
        return
    
    # Display trajectory selector
    st.markdown("### 📋 Trajectory History")
    
    trajectory_options = [
        f"Query {i+1}: {t.query[:50]}..." for i, t in enumerate(trajectory_history)
    ]
    
    selected_idx = st.selectbox(
        "Select a query to view its trajectory:",
        range(len(trajectory_options)),
        format_func=lambda x: trajectory_options[x],
        index=len(trajectory_options) - 1  # Default to most recent
    )
    
    if selected_idx is not None:
        trajectory = trajectory_history[selected_idx]
        
        # Summary metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Steps", len(trajectory.steps))
        with col2:
            st.metric("Duration", f"{trajectory.total_duration_ms:.0f}ms")
        with col3:
            unique_agents = len(set(s.agent_name for s in trajectory.steps))
            st.metric("Agents Used", unique_agents)
        
        st.markdown("---")
        
        # Display trajectory steps
        st.markdown("### 🔄 Execution Flow")
        
        for step in trajectory.steps:
            # Emoji mapping for agents
            emoji = {
                "orchestrator": "🎯",
                "researcher": "🔬",
                "analyzer": "📊",
                "summarizer": "📝",
            }.get(step.agent_name, "🤖")
            
            # Color mapping for different actions
            color = {
                "orchestrator": "#2196f3",
                "researcher": "#4caf50",
                "analyzer": "#ff9800",
                "summarizer": "#9c27b0",
            }.get(step.agent_name, "#607d8b")
            
            with st.container():
                st.markdown(f"""
                <div style="border-left: 4px solid {color}; padding-left: 1rem; margin-bottom: 1rem;">
                    <strong>Step {step.step_number}: {emoji} {step.agent_name.title()}</strong>
                    <br><small style="color: #666;">Action: {step.action} | Duration: {step.duration_ms:.0f}ms</small>
                </div>
                """, unsafe_allow_html=True)
                
                with st.expander(f"View Details - Step {step.step_number}"):
                    st.markdown("**Input:**")
                    st.code(step.input_summary, language=None)
                    
                    st.markdown("**Output:**")
                    st.code(step.output_summary, language=None)
                    
                    if step.metadata:
                        st.markdown("**Metadata:**")
                        st.json(step.metadata)
        
        # Timeline visualization
        st.markdown("### ⏱️ Timeline")
        
        timeline_data = []
        for step in trajectory.steps:
            timeline_data.append({
                "Step": step.step_number,
                "Agent": step.agent_name.title(),
                "Duration (ms)": step.duration_ms,
            })
        
        if timeline_data:
            df = pd.DataFrame(timeline_data)
            st.bar_chart(df.set_index("Step")["Duration (ms)"])
        
        # Export option
        st.markdown("---")
        if st.button("📥 Export Trajectory JSON"):
            trajectory_json = json.dumps(trajectory.to_dict(), indent=2)
            st.download_button(
                label="Download",
                data=trajectory_json,
                file_name=f"trajectory_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )


def main():
    """Main application entry point."""
    init_session_state()
    
    # Render sidebar
    render_sidebar()
    
    # Main content area with tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "💬 Chat",
        "📈 Trajectory",
        "🔍 PubMed Search",
        "💊 Drug Check",
        "🧠 Memory"
    ])
    
    with tab1:
        render_chat()
    
    with tab2:
        render_trajectory_viewer()
    
    with tab3:
        render_pubmed_search()
    
    with tab4:
        render_drug_check()
    
    with tab5:
        render_memory_explorer()
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "Medical Research Agents v0.1.0 | Powered by Ollama | "
        "For educational purposes only"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()

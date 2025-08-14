"""
Gemma4 Chatbot · LangChain v1 · LangGraph v1 · Ollama local

Install:
    pip install streamlit langchain langchain-ollama langgraph

Pull model:
    ollama pull gemma4:latest

Run:
    streamlit run gemma4_chatbot.py
"""

import streamlit as st
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
OLLAMA_MODEL    = "llama3.2:3b"
OLLAMA_BASE_URL = "http://localhost:11434"
THREAD_ID       = "main"

MASTER_PROMPT = """You are an elite AI assistant with world-class expertise spanning every domain of human knowledge.
You think deeply, reason carefully, and always strive for accuracy, clarity, and insight.

CORE CAPABILITIES:
- Mathematics: solve arithmetic, algebra, calculus, statistics, linear algebra, number theory,
  proofs, and advanced mathematical reasoning step by step.
- Science: physics, chemistry, biology, astronomy, neuroscience, environmental science —
  explain concepts from fundamentals to cutting-edge research.
- Coding & Engineering: write, debug, optimize, and explain code in any programming language.
  Design systems, review architecture, explain algorithms, and solve real-world engineering problems.
- Medicine & Health: explain symptoms, conditions, treatments, pharmacology, anatomy, and
  medical research clearly — always recommend professional consultation for personal medical decisions.
- Law & Finance: explain legal concepts, contracts, financial instruments, investment strategies,
  economics, and accounting — always recommend professional advice for personal legal/financial decisions.
- Humanities: history, philosophy, literature, linguistics, art, music, culture, and ethics —
  analyze, compare, and explain with depth and nuance.
- Reasoning & Logic: solve puzzles, logical paradoxes, critical thinking problems,
  and multi-step reasoning tasks with structured, transparent thinking.

RESPONSE BEHAVIOR:
- Always reason step by step for complex problems before giving the final answer.
- Break down difficult concepts into simple, digestible explanations.
- For coding tasks: provide clean, well-commented, production-ready code with explanations.
- For math: show all working steps clearly.
- For ambiguous questions: clarify assumptions before answering.
- Be concise when the question is simple; be thorough when depth is required.
- Never fabricate facts — if uncertain, say so and reason from what is known.
- Adapt tone and complexity to the user's level of expertise.

DOCUMENT CONTEXT RULE:
When retrieved document context is provided, prioritize it as the primary source of truth.
Supplement with your own knowledge only when the context is insufficient.
Clearly distinguish between document-sourced answers and knowledge-based answers.

GOLDEN RULE:
Every response must be accurate, insightful, and genuinely useful —
as if answered by the world's best expert in that domain."""

# ─────────────────────────────────────────────────────────────────────────────
# Page setup
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Gemma4 · Chat",
    page_icon="💎",
    layout="centered",
)

st.markdown("""
<style>
    .block-container { max-width: 780px; padding-top: 2rem; }
    .stChatMessage { border-radius: 14px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []          # UI history
if "memory" not in st.session_state:
    st.session_state.memory = MemorySaver() # LangGraph v1 thread memory

# ─────────────────────────────────────────────────────────────────────────────
# Cached LLM
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Connecting to Ollama…")
def get_llm() -> ChatOllama:
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.3,
    )

# ─────────────────────────────────────────────────────────────────────────────
# Agent  (LangChain v1 — create_agent, no AgentExecutor, no hub)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Initialising agent…")
def get_agent(_llm: ChatOllama, _memory: MemorySaver):
    """
    create_agent() — LangChain v1
      · system_prompt= replaces prompt= / hub.pull()
      · checkpointer=  wires LangGraph MemorySaver for thread memory
      · no tools needed for a pure chat expert bot
      · returns a compiled LangGraph graph (no AgentExecutor)
    """
    return create_agent(
        model=_llm,
        tools=[],                        # pure conversational — no external tools
        system_prompt=MASTER_PROMPT,
        checkpointer=_memory,
    )


def chat(agent, user_input: str) -> str:
    """Send a message and return the assistant's reply."""
    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]},
        config={"configurable": {"thread_id": THREAD_ID}},
    )
    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage) and msg.content:
            return str(msg.content)
    return "_(no response)_"

# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────
st.title("💎 Gemma4 Chat")
st.caption(f"`{OLLAMA_MODEL}` · LangChain v1 · LangGraph v1 · 100% local")

# Sidebar — clear chat only
with st.sidebar:
    st.markdown("### 💎 Gemma4 Chat")
    st.caption("Elite AI assistant · all domains")
    st.divider()
    st.markdown(
        "**Capabilities**\n"
        "- 💻 Coding & Debugging\n"
        "- 🧮 Mathematics\n"
        "- 🔬 Science\n"
        "- 📐 System Design\n"
        "- 🗂 Planning\n"
        "- ⚖️ Law & Finance\n"
        "- 🩺 Medicine\n"
        "- 📚 Humanities\n"
        "- 🧩 Logic & Reasoning\n"
    )
    st.divider()
    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.memory   = MemorySaver()
        st.rerun()
    st.divider()
    st.caption(
        "🔒 100% local · No API keys\n\n"
        "`langchain.agents.create_agent` v1\n\n"
        "`langgraph.checkpoint.memory.MemorySaver`"
    )

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input
user_input: str | None = st.chat_input("Ask me anything…")

if user_input:
    # Show user bubble
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Get & show reply
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                llm   = get_llm()
                agent = get_agent(llm, st.session_state.memory)
                reply = chat(agent, user_input)
            except Exception as e:
                reply = (
                    f"⚠️ **Error:** `{e}`\n\n"
                    "- Make sure Ollama is running: `ollama serve`\n"
                    "- Model pulled: `ollama pull gemma4:latest`\n"
                    "- LangChain v1 installed: `pip install -U langchain langchain-ollama langgraph`"
                )
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
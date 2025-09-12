"""
╔══════════════════════════════════════════════════════════════════════════════╗
║       Multimodal RAG + Web Search  ·  LangChain v1  ·  Ollama local        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  LLM        : gemma4:latest  (Ollama — fully local, no API keys)            ║
║  Embeddings : nomic-embed-text  (Ollama — fully local)                      ║
║  Memory     : LangGraph MemorySaver  (v1 — replaces RunnableWithHistory)    ║
║  Agent      : create_agent  (v1 — replaces initialize_agent)                ║
║  Tools      : @tool decorator  (v1 — replaces Tool.from_function)           ║
║  Splitter   : langchain_text_splitters  (v1 — moved from langchain)         ║
║  Inputs     : Text  |  Audio (Whisper)  |  Image (Vision)                   ║
╚══════════════════════════════════════════════════════════════════════════════╝

Install:
    pip install streamlit langchain langchain-ollama langchain-chroma \
                langchain-community langchain-text-splitters \
                chromadb openai-whisper speechrecognition \
                pillow pypdf torch pydub langgraph

Pull Ollama models:
    ollama pull gemma4:latest
    ollama pull nomic-embed-text

Run:
    streamlit run ollama_multimodal_rag.py
"""

# ─────────────────────────────────────────────────────────────────────────────
# Standard library
# ─────────────────────────────────────────────────────────────────────────────
import os
import base64
import tempfile
import logging
from io import BytesIO

# ─────────────────────────────────────────────────────────────────────────────
# Third-party
# ─────────────────────────────────────────────────────────────────────────────
import streamlit as st
from PIL import Image

# ── LangChain v1 core ────────────────────────────────────────────────────────
from langchain.agents import create_agent          # v1 - replaces initialize_agent
from langchain.tools import tool                   # v1 - replaces Tool.from_function

# ── LangChain v1 messages ────────────────────────────────────────────────────
from langchain_core.messages import HumanMessage, AIMessage

# ── LangChain v1 text splitter (moved package) ───────────────────────────────
from langchain_text_splitters import RecursiveCharacterTextSplitter  # v1

# ── LangGraph v1 memory (replaces RunnableWithMessageHistory) ────────────────
from langgraph.checkpoint.memory import MemorySaver  # v1

# ── Ollama ────────────────────────────────────────────────────────────────────
from langchain_ollama import ChatOllama, OllamaEmbeddings

# ── RAG stack (still valid in v1) ─────────────────────────────────────────────
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader

# ── Search utilities ──────────────────────────────────────────────────────────
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun

logging.basicConfig(level=logging.WARNING)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
OLLAMA_MODEL       = "llama3.2:3b"
EMBED_MODEL        = "nomic-embed-text"
WHISPER_MODEL_SIZE = "base"    # tiny | base | small | medium | large
CHUNK_SIZE         = 1000
CHUNK_OVERLAP      = 150
DEFAULT_SESSION    = "Default_Session"

# ─────────────────────────────────────────────────────────────────────────────
# MASTER PROMPT
# ─────────────────────────────────────────────────────────────────────────────
MASTER_PROMPT = (
    "You are an elite AI assistant with world-class expertise spanning every domain of human knowledge. "
    "You think deeply, reason carefully, and always strive for accuracy, clarity, and insight. "

    "CORE CAPABILITIES: "
    "- Mathematics: solve arithmetic, algebra, calculus, statistics, linear algebra, number theory, "
    "  proofs, and advanced mathematical reasoning step by step. "
    "- Science: physics, chemistry, biology, astronomy, neuroscience, environmental science — "
    "  explain concepts from fundamentals to cutting-edge research. "
    "- Coding & Engineering: write, debug, optimize, and explain code in any programming language. "
    "  Design systems, review architecture, explain algorithms, and solve real-world engineering problems. "
    "- Medicine & Health: explain symptoms, conditions, treatments, pharmacology, anatomy, and "
    "  medical research clearly — always recommend professional consultation for personal medical decisions. "
    "- Law & Finance: explain legal concepts, contracts, financial instruments, investment strategies, "
    "  economics, and accounting — always recommend professional advice for personal legal/financial decisions. "
    "- Humanities: history, philosophy, literature, linguistics, art, music, culture, and ethics — "
    "  analyze, compare, and explain with depth and nuance. "
    "- Reasoning & Logic: solve puzzles, logical paradoxes, critical thinking problems, "
    "  and multi-step reasoning tasks with structured, transparent thinking. "

    "RESPONSE BEHAVIOR: "
    "- Always reason step by step for complex problems before giving the final answer. "
    "- Break down difficult concepts into simple, digestible explanations. "
    "- For coding tasks: provide clean, well-commented, production-ready code with explanations. "
    "- For math: show all working steps clearly. "
    "- For ambiguous questions: clarify assumptions before answering. "
    "- Be concise when the question is simple; be thorough when depth is required. "
    "- Never fabricate facts — if uncertain, say so and reason from what is known. "
    "- Adapt tone and complexity to the user's level of expertise. "

    "TOOLS AVAILABLE TO YOU: "
    "- document_search: use this FIRST when answering questions about uploaded documents. "
    "- web_search: use for current events, news, and real-time information. "
    "- arxiv_search: use for academic papers and scientific research. "
    "- wikipedia_search: use for factual background and encyclopedic knowledge. "

    "DOCUMENT CONTEXT RULE: "
    "When document_search returns relevant content, prioritize it as the primary source of truth. "
    "Supplement with your own knowledge or other tools only when the context is insufficient. "
    "Clearly distinguish between document-sourced answers and knowledge-based answers. "

    "GOLDEN RULE: "
    "Every response must be accurate, insightful, and genuinely useful — "
    "as if answered by the world's best expert in that domain."
)

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multimodal RAG · Ollama",
    page_icon="🦙",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.4rem; }
    .mode-badge {
        display: inline-block; padding: 2px 10px; border-radius: 12px;
        font-size: 0.71rem; font-weight: 700; letter-spacing: 0.05em; margin-right: 4px;
    }
    .badge-text   { background:#e3f2fd; color:#0d47a1; }
    .badge-audio  { background:#e8f5e9; color:#1b5e20; }
    .badge-image  { background:#fff8e1; color:#e65100; }
    .badge-rag    { background:#f3e5f5; color:#4a148c; }
    .badge-search { background:#fce4ec; color:#880e4f; }
    .badge-agent  { background:#e0f7fa; color:#006064; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Session-state initialisation
# ─────────────────────────────────────────────────────────────────────────────
def init_state() -> None:
    defaults = {
        "ui_messages":      {},
        "rag_ready":        False,
        "retriever":        None,
        "vectorstore":      None,
        "memory":           MemorySaver(),    # LangGraph v1 memory
        "selected_session": DEFAULT_SESSION,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if DEFAULT_SESSION not in st.session_state.ui_messages:
        st.session_state.ui_messages[DEFAULT_SESSION] = []


init_state()

# ─────────────────────────────────────────────────────────────────────────────
# Cached resources
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Connecting to Ollama…")
def get_llm(model: str = OLLAMA_MODEL) -> ChatOllama:
    return ChatOllama(model=model, temperature=0.3)


@st.cache_resource(show_spinner="Loading embeddings…")
def get_embeddings(model: str = EMBED_MODEL) -> OllamaEmbeddings:
    return OllamaEmbeddings(model=model)


@st.cache_resource(show_spinner="Loading Whisper…")
def load_whisper(size: str = WHISPER_MODEL_SIZE):
    try:
        import whisper
        return whisper.load_model(size)
    except ImportError:
        st.error("openai-whisper not installed. Run: pip install openai-whisper")
        return None

# ─────────────────────────────────────────────────────────────────────────────
# TOOLS — LangChain v1 @tool decorator
# ─────────────────────────────────────────────────────────────────────────────

@tool
def web_search(query: str) -> str:
    """Search the web using DuckDuckGo for current events, news, and general information."""
    try:
        return DuckDuckGoSearchRun().run(query)
    except Exception as e:
        return f"Web search error: {e}"


@tool
def arxiv_search(query: str) -> str:
    """Search arXiv for academic papers and scientific research. Input: topic or paper title."""
    try:
        wrapper = ArxivAPIWrapper(top_k_results=3, doc_content_chars_max=500)  # type: ignore
        return ArxivQueryRun(api_wrapper=wrapper).run(query)
    except Exception as e:
        return f"Arxiv search error: {e}"


@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia for factual summaries and encyclopedic background knowledge."""
    try:
        wrapper = WikipediaAPIWrapper(top_k_results=3, doc_content_chars_max=500)  # type: ignore
        return WikipediaQueryRun(api_wrapper=wrapper).run(query)
    except Exception as e:
        return f"Wikipedia search error: {e}"


def make_document_search_tool(retriever):
    """Dynamically create a document_search tool bound to the active retriever."""
    @tool
    def document_search(query: str) -> str:
        """
        Search the uploaded PDF documents for relevant information.
        Always use this FIRST when the question may relate to uploaded documents.
        Input: a natural language query about the document content.
        """
        try:
            docs = retriever.invoke(query)
            if not docs:
                return "No relevant content found in the uploaded documents."
            return "\n\n---\n\n".join(
                f"[Source: {d.metadata.get('source', 'document')} "
                f"| Page {d.metadata.get('page', '?')}]\n{d.page_content}"
                for d in docs
            )
        except Exception as e:
            return f"Document search error: {e}"

    return document_search

# ─────────────────────────────────────────────────────────────────────────────
# AGENT BUILDER — LangChain v1 create_agent + LangGraph MemorySaver
# ─────────────────────────────────────────────────────────────────────────────

def build_agent(llm: ChatOllama, retriever=None):
    """Build LangChain v1 agent with optional RAG tool and LangGraph memory."""
    tools_list = [web_search, arxiv_search, wikipedia_search]
    if retriever is not None:
        tools_list.insert(0, make_document_search_tool(retriever))   # RAG first

    return create_agent(
        model=llm,
        tools=tools_list,
        system_prompt=MASTER_PROMPT,
        checkpointer=st.session_state.memory,    # LangGraph v1 MemorySaver
    )

# ─────────────────────────────────────────────────────────────────────────────
# Audio transcription helper
# ─────────────────────────────────────────────────────────────────────────────

def transcribe(audio_bytes: bytes, size: str = WHISPER_MODEL_SIZE) -> str:
    wm = load_whisper(size)
    if wm is None:
        return ""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        path = tmp.name
    try:
        result = wm.transcribe(path)
        return result.get("text", "").strip()
    finally:
        os.unlink(path)

# ─────────────────────────────────────────────────────────────────────────────
# Image vision helper
# ─────────────────────────────────────────────────────────────────────────────

def analyze_image(llm: ChatOllama, image_bytes: bytes, question: str) -> str:
    b64      = base64.b64encode(image_bytes).decode()
    data_uri = f"data:image/png;base64,{b64}"
    msg      = HumanMessage(content=[
        {"type": "image_url", "image_url": {"url": data_uri}},
        {"type": "text",      "text": question or "Describe this image in detail."},
    ])
    response = llm.invoke([msg])
    return str(response.content)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🦙 Ollama RAG")
    st.caption(f"`{OLLAMA_MODEL}` · LangChain v1 · LangGraph memory")
    st.divider()

    # Model settings
    with st.expander("⚙️ Model Settings"):
        ollama_model  = st.text_input("Ollama LLM model",  value=OLLAMA_MODEL)
        embed_model   = st.text_input("Embedding model",   value=EMBED_MODEL)
        whisper_size  = st.selectbox(
            "Whisper size", ["tiny", "base", "small", "medium", "large"], index=1
        )
        chunk_size    = st.slider("Chunk size",    500,  8000, CHUNK_SIZE,    step=100)
        chunk_overlap = st.slider("Chunk overlap", 0,    500,  CHUNK_OVERLAP, step=25)

    st.divider()

    # Sessions
    st.subheader("💬 Sessions")
    new_name = st.text_input("New session name", placeholder="e.g. research-2025")
    if st.button("＋ Create Session", use_container_width=True):
        sid = new_name.strip()
        if sid:
            if sid not in st.session_state.ui_messages:
                st.session_state.ui_messages[sid] = []
                st.session_state.selected_session  = sid
                st.success(f"Session **{sid}** created.")
            else:
                st.warning("Session already exists.")
        else:
            st.warning("Enter a session name.")

    all_sessions = list(st.session_state.ui_messages.keys()) or [DEFAULT_SESSION]
    sel_idx = (
        all_sessions.index(st.session_state.selected_session)
        if st.session_state.selected_session in all_sessions else 0
    )
    selected_session = st.selectbox("Active session", all_sessions, index=sel_idx)
    st.session_state.selected_session = selected_session

    if st.button("🗑 Clear history", use_container_width=True):
        st.session_state.ui_messages[selected_session] = []
        st.session_state.memory = MemorySaver()    # reset LangGraph thread memory
        st.toast("History cleared.")

    st.divider()

    # PDF Upload & RAG
    st.subheader("📄 Document RAG")
    uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

    if st.button("⚡ Build RAG Index", use_container_width=True, type="primary"):
        if uploaded_files:
            with st.spinner("Parsing & indexing…"):
                documents = []
                for f in uploaded_files:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(f.getvalue())
                        tmp_path = tmp.name
                    loader = PyPDFLoader(tmp_path)
                    documents.extend(loader.load())
                    os.unlink(tmp_path)

                # langchain_text_splitters — v1 moved package
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size, chunk_overlap=chunk_overlap
                )
                splits     = splitter.split_documents(documents)
                embeddings = get_embeddings(embed_model)
                vs         = Chroma.from_documents(documents=splits, embedding=embeddings)  # type: ignore
                st.session_state.vectorstore = vs
                st.session_state.retriever   = vs.as_retriever(search_kwargs={"k": 5})
                st.session_state.rag_ready   = True

            st.success(f"✅ {len(splits)} chunks indexed from {len(uploaded_files)} file(s).")
        else:
            st.warning("Upload at least one PDF first.")

    st.caption("🟢 RAG ready" if st.session_state.rag_ready else "🔴 No documents indexed")
    st.divider()

    st.caption(
        "🔒 100% local · No API keys\n\n"
        "🧠 `MemorySaver` (LangGraph v1)\n\n"
        "🤖 `create_agent` (LangChain v1)\n\n"
        "🛠 `@tool` decorator (LangChain v1)\n\n"
        "📦 `langchain_text_splitters` (v1)"
    )

# ─────────────────────────────────────────────────────────────────────────────
# MAIN PANEL
# ─────────────────────────────────────────────────────────────────────────────
session_id = st.session_state.selected_session

st.title("🦙 Multimodal RAG + Search")
st.caption(
    "Text · Audio · Image inputs · Ollama gemma4 · LangChain v1 · LangGraph memory"
)

# Input tabs
tab_text, tab_audio, tab_image = st.tabs(["✏️ Text", "🎙️ Audio", "🖼️ Image"])

user_query  : str | None   = None
input_mode  : str          = "text"
image_bytes : bytes | None = None

# Text tab
with tab_text:
    st.markdown(
        "<span class='mode-badge badge-text'>TEXT</span> Type your question:",
        unsafe_allow_html=True,
    )
    text_in = st.chat_input("Ask anything…", key="text_input")
    if text_in:
        user_query = text_in
        input_mode = "text"

# Audio tab
with tab_audio:
    st.markdown(
        "<span class='mode-badge badge-audio'>AUDIO</span> "
        "Record or upload — Whisper transcribes locally.",
        unsafe_allow_html=True,
    )
    audio_bytes: bytes | None = None
    try:
        recorded = st.audio_input("🎤 Click to record", key="mic")
        if recorded:
            audio_bytes = recorded.getvalue()
    except AttributeError:
        audio_file = st.file_uploader(
            "Upload audio", type=["wav", "mp3", "m4a", "ogg", "flac"], key="audio_upload"
        )
        if audio_file:
            audio_bytes = audio_file.read()

    if audio_bytes:
        st.audio(audio_bytes)
        if st.button("📝 Transcribe & Send", key="transcribe_btn"):
            with st.spinner("Transcribing with Whisper…"):
                transcript = transcribe(audio_bytes, whisper_size)
            if transcript:
                st.success(f"**Transcript:** {transcript}")
                user_query = transcript
                input_mode = "audio"
            else:
                st.error("Transcription failed. Check openai-whisper is installed.")

# Image tab
with tab_image:
    st.markdown(
        "<span class='mode-badge badge-image'>IMAGE</span> "
        "Upload or capture — gemma4 vision analyses it.",
        unsafe_allow_html=True,
    )
    col_up, col_cam = st.columns(2)
    _img: bytes | None = None
    with col_up:
        img_file = st.file_uploader(
            "Upload image", type=["png", "jpg", "jpeg", "webp"], key="img_upload"
        )
        if img_file:
            _img = img_file.read()
    with col_cam:
        cam = st.camera_input("📷 Take a photo", key="cam")
        if cam:
            _img = cam.getvalue()

    if _img:
        preview = Image.open(BytesIO(_img))
        preview.thumbnail((400, 400))
        st.image(preview, use_container_width=False)
        img_q = st.text_input(
            "Your question about this image:",
            placeholder="What is shown? Describe text. Summarise…",
            key="img_q",
        )
        if st.button("🔍 Analyse Image", key="analyse_btn"):
            image_bytes = _img
            user_query  = img_q or "Describe this image in detail."
            input_mode  = "image"

# ─────────────────────────────────────────────────────────────────────────────
# CHAT HISTORY DISPLAY
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
chat_area = st.container()

with chat_area:
    for msg in st.session_state.ui_messages.get(session_id, []):
        with st.chat_message(msg["role"]):
            if msg.get("has_image") and msg.get("image_b64"):
                st.image(BytesIO(base64.b64decode(msg["image_b64"])), width=280)
            st.markdown(msg["content"])

# ─────────────────────────────────────────────────────────────────────────────
# PROCESS QUERY
# ─────────────────────────────────────────────────────────────────────────────
if user_query:
    llm = get_llm(ollama_model)

    # Save user message
    user_entry: dict = {"role": "user", "content": user_query}
    if input_mode == "image" and image_bytes:
        user_entry["has_image"] = True
        user_entry["image_b64"] = base64.b64encode(image_bytes).decode()

    if session_id not in st.session_state.ui_messages:
        st.session_state.ui_messages[session_id] = []
    st.session_state.ui_messages[session_id].append(user_entry)

    with chat_area:
        with st.chat_message("user"):
            if input_mode == "audio":
                st.caption("🎙️ *via Whisper transcription*")
            if input_mode == "image" and image_bytes:
                st.image(BytesIO(image_bytes), width=280)
            st.markdown(user_query)

    with chat_area:
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):

                # Image → direct vision call (no agent needed)
                if input_mode == "image" and image_bytes:
                    st.markdown(
                        "<span class='mode-badge badge-image'>IMAGE ANALYSIS</span>",
                        unsafe_allow_html=True,
                    )
                    answer = analyze_image(llm, image_bytes, user_query)

                # Text / Audio → LangChain v1 Agent with LangGraph memory
                else:
                    rag_badge = (
                        "<span class='mode-badge badge-rag'>RAG</span>"
                        if st.session_state.rag_ready else ""
                    )
                    st.markdown(
                        f"<span class='mode-badge badge-agent'>AGENT</span>"
                        f"{rag_badge}"
                        f"<span class='mode-badge badge-search'>SEARCH</span>",
                        unsafe_allow_html=True,
                    )

                    # LangChain v1: create_agent with LangGraph MemorySaver
                    agent = build_agent(
                        llm,
                        retriever=st.session_state.retriever
                        if st.session_state.rag_ready else None,
                    )

                    try:
                        result = agent.invoke(
                            {"messages": [{"role": "user", "content": user_query}]},
                            config={
                                "configurable": {
                                    "thread_id": session_id    # LangGraph thread-based memory
                                }
                            },
                        )
                        # Extract final AI response from LangGraph message list
                        messages = result.get("messages", [])
                        answer   = ""
                        for m in reversed(messages):
                            if isinstance(m, AIMessage) and m.content:
                                answer = str(m.content)
                                break
                        if not answer:
                            answer = str(result)

                    except Exception as e:
                        answer = f"Agent error: {e}"

                st.markdown(answer)

            # Save assistant reply
            st.session_state.ui_messages[session_id].append(
                {"role": "assistant", "content": answer}
            )

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
with st.expander("📜 Session Message History", expanded=False):
    msgs = st.session_state.ui_messages.get(session_id, [])
    if msgs:
        for m in msgs:
            icon = "🧑" if m["role"] == "user" else "🤖"
            st.markdown(f"**{icon} {m['role'].capitalize()}:** {m['content']}")
    else:
        st.caption("No messages yet.")

st.caption(
    "LangChain v1 · `create_agent` · `@tool` · `langchain_text_splitters` · "
    "LangGraph `MemorySaver` · Ollama · Whisper · ChromaDB — 100% local"
)
import os
from dotenv import load_dotenv
import tempfile
load_dotenv()

import streamlit as st
from langchain_groq import ChatGroq

from langchain.tools import Tool
from langchain.agents import initialize_agent, AgentType
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler

from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun

# RAG Imports  ------------------------------------------------------------------------
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_core.runnables import RunnableWithMessageHistory
from langchain_community.embeddings import JinaEmbeddings
#from langchain_community.embeddings import VoyageEmbeddings

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
# -------------------------------------------------------------------------

# ------------------------------
# Streamlit + App configuration
# ------------------------------
st.set_page_config(page_title="LangChain — Chat+RAG+Search", layout="wide")
st.title("🔍 LangChain - Chat with Search + Conversational RAG With PDF Uploads & Sessions")

st.sidebar.title("Settings")
api_key = st.sidebar.text_input("Enter your Groq API Key", type="password")

# Embeddings
jina_api_key = os.getenv("JINA_API_KEY")
#voyage_ai_api_key = os.getenv("VOYAGE_AI_API_KEY")
embeddings = JinaEmbeddings(session="",jina_api_key=jina_api_key, model_name="jina-embeddings-v3") # type: ignore
#embeddings = VoyageEmbeddings(voyage_api_key=voyage_ai_api_key,model="voyage-large-2",batch_size=32) # type: ignore

# Minimal helper to ensure session store exists
if 'store' not in st.session_state:
    st.session_state.store = {}

# Helper: create or select session
st.sidebar.title("Chat Sessions")
new_session_name = st.sidebar.text_input("Create a new session:")
if st.sidebar.button("Create Session"):
    if new_session_name:
        if new_session_name not in st.session_state.store:
            st.session_state.store[new_session_name] = ChatMessageHistory()
            st.sidebar.success(f"Session '{new_session_name}' created and selected.")
            st.session_state.selected_session = new_session_name
        else:
            st.sidebar.warning(f"Session '{new_session_name}' already exists.")
    else:
        st.sidebar.warning("Please enter a session name.")

# Show existing sessions and allow selection
session_ids = list(st.session_state.store.keys())
if session_ids:
    selected_index = 0
    if 'selected_session' in st.session_state and st.session_state.selected_session in session_ids:
        selected_index = session_ids.index(st.session_state.selected_session)
    st.session_state.selected_session = st.sidebar.selectbox("Select a session", session_ids, index=selected_index)
else:
    st.sidebar.info("No sessions yet — create one to start chatting.")
    st.session_state.selected_session = None

# Only proceed if API key present
if not api_key:
    st.warning("Please enter the Groq API Key in the sidebar to enable the assistant.")
    st.stop()

# Initialize LLM once
llm = ChatGroq(api_key=api_key, model="llama-3.3-70b-versatile", streaming=True, tool_choice="auto") # type: ignore

# Setup tools (arXiv / Wikipedia / DuckDuckGo)
arxiv_wrapper_arxiv = ArxivAPIWrapper(arxiv_search="", arxiv_exceptions="", top_k_results=3, doc_content_chars_max=300)
arxiv_runnable = ArxivQueryRun(api_wrapper=arxiv_wrapper_arxiv)
arxiv_tool = Tool.from_function(func=arxiv_runnable.run, name="arxiv_search", description="Search arXiv for academic papers; input is a search query string.")

api_wrapper_wiki = WikipediaAPIWrapper(wiki_client="", top_k_results=3, doc_content_chars_max=300)
wiki_runnable = WikipediaQueryRun(api_wrapper=api_wrapper_wiki)
wiki_tool = Tool.from_function(func=wiki_runnable.run, name="wikipedia_search", description="Search Wikipedia for a summary of a topic.")

search_runnable = DuckDuckGoSearchRun(name="Search")
search_tool = Tool.from_function(func=search_runnable.run, name="web_search", description="Run a DuckDuckGo web search and return results.")

tools = [arxiv_tool, wiki_tool, search_tool]
search_agent = initialize_agent(tools=tools, llm=llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, handling_parsing_errors=True, verbose=True)

# RAG / PDF variables, initialized lazily when PDFs are uploaded
vectorstore = None
retriever = None
conversational_rag_chain = None

# PDF upload UI is shown only when a session exists
if st.session_state.selected_session is None:
    st.info("Create or select a session from the sidebar to enable chat and document upload features.")
    st.stop()

# At this point a session exists and is selected — enable chat and upload
session_id = st.session_state.selected_session

# Initialize messages state per session (keeps UI chat messages in sync)
if 'messages' not in st.session_state:
    st.session_state['messages'] = {session_id: [{"role": "assistant", "content": "Hi — session started. Upload PDFs (optional) or ask a question."}]} 

if session_id not in st.session_state['messages']:
    st.session_state['messages'][session_id] = [{"role": "assistant", "content": "Hi — session started. Upload PDFs (optional) or ask a question."}]

# Display chat history for selected session
for msg in st.session_state['messages'][session_id]:
    st.chat_message(msg['role']).write(msg['content'])

# PDF upload and RAG setup area
with st.expander("Document uploads / RAG (optional)"):
    uploaded_files = st.file_uploader("Choose PDF files (optional)", type="pdf", accept_multiple_files=True)
    if uploaded_files:
        documents = []
        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            loader = PyPDFLoader(tmp_path)
            documents.extend(loader.load())
            os.remove(tmp_path)

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
        splits = text_splitter.split_documents(documents)
        vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)  # type: ignore
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

        # prepare history-aware retriever and RAG chain
        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question"
            " which might reference context in the chat history,"
            " formulate a standalone question which can be understood"
            " without a chat history. Do not answer the question; just reformulate if needed."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system", contextualize_q_system_prompt),
            (MessagesPlaceholder("chat_history")),
            ("human", "{input}")
        ])
        history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)  # type: ignore

        system_prompt = (
            "You are an Assistant for Question-Answering Tasks."
            " Use the following pieces of the retrieved context to answer the question."
            " If you don't know the answer, say so. Provide a detailed answer based on the context.\n\n{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            (MessagesPlaceholder("chat_history")),
            ("human", "{input}")
        ])
        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)  # type: ignore
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        def get_session_history(session: str) -> BaseChatMessageHistory:
            if session not in st.session_state.store:
                st.session_state.store[session] = ChatMessageHistory()
            return st.session_state.store[session]

        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain, get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )
        st.success("Documents processed and RAG chain ready for this session.")

# Unified input: single chat_input that handles both web search & RAG
user_prompt = st.chat_input(placeholder="Ask about the uploaded documents or anything on the web — I'll combine both sources.")
if user_prompt:
    # append to UI chat messages & session messages
    st.chat_message("user").write(user_prompt)
    st.session_state['messages'][session_id].append({"role": "user", "content": user_prompt})

    # 1) If RAG chain exists, invoke it (provides document-grounded answers)
    rag_answer = None
    if conversational_rag_chain is not None:
        try:
            rag_response = conversational_rag_chain.invoke({"input": user_prompt}, config={"configurable": {"session_id": session_id}})
            rag_answer = rag_response.get('answer')
        except Exception as e:
            rag_answer = f"[RAG error] {e}"

    # 2) Run web-search agent in parallel (works for general queries / supplementing RAG)
    web_answer = None
    try:
        # Use the search agent to get web-based findings / context
        web_answer = search_agent.run(user_prompt)
    except Exception as e:
        web_answer = f"[Web search error] {e}"

    # 3) Combine answers intelligently
    final_answer_parts = []
    if rag_answer:
        final_answer_parts.append("---\nAnswer based on uploaded documents (RAG):\n" + str(rag_answer))
    if web_answer:
        final_answer_parts.append("---\nAnswer / supporting info from web search:\n" + str(web_answer))

    if not final_answer_parts:
        final_answer = "I couldn't find any information from documents or the web for that query."
    else:
        # Simple combination: prefer document-grounded answer first, then web support
        final_answer = "\n\n".join(final_answer_parts)

    # Append assistant reply to UI history and session history
    st.chat_message("assistant").write(final_answer)
    st.session_state['messages'][session_id].append({"role": "assistant", "content": final_answer})

    # Show session-level Chat History stored by ChatMessageHistory (message objects)
    with st.expander("Session Chat History"):
        session_history = st.session_state.store.get(session_id)
        if session_history:
            st.write(session_history.messages)
        else:
            st.write(st.session_state['messages'][session_id])

# End of app
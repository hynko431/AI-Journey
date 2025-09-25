# RAG Q&A Conversation With PDF Including Chat History - Using Claude
import streamlit as st
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_anthropic import ChatAnthropic
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_community.embeddings import JinaEmbeddings

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

import os
from dotenv import load_dotenv
from pydantic import SecretStr

load_dotenv()

jina_api_key = os.getenv("JINA_API_KEY")
embeddings = JinaEmbeddings(jina_api_key=jina_api_key, model_name="jina-embeddings-v3") # type: ignore

## Setup the Streamlit
st.title("Conversational RAG With PDF Uploads Chat History")
st.write("Upload PDFs and Chat with their Content using Claude")

## Input the Anthropic API key
api_key = st.text_input("Enter your Anthropic API Key", type="password")

## Check if Anthropic API key is provided
if api_key:
    llm = ChatAnthropic(
        model_name="claude-sonnet-4-20250514",
        api_key=SecretStr(api_key),
        temperature=0,
        timeout=None,
        stop=None
    )

    # Statefully manage the Chat History
    if 'store' not in st.session_state:
        st.session_state.store = {}
    
    # Sidebar for session management
    st.sidebar.title("Chat Sessions")
    new_session_name = st.sidebar.text_input("Create a new session:")
    if st.sidebar.button("Create Session"):
        if new_session_name:
            if new_session_name not in st.session_state.store:
                st.session_state.store[new_session_name] = ChatMessageHistory()
                st.sidebar.success(f"Session '{new_session_name}' created.")
            else:
                st.sidebar.warning(f"Session '{new_session_name}' already exists.")
        else:
            st.sidebar.warning("Please enter a session name.")

    # Ensure there's at least one session
    if not st.session_state.store:
        st.session_state.store["Default_Session"] = ChatMessageHistory()

    uploaded_files = st.file_uploader("Choose PDF Files", type="pdf", accept_multiple_files=True)
    
    ## Process uploaded PDFs
    if uploaded_files:
        documents = []
        for uploaded_file in uploaded_files:
            temp_pdf = f"./temp_{uploaded_file.name}"
            with open(temp_pdf, "wb") as file:
                file.write(uploaded_file.getvalue())

            loader = PyPDFLoader(temp_pdf)
            docs = loader.load()
            documents.extend(docs)
            
            # Clean up temp file
            if os.path.exists(temp_pdf):
                os.remove(temp_pdf)

        # Split and Create Embeddings for Documents
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=200)
        splits = text_splitter.split_documents(documents)
        vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings) # type: ignore
        retriever = vectorstore.as_retriever()
    
        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed, otherwise return it as is."
        )

        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}")
            ]
        )

        history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt) # type: ignore

        # Answer Question Prompt
        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer "
            "the question. If you don't know the answer, say that you "
            "don't know. Provide a detailed answer based on the context."
            "\n\n"
            "{context}"
        )

        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}")
            ]
        )

        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        session_ids = list(st.session_state.store.keys())
        session_id = st.sidebar.selectbox("Select a session", session_ids, index=len(session_ids)-1)

        def get_session_history(session: str) -> BaseChatMessageHistory:
            if session not in st.session_state.store:
                st.session_state.store[session] = ChatMessageHistory()
            return st.session_state.store[session]

        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain, 
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )

        user_input = st.text_input("Your Question:")
        if user_input:
            with st.spinner("Thinking..."):
                response = conversational_rag_chain.invoke(
                    {"input": user_input},
                    config={
                        "configurable": {"session_id": session_id}
                    },
                )

            # Display current session's history
            session_history = get_session_history(str(session_id))
            st.write("Assistant:", response['answer'])
            
            with st.expander("Chat History"):
                for msg in session_history.messages:
                    st.write(f"**{msg.type}**: {msg.content}")

else:
    st.warning("Please enter your Anthropic API Key to continue")

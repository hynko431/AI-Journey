import streamlit as st
import os
from langchain_groq import ChatGroq
#from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings # Rate limit error
from langchain_community.embeddings import JinaEmbeddings
from sentence_transformers import SentenceTransformer

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.vectorstores import FAISS
from langchain.document_loaders import PyPDFDirectoryLoader

from dotenv import load_dotenv
load_dotenv()

os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY") # type: ignore

groq_api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(groq_api_key =groq_api_key, model="openai/gpt-oss-120b") # type: ignore

prompt = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question
    <context>
    {context}
    <context>
    Question:{input}
    """
)

# """ 
# google_api_key = os.getenv("GOOGLE_API_KEY")
# embeddings = GoogleGenerativeAIEmbeddings(
#     model="models/embedding-001",    # Google official embedding model name
#     api_key=google_api_key # type: ignore
# )
# """

jina_api_key = os.getenv("JINA_API_KEY")
# Initialize Jina Embeddings
embeddings = JinaEmbeddings(api_key=jina_api_key,model_name="jina-embeddings-v3") # type: ignore
# """
# embeddings = SentenceTransformer("nomic-ai/nomic-embed-text-v1",trust_remote_code=True) # AttributeError: 'SentenceTransformer' object has no attribute 'embed_documents'
# """

def create_vector_embeddings():
    if "Vectors" not in st.session_state:
        st.session_state.embeddings = embeddings
        st.session_state.loader = PyPDFDirectoryLoader(r"C:\Users\hulkh\Downloads\Langchain\LangChain Projects\2-RAG-QA-ChatBot\research_papers") # Data Ingestion
        st.session_state.docs = st.session_state.loader.load() # Document Loading
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
        st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.docs[:50])
        st.session_state.vectors = FAISS.from_documents(st.session_state.final_documents, st.session_state.embeddings)

st.title("RAG Document Q&A With Groq and OpenAI-gpt-oss-120b")

user_prompt = st.text_input("Enter Query from the research paper")

if st.button("Document Embedding"):
    create_vector_embeddings()
    st.write("Vector Database is ready")

import time

if user_prompt:
    document_chain = create_stuff_documents_chain(llm, prompt)
    retriever = st.session_state.vectors.as_retriever() 
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    start = time.process_time()
    response = retrieval_chain.invoke({"input":user_prompt})
    print(f"Response Time :{time.process_time() - start}") 

    st.write(response['answer'])

    ## Write a streamlit expander
    with st.expander("Document Similarity Search"):
        for i,doc in enumerate(response['context']):
            st.write(doc.page_content)
            st.write("---------------------------------------------------------")

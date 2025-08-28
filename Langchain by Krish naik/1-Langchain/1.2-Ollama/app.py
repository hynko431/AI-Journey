import os
from dotenv import load_dotenv
load_dotenv()

# from langchain_community.llms import Ollama
from langchain_ollama import OllamaLLM  # modern Ollama
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


os.environ["VOYAGE_AI_API_KEY"] = os.getenv("VOYAGE_AI_API_KEY", "") # alternative for OpenAI Embeddings
# LANGSMITH TRACKING
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "")

# Prompt Template
prompt = ChatPromptTemplate(
    [
        ("system","You are the helpful assistant. Please respond to the question asked"),
        ("user","Question:{question}")
    ]
)

# streamlit framework
st.title("This is my Langchain with LLAMA - 3.2:3b Model")
input_text = st.text_input("What question have you in mind?")

# Ollama llama2 Model
llm = OllamaLLM(model="llama3.2:3b")
output_parser = StrOutputParser()
chain = prompt | llm | output_parser

if input_text:
    st.write(chain.invoke({"question":input_text}))
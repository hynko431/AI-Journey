import os
from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_groq import ChatGroq
from langchain.tools import Tool
from langchain.agents import initialize_agent, AgentType
from langchain.callbacks import StreamlitCallbackHandler

from langchain.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun

## Arxiv and Wikipedia Tools
arxiv_wrapper_arxiv = ArxivAPIWrapper(arxiv_search="",arxiv_exceptions="",top_k_results=3,doc_content_chars_max=300)
arxiv_runnable = ArxivQueryRun(api_wrapper=arxiv_wrapper_arxiv)
arxiv_tool = Tool.from_function(
    func=arxiv_runnable.run,
    name="arxiv_search",
    description="Search arXiv for academic papers; input is a search query string."
)

api_wrapper_wiki = WikipediaAPIWrapper(wiki_client="",top_k_results=3,doc_content_chars_max=300)
wiki_runnable = WikipediaQueryRun(api_wrapper=api_wrapper_wiki)
wiki_tool = Tool.from_function(
    func=wiki_runnable.run,
    name="wikipedia_search",
    description="Search Wikipedia for a summary of a topic."
)

search_runnable = DuckDuckGoSearchRun(name="Search")
search_tool = Tool.from_function(
    func=search_runnable.run,
    name="web_search",
    description="Run a DuckDuckGo web search and return results."
)

st.title("🔍 LangChain - Chat with Search")
"""
In this example we are using `StreamlitCallBackHandler` to display the thoughts and actions of an agent in an interactive Streamlit app.
Try more LangChain 🤝 Streamlit Agent Examples at [github.com/langchain-ai/streamlit-agent](https://github.com/langchain-ai/streamlit-agent)
"""

# Sidebar for settings
st.sidebar.title("Settings")
api_key = st.sidebar.text_input("Enter your Groq API Key",type="password")

if api_key:

    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {"role":"assistant","content":"Hi I'm a ChatBot who can Search Web. How can I help you?"}
        ]

    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

    if prompt:=st.chat_input(placeholder="What is Agentic AI?") :
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.chat_message("user").write(prompt)

        llm = ChatGroq(
            api_key=api_key,
            model="llama-3.3-70b-versatile",
            streaming=True,
            tool_choice="auto" # type: ignore
        )
        tools = [arxiv_tool, wiki_tool, search_tool]

        search_agent = initialize_agent(tools=tools, llm=llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, handling_parsing_errors = True, verbose = True)

        with st.chat_message("assistant"):
            st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=True)
            response = search_agent.run(prompt, callbacks=[st_cb])
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.write(response)

else:
    st.warning("Please enter the GRoq API Key")
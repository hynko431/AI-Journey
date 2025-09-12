import streamlit as st
from pathlib import Path
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
# from langchain.agents import AgentType # no agent type is needed any more
from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.utilities import SQLDatabase
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
from sqlalchemy import create_engine
import sqlite3
from langchain_groq import ChatGroq
from pydantic import SecretStr
from urllib.parse import quote_plus # when we use special characters in the password

st.set_page_config(page_title="LangChain: Chat with SQL DB", page_icon="🦜")
st.title("🦜 LangChain: Chat with SQL DB")

# INJECTION_WARNING = """
#                     SQL agent can be vulnerable with prompt injection. Use DB role with limited permissions.
#                     Read more [here](https://python.langchain.com/docs/security)
#                     """

LOCALDB="USE_LOCALDB"
MYSQL="USE_MYSQL"

radio_opt=["Use SQLLite 3 Database - Student.db", "Connect to You SQL Database"]

selected_opt=st.sidebar.radio(label="Choose the DB which you want to chat", options=radio_opt)

mysql_host = None
mysql_user = None
mysql_password = None
mysql_db = None

if radio_opt.index(selected_opt)==1:
    db_uri=MYSQL
    mysql_host=st.sidebar.text_input("Provide MYSQL Host")
    mysql_user=st.sidebar.text_input("Provide MYSQL User")
    mysql_password=st.sidebar.text_input("MYSQL Password", type="password")
    mysql_db=st.sidebar.text_input("Provide MYSQL DB")

else:
    db_uri=LOCALDB

api_key = st.sidebar.text_input("GROQ API Key", type="password")

if not db_uri:
    st.info("Please enter the database information and uri")

if not api_key:
    st.info("Please provide the GROQ API Key")

#LLM Model
llm = ChatGroq(api_key=SecretStr(api_key),model="llama-3.3-70b-versatile",streaming=True)

@st.cache_resource(ttl=7200)
def configure_db(db_uri,mysql_host=None,mysql_user=None,mysql_password=None,mysql_db=None):
    if db_uri==LOCALDB:
        dbfilepath=(Path(__file__).parent/"student.db").absolute()
        print(dbfilepath)
        creator = lambda: sqlite3.connect(f"{dbfilepath.as_uri()}?mode=ro", uri=True)
        return SQLDatabase(create_engine("sqlite://", creator=creator))
    elif db_uri==MYSQL:
        if not (mysql_host and mysql_user and mysql_password and mysql_db):
            st.error("Please provide all MYSQL connection details.")
            st.stop()
    # Then change the configure_db function's MySQL line to:
    return SQLDatabase(create_engine(f"mysql+mysqlconnector://{mysql_user}:{quote_plus(str(mysql_password))}@{mysql_host}/{mysql_db}"))

if db_uri == MYSQL:
    if not (mysql_host and mysql_user and mysql_password and mysql_db):
        st.info("Please fill in all MySQL connection details in the sidebar.")
        st.stop()
    db = configure_db(db_uri, mysql_host, mysql_user, mysql_password, mysql_db)
else:
    db = configure_db(db_uri)

if db is None:
    st.error("Failed to configure database")
    st.stop()

#ToolKit
toolkit= SQLDatabaseToolkit(db=db,llm=llm)

agent =create_sql_agent(
    llm=llm,
    toolkit=toolkit,
    verbose=True,
    # agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION
)

if "messages" not in st.session_state or st.sidebar.button("Clear message history"):
    st.session_state["messages"] = [{"role":"assistant", "content":"How can I help you?"}]

for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

if user_query := st.chat_input(placeholder="Ask anything from the database"):
    st.session_state.messages.append({"role":"user", "content": user_query})
    st.chat_message("user").write(user_query)

    with st.chat_message("assistant"):
        streamlit_callback = StreamlitCallbackHandler(st.container())
        response = agent.run(user_query, callbacks=[streamlit_callback])
        st.session_state.messages.append({"role":"assistant", "content": response})
        st.write(response)
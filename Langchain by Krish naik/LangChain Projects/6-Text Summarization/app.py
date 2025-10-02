import validators, streamlit as st
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_classic.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from pydantic import SecretStr


# Streamlit App
st.set_page_config(page_title="LangChain: Summarize the TXT from YT or Website", page_icon="🦜")
st.title("🦜 LangChain: Summarize the TXT from YT or Website")
st.subheader('Summarize URL')

# Get Groq API key and URL
with st.sidebar:
    groq_api_key = st.text_input("GROQ API KEY", value='', type='password')

Generic_url = st.text_input('URL', label_visibility="collapsed")

# ✅ FIX 1: Initialize LLM only when API key is available (avoids crash on page load)
prompt_template = """
Provide Summary of the following content in 1000 words
Context: {text}
"""
prompt = PromptTemplate(template=prompt_template, input_variables=['text'])

if st.button("Summarize the Content from YT or Website"):
    if not groq_api_key.strip() or not Generic_url.strip():
        st.error("Please provide the Information")
    elif not validators.url(Generic_url):
        st.error("Please enter valid URL. It can be YT or Website URL")
    else:
        try:
            with st.spinner("Waiting...."):
                # ✅ FIX 1: LLM initialized here so empty API key doesn't crash on load
                llm = ChatGroq(
                    api_key=SecretStr(groq_api_key),
                    model="openai/gpt-oss-120b",   # ✅ FIX 2: use a valid Groq model name
                    streaming=True
                )

                # ✅ FIX 3: add_video_info=False — True causes HTTP 400 via pytube
                # ✅ FIX 4: also handle youtu.be short links
                if "youtube.com" in Generic_url or "youtu.be" in Generic_url:
                    loader = YoutubeLoader.from_youtube_url(
                        Generic_url,
                        add_video_info=False
                    )
                else:
                    loader = UnstructuredURLLoader(
                        urls=[Generic_url],
                        ssl_verify=False,         # ✅ FIX 5: correct param (was ssl_verified)
                        headers={
                            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) "  # ✅ FIX 6: correct header key "User-Agent" (was "User Agent")
                                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                                        "Chrome/116.0.0.0 Safari/537.36"
                        }
                    )

                docs = loader.load()

                # ✅ FIX 7: correct input key is "input_documents" (was "Input Documents")
                chain = load_summarize_chain(llm=llm, chain_type="refine", question_prompt=prompt)
                result = chain.invoke({"input_documents": docs})

                # ✅ FIX 8: extract "output_text" from result dict (chain returns a dict, not a string)
                output_summary = result.get("output_text", str(result))

                st.success("Summary generated successfully!")
                st.write(output_summary)

        except Exception as e:
            st.exception(e)
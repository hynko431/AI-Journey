"""
Streamlit application for summarizing text content from YouTube videos or websites.
Uses LangChain with Groq API for text summarization.

FIXES applied vs original:
- add_video_info=False  → avoids pytube HTTP 400 error
- ssl_verify=False      → correct param name (was ssl_verified)
- pin youtube-transcript-api==0.6.3 to avoid v1.2 breaking changes
"""

import validators
import streamlit as st
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_classic.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from pydantic import SecretStr
from langchain_classic.schema import Document


# Constants
PAGE_TITLE = "LangChain: Summarize Text from YT or Website"
PAGE_ICON = "🦜"
DEFAULT_MODEL = "openai/gpt-oss-120b"  # reliable Groq model
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36"

PROMPT_TEMPLATE = """
Provide a summary of the following content in approximately 1000 words:

Context: {text}
"""


def initialize_llm(api_key: str) -> ChatGroq:
    """Initialize the Groq LLM with the provided API key."""
    return ChatGroq(
        api_key=SecretStr(api_key),
        model=DEFAULT_MODEL,
        streaming=True
    )


def load_documents(url: str) -> list[Document]:
    """
    Load documents from the given URL.

    Args:
        url: The URL to load content from (YouTube or website)

    Returns:
        List of loaded documents

    Fixes:
        - add_video_info=False   → prevents pytube HTTP 400 Bad Request
        - ssl_verify=False       → correct kwarg name (not ssl_verified)
    """
    if "youtube.com" in url or "youtu.be" in url:
        loader = YoutubeLoader.from_youtube_url(
            url,
            add_video_info=False   # ✅ FIX: True causes HTTP 400 via pytube
        )
    else:
        loader = UnstructuredURLLoader(
            urls=[url],
            ssl_verify=False,      # ✅ FIX: correct param name (was ssl_verified)
            headers={"User-Agent": USER_AGENT}
        )

    return loader.load()


def summarize_content(docs: list[Document], llm: ChatGroq) -> str:
    """
    Summarize the provided documents using the LLM.

    Args:
        docs: List of documents to summarize
        llm: The language model to use

    Returns:
        The summarized text
    """
    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["text"]
    )

    chain = load_summarize_chain(
        llm=llm,
        chain_type="refine",
        question_prompt=prompt,   # initial prompt (first chunk)
        refine_prompt=PromptTemplate(
            input_variables=["existing_answer", "text"],
            template="""
You are refining an existing summary with additional context.

Existing summary:
{existing_answer}

New context:
{text}

Refine the summary above using the new context (only if useful).
If the new context isn't helpful, return the original summary unchanged.
"""
        )
    )

    result = chain.invoke({"input_documents": docs})
    return result.get("output_text", str(result))


def validate_inputs(api_key: str, url: str) -> tuple[bool, str]:
    """
    Validate user inputs.

    Args:
        api_key: The Groq API key
        url: The URL to summarize

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not api_key.strip():
        return False, "Please provide a Groq API key."

    if not url.strip():
        return False, "Please provide a URL."

    if not validators.url(url):
        return False, "Please enter a valid URL. It can be a YouTube or website URL."

    return True, ""


def main():
    """Main Streamlit application."""
    # Page configuration
    st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON)
    st.title(f"{PAGE_ICON} {PAGE_TITLE}")
    st.subheader("Summarize URL")

    # Sidebar for API key input
    with st.sidebar:
        groq_api_key = st.text_input(
            "GROQ API KEY",
            value="",
            type="password",
            help="Enter your Groq API key here"
        )

    # Main content
    generic_url = st.text_input(
        "URL",
        label_visibility="collapsed",
        placeholder="Enter YouTube or website URL here..."
    )

    # Summarize button
    if st.button("Summarize Content", type="primary"):
        is_valid, error_message = validate_inputs(groq_api_key, generic_url)

        if not is_valid:
            st.error(error_message)
            return

        try:
            with st.spinner("Loading and summarizing content... This may take a moment."):
                # Initialize LLM after validation
                llm = initialize_llm(groq_api_key)

                # Load documents
                docs = load_documents(generic_url)

                if not docs:
                    st.warning("No content could be extracted from the provided URL.")
                    return

                # Generate summary
                output_summary = summarize_content(docs, llm)

                st.success("Summary generated successfully!")
                st.markdown("### Summary")
                st.write(output_summary)

                # Display metadata if available
                if hasattr(docs[0], 'metadata') and docs[0].metadata:
                    with st.expander("Source Metadata"):
                        st.json(docs[0].metadata)

        except Exception as e:
            st.exception(e)
            st.info("Please check that your API key is valid and the URL is accessible.")


if __name__ == "__main__":
    main()
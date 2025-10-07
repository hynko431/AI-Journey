import validators, streamlit as st
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_classic.prompts import PromptTemplate
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from langchain_core.language_models.llms import LLM
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from huggingface_hub import InferenceClient
from typing import Optional, List, Any
import os
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# DEFINITIVE MODEL RESEARCH — What is actually free & working
# ============================================================
#
# ❌ google/flan-t5-large  → "not deployed by any Inference Provider" → 404
# ❌ google/flan-t5-xl     → "not deployed by any Inference Provider" → 404
# ❌ google/flan-t5-base   → "not deployed by any Inference Provider" → 404
# ❌ TinyLlama             → "not deployed by any Inference Provider" → 404
# ❌ HuggingFaceEndpoint   → hardcodes text_generation() → StopIteration
# ❌ InferenceClient.text2text_generation() → removed in huggingface_hub >= 0.28
# ❌ requests to router URL for flan-t5    → 404 Not Found
#
# ✅ facebook/bart-large-cnn via InferenceClient.summarization()
#    → Confirmed CPU-free on hf-inference
#    → Confirmed working (explicitly listed in HF official docs)
#    → ~100 words per chunk output
#
# STRATEGY FOR 1000 WORDS — Map-Reduce with BART:
#
#   The key insight: BART outputs ~100 words per chunk call.
#   So 10 chunks × ~100 words = ~1000 words total.
#
#   MAP stage  : BartLLM calls client.summarization() per chunk → ~100 words each
#   REDUCE stage: PassthroughLLM just concatenates all chunk summaries → ~1000 words
#
#   This gives us the EXACT LangChain flow requested:
#   prompt → PromptTemplate → docs.load() → load_summarize_chain
#           → chain.invoke() → result["output_text"] → st.markdown()
# ============================================================

MAP_MODEL = "facebook/bart-large-cnn"   # Only confirmed free+working model


class BartLLM(LLM):
    """
    Map-stage LLM: calls InferenceClient.summarization() per chunk.
    Produces ~100 words per chunk. 10 chunks → ~1000 words total.
    Only confirmed free method on hf-inference as of 2025.
    """
    hf_api_key: str

    @property
    def _llm_type(self) -> str:
        return "bart-hf-inference"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs,
    ) -> str:
        # Extract actual content from the PromptTemplate-formatted prompt
        # map_prompt formats as: "Write a summary...\nContent: <text>\nSummary:"
        if "Content:" in prompt:
            text = prompt.split("Content:", 1)[-1]
        elif "Context:" in prompt:
            text = prompt.split("Context:", 1)[-1]
        else:
            text = prompt

        # Strip trailing prompt labels like "Summary:" or "Detailed Summary:"
        for label in ["Summary:", "Detailed Summary:"]:
            if label in text:
                text = text.split(label)[0]

        text = text.strip()

        # BART hard limit: 1024 tokens ≈ 1800 chars max
        text = text[:1800]

        if not text:
            return ""

        client = InferenceClient(
            provider="hf-inference",
            api_key=self.hf_api_key,
        )
        output = client.summarization(
            text,
            model=MAP_MODEL,
            truncation="only_first",    # safety fallback for token overflow
        )
        return output.summary_text if hasattr(output, "summary_text") else str(output)


class PassthroughLLM(LLM):
    """
    Reduce-stage LLM: does NOT compress further.
    Just returns all chunk summaries concatenated → preserves ~1000 words.

    Why: if we ran BART again on the combined summaries, it would
    compress back down to ~100 words, defeating the entire purpose.
    """
    @property
    def _llm_type(self) -> str:
        return "passthrough"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs,
    ) -> str:
        # combine_prompt formats as:
        # "You are given summaries...\nSummaries: <all chunk summaries>\nDetailed Summary:"
        # Extract just the chunk summaries
        if "Summaries:" in prompt:
            text = prompt.split("Summaries:", 1)[-1]
        else:
            text = prompt

        # Strip trailing label
        if "Detailed Summary:" in text:
            text = text.split("Detailed Summary:")[0]

        return text.strip()


# ── Streamlit App ──────────────────────────────────────────────
st.set_page_config(
    page_title="LangChain: Summarize the TXT from YT or Website",
    page_icon="🦜"
)
st.title("🦜 LangChain: Summarize the TXT from YT or Website")
st.subheader("Summarize URL")

with st.sidebar:
    hf_api_key = st.text_input("HuggingFace API Token", value="", type="password")
    st.caption("Get your free token at huggingface.co/settings/tokens")
    st.markdown("---")
    st.markdown("**Model:** `facebook/bart-large-cnn`")
    st.markdown("**Method:** Map-Reduce (BART × chunks)")
    st.markdown("**Provider:** `hf-inference` CPU · ✅ Free")
    st.markdown("**Output:** ~100 words × chunks ≈ 1000 words")

Generic_url = st.text_input(
    "URL",
    label_visibility="collapsed",
    placeholder="Paste a YouTube or Website URL here..."
)

# ── Prompts ────────────────────────────────────────────────────
# Map prompt — each chunk gets summarized individually
map_prompt_template = """Write a concise summary of the following content in 1000 words:

Content: {text}

Summary:"""
map_prompt = PromptTemplate(template=map_prompt_template, input_variables=["text"])

# Combine prompt — passthrough: just collects all chunk summaries
combine_prompt_template = """You are given summaries from different sections of a document.
Combine them into one complete summary:

Summaries: {text}

Detailed Summary:"""
combine_prompt = PromptTemplate(template=combine_prompt_template, input_variables=["text"])


# ── Main button ────────────────────────────────────────────────
if st.button("Summarize the Content from YT or Website"):

    if not hf_api_key.strip() or not Generic_url.strip():
        st.error("Please provide the Information")
    elif not validators.url(Generic_url):
        st.error("Please enter valid URL. It can be YT or Website URL")
    else:
        try:
            # ── Step 1: Load documents ─────────────────────────
            with st.spinner("Loading content from URL..."):
                if "youtube.com" in Generic_url or "youtu.be" in Generic_url:
                    loader = YoutubeLoader.from_youtube_url(
                        Generic_url,
                        add_video_info=False    # True → HTTP 400 via pytube
                    )
                else:
                    loader = UnstructuredURLLoader(
                        urls=[Generic_url],
                        ssl_verify=False,
                        headers={
                            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) "
                                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                                        "Chrome/116.0.0.0 Safari/537.36"
                        }
                    )
                docs = loader.load()

                if not docs or not docs[0].page_content.strip():
                    st.error("Could not extract content. Please try another URL.")
                    st.stop()

            # ── Step 2: Split into chunks ──────────────────────
            # Target: ~10 chunks × ~100 BART words = ~1000 words
            # chunk_size=1500 chars → ~1 BART summary per chunk
            with st.spinner("Splitting document into chunks..."):
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1500,
                    chunk_overlap=150
                )
                split_docs = splitter.split_documents(docs)
                st.info(
                    f"📄 Split into **{len(split_docs)} chunks** "
                    f"→ target ~**{len(split_docs) * 100} words**"
                )

            # ── Step 3: Init LLMs ──────────────────────────────
            # LLMs init here (inside button) so fresh API key is always used
            map_llm = BartLLM(hf_api_key=hf_api_key)        # map:    BART per chunk
            reduce_llm = PassthroughLLM()                    # reduce: concat summaries

            # ── Step 4: Build chain ────────────────────────────
            chain = load_summarize_chain(
                llm=map_llm,
                reduce_llm=reduce_llm,
                chain_type="map_reduce",
                map_prompt=map_prompt,
                combine_prompt=combine_prompt,
                verbose=False,
            )

            # ── Step 5: Invoke chain ───────────────────────────
            with st.spinner(
                f"Summarizing {len(split_docs)} chunks with BART... "
                "(~10 seconds per chunk)"
            ):
                result = chain.invoke({"input_documents": split_docs})

            # ── Step 6: Display output ─────────────────────────
            output_summary = result.get("output_text", str(result))

            st.success("✅ Summary generated successfully!")
            st.markdown(output_summary)
            st.caption(f"📊 Word count: **{len(output_summary.split())} words**")

        except Exception as e:
            st.exception(e)
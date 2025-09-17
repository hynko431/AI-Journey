"""
Improved HuggingFace X LangChain Summarization App.

Refactorings and improvements:
- Type hints for better code clarity
- Constants for magic numbers
- Smart text truncation (word-aware)
- Retry logic with exponential backoff
- Comprehensive error handling
- Logging for debugging
- Caching for repeated URLs
- Resource cleanup
- Input validation/sanitization
- Configuration management
"""

import validators
import streamlit as st
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from huggingface_hub import InferenceClient
import os
import re
import logging
from typing import List, Optional, Union, Literal
from dataclasses import dataclass
from functools import wraps
import time
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class Config:
    """Application configuration constants."""
    # Model settings
    MODEL_NAME: str = "facebook/bart-large-cnn"
    MAX_INPUT_LENGTH: int = 4000
    MAX_SUMMARY_LENGTH: int = 250
    MIN_SUMMARY_LENGTH: int = 50
    
    # API settings
    MAX_RETRIES: int = 3
    RETRY_DELAY: float = 1.0  # Initial delay in seconds
    PROVIDER: Literal["hf-inference"] = "hf-inference"
    
    # UI settings
    PAGE_TITLE: str = "LangChain: Summarize Text from YT or Website"
    PAGE_ICON: str = "🦜"


CONFIG = Config()


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def truncate_text_smart(text: str, max_length: int, ellipsis: str = "...") -> str:
    """
    Truncate text to max_length without cutting words.
    
    Args:
        text: Input text to truncate
        max_length: Maximum character length
        ellipsis: String to append if truncated
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    
    # Find the last space before max_length
    truncated = text[:max_length]
    last_space = truncated.rfind(' ')
    
    if last_space > 0:
        truncated = truncated[:last_space]
    
    return truncated + ellipsis


def sanitize_text(text: str) -> str:
    """
    Clean and normalize extracted text.
    
    Args:
        text: Raw extracted text
        
    Returns:
        Cleaned text
    """
    # Remove excessive whitespace
    text = ' '.join(text.split())
    # Remove control characters except newlines
    text = ''.join(char for char in text if char == '\n' or ord(char) >= 32)
    return text.strip()


def retry_with_backoff(max_retries: int = CONFIG.MAX_RETRIES, 
                    initial_delay: float = CONFIG.RETRY_DELAY):
    """
    Decorator for retrying functions with exponential backoff.
    
    Args:
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay between retries (doubles each time)
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            delay = initial_delay
            last_exception = None
            
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    # Check if it's a rate limit error (429)
                    response = getattr(e, 'response', None)
                    if response is not None and getattr(response, 'status_code', None) == 429:
                        logger.warning(f"Rate limit hit on attempt {attempt + 1}: {e}")
                        if attempt < max_retries - 1:
                            time.sleep(delay)
                            delay *= 2
                        else:
                            raise
                    else:
                        logger.error(f"Inference error on attempt {attempt + 1}: {e}")
                        raise
            
            if last_exception is not None:
                raise last_exception
            raise RuntimeError("Max retries exceeded")
        return wrapper
    return decorator


# ============================================================
# CONTENT LOADING
# ============================================================

class ContentLoader:
    """Handles loading content from various URL types."""
    
    YOUTUBE_PATTERNS = [
        r'youtube\.com',
        r'youtu\.be',
        r'youtube-nocookie\.com'
    ]
    
    @classmethod
    def is_youtube_url(cls, url: str) -> bool:
        """Check if URL is a YouTube link."""
        return any(re.search(pattern, url.lower()) for pattern in cls.YOUTUBE_PATTERNS)
    
    @staticmethod
    def load_youtube(url: str) -> List:
        """Load content from YouTube URL."""
        loader = YoutubeLoader.from_youtube_url(
            url,
            add_video_info=False,  # True causes HTTP 400 via pytube
            language=["en"],       # Prefer English transcripts
            translation=None
        )
        return loader.load()
    
    @staticmethod
    def load_website(url: str) -> List:
        """Load content from generic website URL."""
        loader = UnstructuredURLLoader(
            urls=[url],
            ssl_verify=False,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/116.0.0.0 Safari/537.36"
                ),
                "Accept": (
                    "text/html,application/xhtml+xml,application/xml;"
                    "q=0.9,image/webp,*/*;q=0.8"
                ),
                "Accept-Language": "en-US,en;q=0.5",
            }
        )
        return loader.load()
    
    @classmethod
    def load(cls, url: str) -> List:
        """
        Load content from URL based on type.
        
        Args:
            url: Target URL
            
        Returns:
            List of loaded documents
            
        Raises:
            ValueError: If URL type cannot be determined
        """
        if cls.is_youtube_url(url):
            logger.info(f"Loading YouTube content from: {url}")
            return cls.load_youtube(url)
        else:
            logger.info(f"Loading website content from: {url}")
            return cls.load_website(url)


# ============================================================
# SUMMARIZATION
# ============================================================

class Summarizer:
    """HuggingFace summarization with retry logic."""
    
    def __init__(self, api_key: str):
        """
        Initialize summarizer with API credentials.
        
        Args:
            api_key: HuggingFace API token
        """
        self.client = InferenceClient(
            provider=CONFIG.PROVIDER,
            api_key=api_key,
        )
    
    @retry_with_backoff()
    def summarize(self, text: str) -> str:
        """
        Summarize text using HuggingFace Inference API.
        
        Args:
            text: Text to summarize
            
        Returns:
            Generated summary
            
        Raises:
            InferenceError: If API call fails after retries
        """
        output = self.client.summarization(
            text,
            model=CONFIG.MODEL_NAME,
        )
        
        return output.summary_text if hasattr(output, "summary_text") else str(output)
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - cleanup if needed."""
        pass


# ============================================================
# STREAMLIT APP
# ============================================================

def init_session_state():
    """Initialize Streamlit session state variables."""
    if 'url_cache' not in st.session_state:
        st.session_state.url_cache = {}


def get_api_key() -> Optional[str]:
    """
    Get API key from environment or user input.
    
    Returns:
        API key or None if not provided
    """
    # First check environment variable
    env_key = os.getenv("HUGGINGFACE_API_KEY") or os.getenv("HF_API_KEY")
    if env_key:
        return env_key
    
    # Fall back to user input
    return st.session_state.get('hf_api_key', '')


def render_sidebar():
    """Render the sidebar with configuration info."""
    with st.sidebar:
        # API Key input (only shown if not in env)
        env_key = os.getenv("HUGGINGFACE_API_KEY") or os.getenv("HF_API_KEY")
        if not env_key:
            api_key = st.text_input(
                "HuggingFace API Token",
                value="",
                type="password",
                key="hf_api_key"
            )
            st.caption("Get your free token at huggingface.co/settings/tokens")
        else:
            st.success("✅ API Key loaded from environment")
        
        st.markdown("---")
        st.markdown(f"**Model:** `{CONFIG.MODEL_NAME}`")
        st.markdown("**Task:** Summarization (Encoder-Decoder)")
        st.markdown(f"**Provider:** `{CONFIG.PROVIDER}` CPU · ✅ Free")
        st.markdown("**Method:** `InferenceClient.summarization()`")
        st.markdown("---")
        st.markdown("**Features:**")
        st.markdown("- Smart text truncation")
        st.markdown("- Retry with backoff")
        st.markdown("- Error recovery")
        st.markdown("- URL caching")


def validate_inputs(url: str, api_key: Optional[str]) -> tuple[bool, Optional[str]]:
    """
    Validate user inputs.
    
    Args:
        url: Input URL
        api_key: API key
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not api_key or not api_key.strip():
        return False, "Please provide a HuggingFace API Token."
    
    if not url or not url.strip():
        return False, "Please provide a URL."
    
    if not validators.url(url):
        return False, "Please enter a valid URL (YouTube or Website)."
    
    return True, None


@st.cache_data(ttl=3600, show_spinner=False)
def load_content_cached(url: str) -> tuple[Optional[str], Optional[str]]:
    """
    Load and cache content from URL.
    
    Args:
        url: Target URL
        
    Returns:
        Tuple of (content, error_message)
    """
    try:
        docs = ContentLoader.load(url)
        
        if not docs or not docs[0].page_content.strip():
            return None, "Could not extract content from the URL. Please try another."
        
        # Combine and sanitize
        full_text = " ".join(doc.page_content for doc in docs)
        full_text = sanitize_text(full_text)
        
        return full_text, None
        
    except Exception as e:
        logger.exception("Content loading failed")
        return None, f"Failed to load content: {str(e)}"


def main():
    """Main application entry point."""
    # Page config
    st.set_page_config(
        page_title=CONFIG.PAGE_TITLE,
        page_icon=CONFIG.PAGE_ICON
    )
    
    st.title(f"{CONFIG.PAGE_ICON} {CONFIG.PAGE_TITLE}")
    st.subheader("Summarize URL")
    
    # Initialize
    init_session_state()
    render_sidebar()
    
    # URL input
    url = st.text_input(
        "URL",
        label_visibility="collapsed",
        placeholder="Paste a YouTube or Website URL here...",
        key="url_input"
    )
    
    # Process button
    if st.button("Summarize the Content from YT or Website", type="primary"):
        api_key = get_api_key()
        
        # Validate inputs
        is_valid, error = validate_inputs(url, api_key)
        if not is_valid:
            st.error(error)
            return
        
        # Process with progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Step 1: Load content
            status_text.text("📥 Loading content...")
            progress_bar.progress(25)
            
            full_text, error = load_content_cached(url)
            if error:
                st.error(error)
                return
            
            # Add null check for full_text
            if full_text is None:
                st.error("Failed to load content from the URL.")
                return
            
            logger.info(f"Loaded {len(full_text)} characters of content")
            
            # Step 2: Preprocess
            status_text.text("🧹 Preprocessing text...")
            progress_bar.progress(50)
            
            original_length = len(full_text)
            full_text = truncate_text_smart(full_text, CONFIG.MAX_INPUT_LENGTH)
            truncation_ratio = len(full_text) / original_length if original_length > 0 else 1.0
            
            logger.info(f"Text truncated from {original_length} to {len(full_text)} chars "
                    f"({truncation_ratio:.1%} retained)")
            
            # Step 3: Summarize
            status_text.text("🤖 Generating summary...")
            progress_bar.progress(75)
            
            # Ensure api_key is not None before passing to Summarizer
            if api_key is None:
                st.error("API key is required.")
                return
            
            with Summarizer(api_key) as summarizer:
                summary = summarizer.summarize(full_text)
            
            # Step 4: Display results
            progress_bar.progress(100)
            status_text.empty()
            
            # Results
            st.success("✅ Summary generated successfully!")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Original Length", f"{original_length:,} chars")
            with col2:
                st.metric("Processed Length", f"{len(full_text):,} chars")
            
            st.divider()
            st.markdown("### 📝 Summary")
            st.write(summary)
            
            # Show stats
            with st.expander("📊 Processing Details"):
                st.json({
                    "model": CONFIG.MODEL_NAME,
                    "input_tokens": len(full_text) // 4,  # Rough estimate
                    "max_output": CONFIG.MAX_SUMMARY_LENGTH,
                    "min_output": CONFIG.MIN_SUMMARY_LENGTH,
                    "truncation_applied": truncation_ratio < 1.0,
                    "retention_ratio": f"{truncation_ratio:.1%}"
                })
            
        except Exception as e:
            # Check if it's a rate limit error (429)
            response = getattr(e, 'response', None)
            if response is not None and getattr(response, 'status_code', None) == 429:
                st.error("⏱️ Rate limit exceeded. Please wait a moment and try again.")
            else:
                st.error(f"❌ An unexpected error occurred: {str(e)}")
        finally:
            progress_bar.empty()


if __name__ == "__main__":
    main()
import re
import base64
import streamlit as st
from openai import OpenAI, RateLimitError, APIStatusError
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from pydantic import SecretStr
from langchain_core.prompts import PromptTemplate
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_classic.chains import LLMMathChain
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
from langchain_classic.agents import AgentType, initialize_agent, Tool
import wikipedia

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="MathGPT", page_icon="∑", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #0f0f11;
    color: #e8e8f0;
}
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stSidebar"] { background: #16161a; border-right: 1px solid #2a2a35; }
[data-testid="stSidebar"] * { font-family: 'Syne', sans-serif !important; }

.title-bar { display:flex; align-items:center; gap:12px; padding:18px 0 6px 0; border-bottom:1px solid #2a2a35; margin-bottom:16px; }
.title-bar h1 { font-family:'Syne',sans-serif; font-weight:800; font-size:1.7rem; margin:0; background:linear-gradient(90deg,#a78bfa,#60a5fa); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.title-bar .subtitle { font-size:0.78rem; color:#6b6b80; margin:0; }

.msg-row { display:flex; gap:12px; margin-bottom:18px; align-items:flex-start; }
.msg-row.user { flex-direction:row-reverse; }
.avatar { width:34px; height:34px; border-radius:10px; display:flex; align-items:center; justify-content:center; font-size:1rem; flex-shrink:0; font-weight:600; }
.avatar.user { background:linear-gradient(135deg,#a78bfa,#60a5fa); color:#fff; }
.avatar.assistant { background:#1e1e2e; border:1px solid #3a3a50; color:#a78bfa; }
.bubble { max-width:72%; padding:12px 16px; border-radius:14px; font-size:0.92rem; line-height:1.65; white-space:pre-wrap; word-break:break-word; }
.bubble.user { background:linear-gradient(135deg,#2d2060,#1a2f55); border:1px solid #3d2f80; border-top-right-radius:4px; text-align:right; }
.bubble.assistant { background:#16161e; border:1px solid #2a2a3a; border-top-left-radius:4px; }
.think-box { background:#0d0d14; border-left:3px solid #a78bfa; border-radius:6px; padding:10px 14px; font-family:'JetBrains Mono',monospace; font-size:0.78rem; color:#8888aa; white-space:pre-wrap; margin-top:8px; max-height:320px; overflow-y:auto; }

.model-badge { display:inline-block; background:#1a1a25; border:1px solid #3a3a50; border-radius:20px; padding:3px 10px; font-size:0.72rem; color:#7070a0; font-family:'JetBrains Mono',monospace; }
.active-badge { border-color:#a78bfa; color:#a78bfa; }
.fallback-badge { border-color:#f59e0b; color:#f59e0b; }
.groq-badge { border-color:#60a5fa; color:#60a5fa; }

div.stButton > button { background:linear-gradient(135deg,#7c3aed,#2563eb); color:white; border:none; border-radius:10px; padding:8px 20px; font-family:'Syne',sans-serif; font-weight:600; font-size:0.88rem; transition:opacity 0.2s; }
div.stButton > button:hover { opacity:0.85; }
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input { background:#16161e !important; border:1px solid #2a2a3a !important; border-radius:12px !important; color:#e8e8f0 !important; font-family:'Syne',sans-serif !important; }
[data-testid="stExpander"] { background:#13131a; border:1px solid #2a2a3a; border-radius:10px; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ∑ MathGPT")
    st.markdown("---")
    groq_api_key = st.text_input("GROQ API KEY", type="password", placeholder="gsk_...")
    openrouter_api_key = st.text_input(
        "OPENROUTER API KEY",
        type="password",
        placeholder="sk-or-...",
        help="Free at openrouter.ai — powers reasoning + vision models",
    )
    st.markdown("---")
    st.markdown("**Fallback chain (reasoning):**")
    st.markdown('<span class="model-badge active-badge">① deepseek/deepseek-r1:free</span>', unsafe_allow_html=True)
    st.markdown('<span class="model-badge fallback-badge">② qwen/qwq-32b:free</span>', unsafe_allow_html=True)
    st.markdown('<span class="model-badge groq-badge">③ groq: qwen/qwen3-32b</span>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**Other models:**")
    st.markdown('<span class="model-badge">llama-3.3-70b (math chain)</span>', unsafe_allow_html=True)
    st.markdown('<span class="model-badge">qwen2.5-vl-72b (vision)</span>', unsafe_allow_html=True)

    # Live status indicator
    if "active_model" in st.session_state:
        st.markdown("---")
        st.markdown(f"**Last used:** `{st.session_state['active_model']}`")

    st.markdown("---")
    if st.button("Clear chat"):
        for k in ["messages", "think_log", "active_model"]:
            st.session_state.pop(k, None)
        st.rerun()

if not groq_api_key and not openrouter_api_key:
    st.markdown('<div class="title-bar"><h1>∑ MathGPT</h1><p class="subtitle">Add at least one API key in the sidebar to begin</p></div>', unsafe_allow_html=True)
    st.stop()


# ── Helpers ────────────────────────────────────────────────────────────────────
def sanitize(text: str) -> str:
    return text.encode("ascii", errors="ignore").decode("ascii")

def image_to_data_uri(image_bytes: bytes, media_type: str) -> str:
    b64 = base64.standard_b64encode(image_bytes).decode("utf-8")
    return f"data:{media_type};base64,{b64}"


# ── Thinking tag extractor ─────────────────────────────────────────────────────
def extract_think_and_answer(text: str):
    match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    if match:
        return match.group(1).strip(), re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return None, text.strip()


# ── ThinkAware wrapper for OpenAI-compatible LLMs (OpenRouter) ─────────────────
class ThinkAwareChatOpenAI(ChatOpenAI):
    """ChatOpenAI wrapper that strips <think> blocks and logs them for UI display."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        result: ChatResult = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        cleaned = []
        for gen in result.generations:
            msg = gen.message
            content_str = msg.content if isinstance(msg.content, str) else str(msg.content)
            thinking, clean_content = extract_think_and_answer(content_str)
            if thinking:
                st.session_state.setdefault("think_log", []).append(thinking)
            new_msg = msg.__class__(content=clean_content, additional_kwargs=msg.additional_kwargs)
            cleaned.append(ChatGeneration(message=new_msg))
        return ChatResult(generations=cleaned, llm_output=result.llm_output)


# ── ThinkAware wrapper for Groq ────────────────────────────────────────────────
class ThinkAwareGroq(ChatGroq):
    """ChatGroq wrapper that strips <think> blocks and logs them for UI display."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        result: ChatResult = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        cleaned = []
        for gen in result.generations:
            msg = gen.message
            content_str = msg.content if isinstance(msg.content, str) else str(msg.content)
            thinking, clean_content = extract_think_and_answer(content_str)
            if thinking:
                st.session_state.setdefault("think_log", []).append(thinking)
            new_msg = msg.__class__(content=clean_content, additional_kwargs=msg.additional_kwargs)
            cleaned.append(ChatGeneration(message=new_msg))
        return ChatResult(generations=cleaned, llm_output=result.llm_output)


# ── Fallback LLM builder ───────────────────────────────────────────────────────
#
# Priority:
#   1. deepseek/deepseek-r1:free   (OpenRouter) — best free math reasoning
#   2. qwen/qwq-32b:free           (OpenRouter) — excellent math, think tags
#   3. qwen/qwen3-32b              (Groq)        — fast fallback, think tags
#
# Each model is tried in order. On any API / rate-limit error the next is used.
# A status banner in the UI shows which model is active.

REASONING_MODELS = [
    {
        "name": "deepseek/deepseek-r1:free",
        "provider": "openrouter",
        "label": "DeepSeek-R1 (OpenRouter free)",
        "badge": "active-badge",
    },
    {
        "name": "qwen/qwq-32b:free",
        "provider": "openrouter",
        "label": "QwQ-32B (OpenRouter free)",
        "badge": "fallback-badge",
    },
    {
        "name": "qwen/qwen3-32b",
        "provider": "groq",
        "label": "Qwen3-32B (Groq fallback)",
        "badge": "groq-badge",
    },
]


def build_llm(model_cfg: dict) -> BaseChatModel:
    if model_cfg["provider"] == "openrouter":
        return ThinkAwareChatOpenAI(
            model=model_cfg["name"],
            api_key=SecretStr(openrouter_api_key) or SecretStr("no-key"),
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://mathgpt.app",
                "X-Title": "MathGPT",
            },
        )
    else:  # groq
        return ThinkAwareGroq(
            model=model_cfg["name"],
            api_key=SecretStr(sanitize(groq_api_key or "no-key")),
        )  # type: ignore


class FallbackReasoningLLM(BaseChatModel):
    """
    Tries each model in REASONING_MODELS in order.
    On RateLimitError or APIStatusError (529 overloaded etc.) moves to next.
    Updates st.session_state['active_model'] with whichever succeeds.
    """

    @property
    def _llm_type(self) -> str:
        return "fallback-reasoning"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        errors = []
        for cfg in REASONING_MODELS:
            # Skip OpenRouter models if no key provided
            if cfg["provider"] == "openrouter" and not openrouter_api_key:
                continue
            # Skip Groq models if no key provided
            if cfg["provider"] == "groq" and not groq_api_key:
                continue
            try:
                llm = build_llm(cfg)
                result = llm._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                st.session_state["active_model"] = cfg["label"]
                return result
            except (RateLimitError, APIStatusError) as e:
                errors.append(f"{cfg['label']}: {type(e).__name__}")
                continue
            except Exception as e:
                err_str = str(e).lower()
                # Treat overload / quota errors as recoverable
                if any(k in err_str for k in ["rate", "limit", "quota", "overload", "529", "503", "capacity"]):
                    errors.append(f"{cfg['label']}: {type(e).__name__} - {str(e)[:80]}")
                    continue
                raise  # Re-raise unexpected errors immediately

        raise RuntimeError(
            f"All reasoning models failed. Errors:\n" + "\n".join(errors)
        )


# ── Image extraction via Qwen2.5-VL-72B (OpenRouter free) ─────────────────────
def query_qwen_vl(image_bytes: bytes, media_type: str, user_text: str) -> str:
    from openai.types.chat import ChatCompletionUserMessageParam
    
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=openrouter_api_key)
    data_uri = image_to_data_uri(image_bytes, media_type)
    user_content = [{"type": "image_url", "image_url": {"url": data_uri}}]
    prompt_text = (
        "Extract the math/physics question from this image exactly as written. "
        "Express all equations in LaTeX. Include all answer choices if present. "
        "Output only the problem text."
    )
    if user_text.strip():
        prompt_text = f"User note: {user_text}\n\n{prompt_text}"
    user_content.append({"type": "text", "text": prompt_text})

    message = {"role": "user", "content": user_content}  # type: ignore
    response = client.chat.completions.create(  
        model="qwen/qwen2.5-vl-72b-instruct:free",
        messages=[message], # type: ignore
        max_tokens=1024,
    )
    return response.choices[0].message.content or ""


# ── LLM instances ──────────────────────────────────────────────────────────────
reasoning_llm = FallbackReasoningLLM()

# LLMMathChain needs a clean (non-thinking) LLM — always use Groq llama
if groq_api_key:
    math_llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=sanitize(groq_api_key))  # type: ignore
else:
    # Fallback: use a non-thinking OpenRouter model for math chain
    math_llm = ChatOpenAI(
        model="meta-llama/llama-3.3-70b-instruct:free",
        api_key=SecretStr(openrouter_api_key),
        base_url="https://openrouter.ai/api/v1",
    )


# ── Tools ──────────────────────────────────────────────────────────────────────
wikipedia_tool = Tool(
    name="Wikipedia",
    func=WikipediaAPIWrapper(wiki_client=wikipedia).run,
    description="Search for information on various topics.",
)

math_chain = LLMMathChain.from_llm(llm=math_llm, verbose=True)
calculator = Tool(
    name="Calculator",
    func=math_chain.run,
    description="Evaluates numeric math expressions only. E.g. '2000 / 40' or '5 + 12 + 50'.",
)

prompt = PromptTemplate(
    input_variables=["question"],
    template=(
        "You are an expert mathematics and physics tutor. "
        "Solve the following problem step by step with full detailed explanations. "
        "Interpret any LaTeX equations correctly. Show all working.\n\n"
        "Problem:\n{question}\n\nSolution:"
    ),
)
reasoning_chain = prompt | reasoning_llm
reasoning_tool = Tool(
    name="Reasoning",
    func=lambda q: reasoning_chain.invoke({"question": q}).content,
    description=(
        "Solves algebra, calculus, differential equations, complex numbers, "
        "exact equations, power/energy, and physics. Accepts LaTeX input."
    ),
)

assistant_agent = initialize_agent(
    tools=[wikipedia_tool, calculator, reasoning_tool],
    llm=reasoning_llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    handle_parsing_errors=True,
)


# ── Session state ──────────────────────────────────────────────────────────────
st.session_state.setdefault("messages", [])
st.session_state.setdefault("think_log", [])

# ── Title bar ──────────────────────────────────────────────────────────────────
active = st.session_state.get("active_model", "")
subtitle = f"Active: {active}" if active else "Ask anything — text, equations, or images"
st.markdown(f"""
<div class="title-bar">
    <h1>∑ MathGPT</h1>
    <p class="subtitle">{subtitle}</p>
</div>
""", unsafe_allow_html=True)

# ── Chat history ───────────────────────────────────────────────────────────────
for entry in st.session_state["messages"]:
    role = entry["role"]
    if role == "user":
        content_html = entry.get("text", "").replace("\n", "<br>")
        if entry.get("image_b64"):
            content_html += f'<br><img src="{entry["image_b64"]}" style="max-width:380px;border-radius:10px;margin-top:8px"/>'
        st.markdown(f"""
        <div class="msg-row user">
            <div class="avatar user">You</div>
            <div class="bubble user">{content_html}</div>
        </div>""", unsafe_allow_html=True)
    else:
        answer_text = entry.get("text", "").replace("\n", "<br>")
        model_used = entry.get("model_used", "")
        badge = entry.get("badge", "active-badge")
        st.markdown(f"""
        <div class="msg-row assistant">
            <div class="avatar assistant">∑</div>
            <div class="bubble assistant">
                {f'<span class="model-badge {badge}" style="margin-bottom:6px;display:inline-block">{model_used}</span><br>' if model_used else ""}
                {answer_text}
            </div>
        </div>""", unsafe_allow_html=True)
        if entry.get("thinking"):
            with st.expander("View thinking process", expanded=False):
                for i, t in enumerate(entry["thinking"], 1):
                    st.markdown(f"**Step {i}:**")
                    st.markdown(f'<div class="think-box">{t}</div>', unsafe_allow_html=True)

# ── Input area ─────────────────────────────────────────────────────────────────
st.markdown("---")
col_input, col_img = st.columns([4, 1])
with col_input:
    user_text = st.text_area(
        "Message",
        placeholder="Type a question, paste LaTeX (e.g. \\frac{dy}{dx}), or attach an image...",
        height=100,
        label_visibility="collapsed",
        key="chat_input",
    )
with col_img:
    uploaded_img = st.file_uploader(
        "Attach image",
        type=["png", "jpg", "jpeg", "webp"],
        label_visibility="visible",
        key="chat_image",
    )
    if uploaded_img:
        st.image(uploaded_img, width=90)

send = st.button("Send ➤", type="primary")

# ── Handle send ────────────────────────────────────────────────────────────────
if send and (user_text.strip() or uploaded_img):
    st.session_state["think_log"] = []
    question_for_agent = user_text.strip()
    image_b64_display = None

    if uploaded_img:
        if not openrouter_api_key:
            st.warning("Add your OpenRouter API key in the sidebar to use image input.")
            st.stop()
        img_bytes = uploaded_img.read()
        mime = uploaded_img.type
        image_b64_display = image_to_data_uri(img_bytes, mime)
        with st.spinner("Qwen2.5-VL reading your image..."):
            try:
                extracted = query_qwen_vl(img_bytes, mime, user_text)
                question_for_agent = (
                    f"{user_text.strip()}\n\n[Problem from image]:\n{extracted}"
                    if user_text.strip() else extracted
                )
            except Exception as e:
                st.error(f"Image reading failed: {e}")
                st.stop()

    st.session_state["messages"].append({
        "role": "user",
        "text": user_text.strip(),
        "image_b64": image_b64_display,
    })

    with st.spinner("Solving..."):
        try:
            st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
            response = assistant_agent.invoke(
                {"input": sanitize(question_for_agent)},
                callbacks=[st_cb],
            )
            final_answer = response.get("output", str(response))
        except Exception as e:
            final_answer = f"Error: {e}"

    # Find which model badge to use
    used_model = st.session_state.get("active_model", "")
    badge = "active-badge"
    if "QwQ" in used_model or "qwq" in used_model.lower():
        badge = "fallback-badge"
    elif "Groq" in used_model or "groq" in used_model.lower():
        badge = "groq-badge"

    st.session_state["messages"].append({
        "role": "assistant",
        "text": final_answer,
        "thinking": list(st.session_state["think_log"]),
        "model_used": used_model,
        "badge": badge,
    })
    st.rerun()

elif not (user_text.strip() if user_text else False) and not uploaded_img:
    st.info("Enter a question or attach an image above.")
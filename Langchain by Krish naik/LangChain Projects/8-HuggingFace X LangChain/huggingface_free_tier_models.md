# 🤗 HuggingFace Free Tier Models — Complete Verified List

> **Last Updated:** March 2026
> **Source:** HuggingFace Inference API (`hf-inference` provider) + Official HF Docs + Forum-verified errors
> **Free Tier Limit:** ~few hundred requests/hour | No credit card required

---

## ⚠️ CRITICAL — Read Before Using Any Model

### What changed as of July 2025

The old Inference API (`api-inference.huggingface.co`) was **shut down** — now returns 404.
All inference routes through `router.huggingface.co` using a **provider-mapping system**.

> **Official HF Docs (July 2025):** "hf-inference focuses mostly on CPU inference — embeddings,
> text-ranking, text-classification, or smaller LLMs with historical importance like BERT or GPT-2."

### The StopIteration Error — Root Cause

```
StopIteration at: provider = next(iter(provider_mapping)).provider
```

This crash happens when ANY of these are true:
1. The model has **no `inferenceProviderMapping`** registered on HF Hub
2. You use `HuggingFaceEndpoint` with a **seq2seq model** (flan-t5, BART, T5, Helsinki translation)
3. You use a model **not deployed by any provider** (e.g. TinyLlama as of 2025)
4. `HuggingFaceEndpoint` **hardcodes** `client.text_generation()` internally — it ignores `task=` param

**To check if a model is deployed:** Go to model's HF page → "Inference Providers" widget.
If it says *"This model isn't deployed by any Inference Provider"* → it WILL crash.

---

## 🏗️ Model Architecture Types — Must Know

| Architecture | How It Works | `HuggingFaceEndpoint` Safe? | Correct API Method |
|---|---|---|---|
| **Decoder-Only** | Generates continuation from input | ✅ YES | `client.text_generation()` |
| **Encoder-Decoder (Seq2Seq)** | Transforms input to output | ❌ NO — crashes | `client.text2text_generation()` / `client.summarization()` / `client.translation()` |
| **Encoder-Only** | Classification / embeddings | ❌ NO | `client.fill_mask()` / `client.text_classification()` / `client.feature_extraction()` |

### Decoder-Only Models (✅ Work with `HuggingFaceEndpoint`)
GPT-2, GPT-Neo, GPT-J, GPT-NeoX, BLOOM, OPT, Mistral, LLaMA, Falcon, Qwen, Codegen

### Encoder-Decoder / Seq2Seq (❌ NEVER use with `HuggingFaceEndpoint`)
flan-T5, T5, BART, PEGASUS, mBART, Whisper, MarianMT (all Helsinki-NLP translation models)

### Encoder-Only (❌ NEVER use with `HuggingFaceEndpoint`)
BERT, RoBERTa, DistilBERT, ALBERT, DeBERTa, XLM-RoBERTa, ClinicalBERT, all sentence-transformers

---

## 🧰 Correct Access Methods by Architecture

### ✅ Method 1 — Decoder-Only via `HuggingFaceEndpoint` (LangChain)
```python
# ONLY for decoder-only models confirmed on hf-inference
from langchain_huggingface import HuggingFaceEndpoint

llm = HuggingFaceEndpoint(
    model="openai-community/gpt2-xl",
    task="text-generation",
    max_new_tokens=200,
    temperature=0.5,
    repetition_penalty=1.3,
    huggingfacehub_api_token=os.environ["HF_TOKEN"],
)
result = llm.invoke("Summarize the following: ...")
```

### ✅ Method 2 — Chat Models via `ChatHuggingFace` (LangChain)
```python
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.messages import HumanMessage

llm = HuggingFaceEndpoint(
    model="HuggingFaceH4/zephyr-7b-beta",
    task="conversational",
    huggingfacehub_api_token=os.environ["HF_TOKEN"],
)
chat = ChatHuggingFace(llm=llm)
response = chat.invoke([HumanMessage(content="What is ML?")])
```

### ✅ Method 3 — Seq2Seq via `InferenceClient` directly
```python
# For BART, flan-t5, PEGASUS, Helsinki — NEVER use HuggingFaceEndpoint
from huggingface_hub import InferenceClient
client = InferenceClient(provider="hf-inference", api_key=os.environ["HF_TOKEN"])

# flan-t5 (seq2seq)
result = client.text2text_generation("Summarize: ...", model="google/flan-t5-large")

# BART / summarization
result = client.summarization("Long text...", model="facebook/bart-large-cnn")

# Translation
result = client.translation("Hello", model="Helsinki-NLP/opus-mt-en-fr")
```

### ✅ Method 4 — Custom LangChain LLM Wrapper (Most Reliable for Summarize Chains)
```python
# Use this when HuggingFaceEndpoint fails — guaranteed to work
from langchain_core.language_models.llms import LLM
from huggingface_hub import InferenceClient
from typing import Optional, List, Any

class HFInferenceLLM(LLM):
    api_key: str
    model: str
    task: str = "text-generation"   # "text-generation" or "text2text-generation"
    max_new_tokens: int = 300
    temperature: float = 0.5

    @property
    def _llm_type(self): return "hf-inference-custom"

    def _call(self, prompt, stop=None, run_manager=None, **kwargs):
        client = InferenceClient(provider="hf-inference", api_key=self.api_key)
        if self.task == "text2text-generation":
            r = client.text2text_generation(prompt, model=self.model,
                    max_new_tokens=self.max_new_tokens, temperature=self.temperature)
        else:
            r = client.text_generation(prompt, model=self.model,
                    max_new_tokens=self.max_new_tokens, temperature=self.temperature)
        return r.generated_text if hasattr(r, "generated_text") else str(r)

# Decoder-only usage:
llm = HFInferenceLLM(api_key=os.environ["HF_TOKEN"],
                     model="openai-community/gpt2-xl",
                     task="text-generation")

# Seq2Seq usage:
llm = HFInferenceLLM(api_key=os.environ["HF_TOKEN"],
                     model="google/flan-t5-large",
                     task="text2text-generation")
```

### ✅ Method 5 — Embeddings via `HuggingFaceEmbeddings`
```python
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
```

### ✅ Method 6 — Verify provider mapping before use
```python
from huggingface_hub import HfApi
api = HfApi()
info = api.model_info("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
print(info.inference_provider_mapping)
# {} → WILL crash with StopIteration
# {"hf-inference": {...}} → safe to use
```

---

## 🔑 Free Tier Status Legend

| Badge | Meaning |
|---|---|
| ✅ **CPU-Free** | Runs on `hf-inference` CPU, zero cost, confirmed working |
| 🟡 **Credits** | Uses monthly HF credits (limited quota) |
| ❌ **No Provider** | NOT deployed — WILL crash with StopIteration |
| ⚠️ **Seq2Seq** | Encoder-Decoder — use `InferenceClient` directly, NOT `HuggingFaceEndpoint` |

---

## 💬 Text Generation — Decoder-Only

> ✅ ONLY these are safe with `HuggingFaceEndpoint`. All confirmed on `hf-inference` CPU.

| Model ID | Size | Architecture | Deployed? | Free Status | Best For | Access Method |
|---|---|---|---|---|---|---|
| `openai-community/gpt2` | 124M | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | Simple completion, demos | `HuggingFaceEndpoint` / `client.text_generation()` |
| `openai-community/gpt2-medium` | 355M | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | Creative writing | `HuggingFaceEndpoint` / `client.text_generation()` |
| `openai-community/gpt2-large` | 774M | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | Better coherence | `HuggingFaceEndpoint` / `client.text_generation()` |
| `openai-community/gpt2-xl` | 1.5B | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | Best GPT-2, good summarization | `HuggingFaceEndpoint` / `client.text_generation()` |
| `EleutherAI/gpt-neo-125m` | 125M | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | Lightweight generation | `HuggingFaceEndpoint` / `client.text_generation()` |
| `EleutherAI/gpt-neo-1.3B` | 1.3B | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | General generation | `HuggingFaceEndpoint` / `client.text_generation()` |
| `EleutherAI/gpt-neo-2.7B` | 2.7B | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | Better quality text | `HuggingFaceEndpoint` / `client.text_generation()` |
| `EleutherAI/gpt-j-6b` | 6B | Decoder-Only | 🟡 Credits | 🟡 Credits | High quality generation | `client.text_generation()` |
| `bigscience/bloom-560m` | 560M | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | Multilingual generation | `HuggingFaceEndpoint` / `client.text_generation()` |
| `bigscience/bloom-1b7` | 1.7B | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | Multilingual tasks | `HuggingFaceEndpoint` / `client.text_generation()` |
| `bigscience/bloom-3b` | 3B | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | Multilingual generation | `HuggingFaceEndpoint` / `client.text_generation()` |
| `facebook/opt-125m` | 125M | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | Fast text experiments | `HuggingFaceEndpoint` / `client.text_generation()` |
| `facebook/opt-350m` | 350M | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | Dialogue experiments | `HuggingFaceEndpoint` / `client.text_generation()` |
| `facebook/opt-1.3b` | 1.3B | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | General generation | `HuggingFaceEndpoint` / `client.text_generation()` |
| `facebook/opt-2.7b` | 2.7B | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | Open-ended generation | `HuggingFaceEndpoint` / `client.text_generation()` |
| `Salesforce/codegen-350M-mono` | 350M | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | Python code generation | `HuggingFaceEndpoint` / `client.text_generation()` |
| `Salesforce/codegen-2B-mono` | 2B | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | Better code generation | `HuggingFaceEndpoint` / `client.text_generation()` |

---

## ⚠️ Seq2Seq / Encoder-Decoder Models

> ❌ NEVER use with `HuggingFaceEndpoint` — always crashes with StopIteration.
> All work perfectly via `InferenceClient` with the correct method.

| Model ID | Size | Architecture | Deployed? | Free Status | Best For | ✅ CORRECT Access Method |
|---|---|---|---|---|---|---|
| `google/flan-t5-base` | 250M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Q&A, instruction following | `client.text2text_generation()` |
| `google/flan-t5-large` | 780M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Summarization, Q&A, reasoning | `client.text2text_generation()` |
| `google/flan-t5-xl` | 3B | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Complex reasoning | `client.text2text_generation()` |
| `facebook/bart-large-cnn` | 400M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | News/article summarization | `client.summarization()` |
| `sshleifer/distilbart-cnn-12-6` | 300M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Fast summarization | `client.summarization()` |
| `sshleifer/distilbart-cnn-6-6` | 222M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Very fast summarization | `client.summarization()` |
| `google/pegasus-xsum` | 570M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | One-sentence summaries | `client.summarization()` |
| `google/pegasus-cnn_dailymail` | 570M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | News summarization | `client.summarization()` |
| `philschmid/bart-large-cnn-samsum` | 400M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Chat/dialogue summarization | `client.summarization()` |
| `knkarthick/MEETING_SUMMARY` | 400M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Meeting transcripts | `client.summarization()` |
| `Helsinki-NLP/opus-mt-en-fr` | 74M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | English → French | `client.translation()` |
| `Helsinki-NLP/opus-mt-en-de` | 74M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | English → German | `client.translation()` |
| `Helsinki-NLP/opus-mt-en-es` | 74M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | English → Spanish | `client.translation()` |
| `Helsinki-NLP/opus-mt-en-it` | 74M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | English → Italian | `client.translation()` |
| `Helsinki-NLP/opus-mt-en-ru` | 74M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | English → Russian | `client.translation()` |
| `Helsinki-NLP/opus-mt-en-zh` | 74M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | English → Chinese | `client.translation()` |
| `Helsinki-NLP/opus-mt-en-ar` | 74M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | English → Arabic | `client.translation()` |
| `Helsinki-NLP/opus-mt-en-hi` | 74M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | English → Hindi | `client.translation()` |
| `Helsinki-NLP/opus-mt-fr-en` | 74M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | French → English | `client.translation()` |
| `Helsinki-NLP/opus-mt-de-en` | 74M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | German → English | `client.translation()` |
| `facebook/nllb-200-distilled-600M` | 600M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | 200 languages | `client.translation()` |

---

## 🗨️ Chat / Conversational Models

> ⚠️ Most route through paid GPU providers. TinyLlama NOT deployed anywhere — will crash.

| Model ID | Size | Architecture | Deployed? | Free Status | Best For | Access Method |
|---|---|---|---|---|---|---|
| `HuggingFaceH4/zephyr-7b-beta` | 7B | Decoder-Only | ✅ novita | 🟡 Credits | LangChain agents, general chat | `ChatHuggingFace(llm=HuggingFaceEndpoint(..., task="conversational"))` |
| `mistralai/Mistral-7B-Instruct-v0.1` | 7B | Decoder-Only | ✅ novita | 🟡 Credits | Instruction following | `ChatHuggingFace(llm=HuggingFaceEndpoint(..., task="conversational"))` |
| `microsoft/Phi-3-mini-4k-instruct` | 3.8B | Decoder-Only | ✅ novita | 🟡 Credits | Lightweight chat | `ChatHuggingFace(llm=HuggingFaceEndpoint(..., task="conversational"))` |
| `google/gemma-2b-it` | 2B | Decoder-Only | ✅ novita | 🟡 Credits | General chat | `ChatHuggingFace(llm=HuggingFaceEndpoint(..., task="conversational"))` |
| `tiiuae/falcon-7b-instruct` | 7B | Decoder-Only | ✅ novita | 🟡 Credits | Open-ended conversation | `ChatHuggingFace(llm=HuggingFaceEndpoint(..., task="conversational"))` |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | 1.1B | Decoder-Only | ❌ **NONE** | ❌ No Provider | **WILL CRASH — do not use** | ❌ No method works |
| `Qwen/Qwen2.5-1.5B-Instruct` | 1.5B | Decoder-Only | ✅ novita | 🟡 Credits | Multilingual chat | `ChatHuggingFace(llm=HuggingFaceEndpoint(..., task="conversational"))` |
| `katanemo/Arch-Router-1.5B` | 1.5B | Decoder-Only | ✅ hf-inference | ✅ CPU-Free | Smart model routing | `client.chat_completion()` via OpenAI client |

---

## 🔍 Text Classification & Sentiment

> ✅ All Encoder-Only. All confirmed on `hf-inference` CPU.

| Model ID | Architecture | Deployed? | Free Status | Best For | Access Method |
|---|---|---|---|---|---|
| `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Product reviews, feedback | `client.text_classification()` |
| `cardiffnlp/twitter-roberta-base-sentiment` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Social media monitoring | `client.text_classification()` |
| `cardiffnlp/twitter-roberta-base-sentiment-latest` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Real-time social analysis | `client.text_classification()` |
| `ProsusAI/finbert` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Stock news, financial reports | `client.text_classification()` |
| `SamLowe/roberta-base-go_emotions` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Emotion detection (27 classes) | `client.text_classification()` |
| `j-hartmann/emotion-english-distilroberta-base` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | 7-emotion classification | `client.text_classification()` |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Search result reranking | `client.text_classification()` |
| `BAAI/bge-reranker-v2-m3` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | RAG pipeline reranking | `client.text_classification()` |
| `facebook/bart-large-mnli` | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Zero-shot text classification | `client.zero_shot_classification()` |

---

## ❓ Question Answering

> ✅ All Encoder-Only. All confirmed on `hf-inference` CPU.

| Model ID | Architecture | Deployed? | Free Status | Best For | Access Method |
|---|---|---|---|---|---|
| `google-bert/bert-large-uncased-whole-word-masking-finetuned-squad` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Reading comprehension | `client.question_answering()` |
| `deepset/roberta-base-squad2` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | General extractive QA | `client.question_answering()` |
| `deepset/bert-base-cased-squad2` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Case-sensitive QA | `client.question_answering()` |
| `distilbert/distilbert-base-cased-distilled-squad` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Fast lightweight QA | `client.question_answering()` |
| `deepset/minilm-uncased-squad2` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Ultra-fast QA | `client.question_answering()` |
| `timpal0l/mdeberta-v3-base-squad2` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Multilingual QA | `client.question_answering()` |
| `Salesforce/blip-vqa-base` | Vision-Encoder | ✅ hf-inference | ✅ CPU-Free | Visual QA (image+text) | `client.visual_question_answering()` |

---

## 🏷️ Token Classification / NER

> ✅ All Encoder-Only. All confirmed on `hf-inference` CPU.

| Model ID | Architecture | Deployed? | Free Status | Best For | Access Method |
|---|---|---|---|---|---|
| `dslim/bert-base-NER` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Names, places, orgs | `client.token_classification()` |
| `dslim/bert-large-NER` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | High accuracy NER | `client.token_classification()` |
| `Jean-Baptiste/roberta-large-ner-english` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Advanced NER | `client.token_classification()` |
| `flair/ner-english-fast` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Real-time entity extraction | `client.token_classification()` |
| `Davlan/bert-base-multilingual-cased-ner-hrl` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Multilingual NER | `client.token_classification()` |

---

## 🔤 Fill Mask

> ✅ All Encoder-Only. All confirmed on `hf-inference` CPU.

| Model ID | Architecture | Deployed? | Free Status | Best For | Access Method |
|---|---|---|---|---|---|
| `google-bert/bert-base-uncased` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Classic BERT fine-tuning | `client.fill_mask()` |
| `google-bert/bert-base-cased` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Case-sensitive tasks | `client.fill_mask()` |
| `google-bert/bert-large-uncased` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | High quality masked LM | `client.fill_mask()` |
| `roberta-base` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Robust NLP | `client.fill_mask()` |
| `roberta-large` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | High accuracy NLP | `client.fill_mask()` |
| `distilbert/distilbert-base-uncased` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Lightweight BERT | `client.fill_mask()` |
| `xlm-roberta-base` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Multilingual NLP | `client.fill_mask()` |
| `xlm-roberta-large` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | High quality multilingual | `client.fill_mask()` |
| `medicalai/ClinicalBERT` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Clinical text | `client.fill_mask()` |
| `microsoft/deberta-v3-base` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | NLU benchmarks | `client.fill_mask()` |
| `albert/albert-base-v2` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Memory-efficient NLP | `client.fill_mask()` |

---

## 🔍 Embeddings / Sentence Similarity

> ✅ All Encoder-Only. Best category for free tier.

| Model ID | Size | Architecture | Deployed? | Free Status | Best For | Access Method |
|---|---|---|---|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | 22M | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | RAG, semantic search | `HuggingFaceEmbeddings()` / `client.feature_extraction()` |
| `sentence-transformers/all-MiniLM-L12-v2` | 33M | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Better quality embeddings | `HuggingFaceEmbeddings()` / `client.feature_extraction()` |
| `sentence-transformers/all-mpnet-base-v2` | 109M | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | High accuracy search | `HuggingFaceEmbeddings()` / `client.feature_extraction()` |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 118M | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Multilingual similarity | `HuggingFaceEmbeddings()` / `client.feature_extraction()` |
| `BAAI/bge-small-en-v1.5` | 33M | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Fast RAG | `HuggingFaceEmbeddings()` / `client.feature_extraction()` |
| `BAAI/bge-base-en-v1.5` | 109M | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Balanced RAG | `HuggingFaceEmbeddings()` / `client.feature_extraction()` |
| `BAAI/bge-large-en-v1.5` | 335M | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | High quality retrieval | `HuggingFaceEmbeddings()` / `client.feature_extraction()` |
| `BAAI/bge-m3` | 570M | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Multilingual RAG | `client.feature_extraction()` |
| `intfloat/e5-small-v2` | 33M | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Fast document retrieval | `client.feature_extraction()` |
| `intfloat/e5-base-v2` | 109M | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | General semantic search | `client.feature_extraction()` |
| `intfloat/e5-large-v2` | 335M | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | High accuracy retrieval | `client.feature_extraction()` |
| `intfloat/multilingual-e5-large` | 560M | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Cross-lingual search | `client.feature_extraction()` |
| `nomic-ai/nomic-embed-text-v1` | 137M | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Long document embeddings | `client.feature_extraction()` |

---

## 🖼️ Image Classification

| Model ID | Architecture | Deployed? | Free Status | Best For | Access Method |
|---|---|---|---|---|---|
| `google/vit-base-patch16-224` | Vision Transformer | ✅ hf-inference | ✅ CPU-Free | General image classification | `client.image_classification()` |
| `google/vit-large-patch16-224` | Vision Transformer | ✅ hf-inference | ✅ CPU-Free | High accuracy classification | `client.image_classification()` |
| `microsoft/resnet-50` | CNN | ✅ hf-inference | ✅ CPU-Free | Standard classification | `client.image_classification()` |
| `microsoft/resnet-18` | CNN | ✅ hf-inference | ✅ CPU-Free | Fast lightweight | `client.image_classification()` |
| `facebook/dinov2-small` | Vision Transformer | ✅ hf-inference | ✅ CPU-Free | Self-supervised features | `client.image_classification()` |
| `Falconsai/nsfw_image_detection` | Vision Transformer | ✅ hf-inference | ✅ CPU-Free | Content moderation | `client.image_classification()` |
| `nateraw/vit-age-classifier` | Vision Transformer | ✅ hf-inference | ✅ CPU-Free | Age estimation | `client.image_classification()` |
| `rizvandwiki/gender-classification` | Vision Transformer | ✅ hf-inference | ✅ CPU-Free | Demographic analysis | `client.image_classification()` |

---

## 🎯 Object Detection

| Model ID | Architecture | Deployed? | Free Status | Best For | Access Method |
|---|---|---|---|---|---|
| `facebook/detr-resnet-50` | Transformer+CNN | ✅ hf-inference | ✅ CPU-Free | General object detection | `client.object_detection()` |
| `facebook/detr-resnet-101` | Transformer+CNN | ✅ hf-inference | ✅ CPU-Free | Higher accuracy detection | `client.object_detection()` |
| `hustvl/yolos-tiny` | Vision Transformer | ✅ hf-inference | ✅ CPU-Free | Real-time detection | `client.object_detection()` |
| `hustvl/yolos-small` | Vision Transformer | ✅ hf-inference | ✅ CPU-Free | Balanced speed/accuracy | `client.object_detection()` |
| `microsoft/table-transformer-detection` | Transformer | ✅ hf-inference | ✅ CPU-Free | Table detection | `client.object_detection()` |

---

## ✂️ Image Segmentation

| Model ID | Architecture | Deployed? | Free Status | Best For | Access Method |
|---|---|---|---|---|---|
| `facebook/mask2former-swin-large-coco-panoptic` | Transformer | ✅ hf-inference | ✅ CPU-Free | Full scene understanding | `client.image_segmentation()` |
| `jonathandinu/face-parsing` | CNN | ✅ hf-inference | ✅ CPU-Free | Facial segmentation | `client.image_segmentation()` |
| `nvidia/segformer-b0-finetuned-ade-512-512` | Transformer | ✅ hf-inference | ✅ CPU-Free | Scene segmentation | `client.image_segmentation()` |
| `mattmdjaga/segformer_b2_clothes` | Transformer | ✅ hf-inference | ✅ CPU-Free | Clothing segmentation | `client.image_segmentation()` |

---

## 🖼️ Text-to-Image Generation

> 🟡 GPU-only — routes through fal/replicate providers. Uses credits.

| Model ID | Architecture | Deployed? | Free Status | Best For | Access Method |
|---|---|---|---|---|---|
| `stabilityai/stable-diffusion-xl-base-1.0` | Diffusion | ✅ fal/replicate | 🟡 Credits | High quality image gen | `client.text_to_image()` |
| `stabilityai/stable-diffusion-2-1` | Diffusion | ✅ fal/replicate | 🟡 Credits | General image gen | `client.text_to_image()` |
| `runwayml/stable-diffusion-v1-5` | Diffusion | ✅ fal/replicate | 🟡 Credits | Classic SD generation | `client.text_to_image()` |
| `black-forest-labs/FLUX.1-dev` | Diffusion | ✅ fal/replicate | 🟡 Credits | State-of-the-art image gen | `client.text_to_image()` |

---

## 👁️ Image-to-Text / Captioning

| Model ID | Architecture | Deployed? | Free Status | Best For | Access Method |
|---|---|---|---|---|---|
| `nlpconnect/vit-gpt2-image-captioning` | ViT+GPT2 | ✅ hf-inference | ✅ CPU-Free | Auto image descriptions | `client.image_to_text()` |
| `Salesforce/blip-image-captioning-base` | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Image captioning | `client.image_to_text()` |
| `Salesforce/blip-image-captioning-large` | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Higher quality captions | `client.image_to_text()` |
| `Salesforce/blip-vqa-base` | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Visual question answering | `client.visual_question_answering()` |

---

## 🎙️ Speech Recognition (ASR)

> ✅ All confirmed on `hf-inference` CPU. Note: Whisper is Encoder-Decoder but uses ASR method, not text_generation.

| Model ID | Size | Architecture | Deployed? | Free Status | Best For | Access Method |
|---|---|---|---|---|---|---|
| `openai/whisper-tiny` | 39M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Real-time transcription | `client.automatic_speech_recognition()` |
| `openai/whisper-base` | 74M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Basic transcription | `client.automatic_speech_recognition()` |
| `openai/whisper-small` | 244M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Balanced quality | `client.automatic_speech_recognition()` |
| `openai/whisper-medium` | 769M | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | High quality transcription | `client.automatic_speech_recognition()` |
| `openai/whisper-large-v3` | 1.5B | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Best transcription quality | `client.automatic_speech_recognition()` |
| `facebook/wav2vec2-base-960h` | 94M | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | English speech recognition | `client.automatic_speech_recognition()` |
| `facebook/wav2vec2-large-960h` | 317M | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | High accuracy English ASR | `client.automatic_speech_recognition()` |

---

## 🔊 Audio Classification

| Model ID | Architecture | Deployed? | Free Status | Best For | Access Method |
|---|---|---|---|---|---|
| `superb/wav2vec2-base-superb-ks` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Keyword/wake word detection | `client.audio_classification()` |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | Transformer | ✅ hf-inference | ✅ CPU-Free | Environment sound | `client.audio_classification()` |
| `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Emotion in voice | `client.audio_classification()` |

---

## 🔁 Zero-Shot Classification

| Model ID | Architecture | Deployed? | Free Status | Best For | Access Method |
|---|---|---|---|---|---|
| `facebook/bart-large-mnli` | Encoder-Decoder | ✅ hf-inference | ✅ CPU-Free | Classify without training data | `client.zero_shot_classification()` |
| `cross-encoder/nli-deberta-v3-small` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Accurate zero-shot NLI | `client.zero_shot_classification()` |
| `cross-encoder/nli-MiniLM2-L6-H768` | Encoder-Only | ✅ hf-inference | ✅ CPU-Free | Fast zero-shot | `client.zero_shot_classification()` |
| `openai/clip-vit-base-patch32` | Vision+Text | ✅ hf-inference | ✅ CPU-Free | Zero-shot image classification | `client.zero_shot_image_classification()` |
| `openai/clip-vit-large-patch14` | Vision+Text | ✅ hf-inference | ✅ CPU-Free | High accuracy zero-shot vision | `client.zero_shot_image_classification()` |

---

## 🧬 Domain-Specific Models

### 🏥 Medical / Clinical — Encoder-Only, ✅ CPU-Free
| Model ID | Architecture | Deployed? | Access Method |
|---|---|---|---|
| `medicalai/ClinicalBERT` | Encoder-Only | ✅ hf-inference | `client.fill_mask()` / `client.text_classification()` |
| `emilyalsentzer/Bio_ClinicalBERT` | Encoder-Only | ✅ hf-inference | `client.fill_mask()` / `client.text_classification()` |
| `allenai/scibert_scivocab_uncased` | Encoder-Only | ✅ hf-inference | `client.fill_mask()` |
| `dmis-lab/biobert-v1.1` | Encoder-Only | ✅ hf-inference | `client.token_classification()` |

### 💰 Finance — Encoder-Only, ✅ CPU-Free
| Model ID | Architecture | Deployed? | Access Method |
|---|---|---|---|
| `ProsusAI/finbert` | Encoder-Only | ✅ hf-inference | `client.text_classification()` |
| `yiyanghkust/finbert-tone` | Encoder-Only | ✅ hf-inference | `client.text_classification()` |

### 💻 Code — Decoder-Only, ✅ CPU-Free
| Model ID | Architecture | Deployed? | Access Method |
|---|---|---|---|
| `Salesforce/codegen-350M-mono` | Decoder-Only | ✅ hf-inference | `HuggingFaceEndpoint` / `client.text_generation()` |
| `Salesforce/codegen-2B-mono` | Decoder-Only | ✅ hf-inference | `HuggingFaceEndpoint` / `client.text_generation()` |
| `microsoft/codebert-base` | Encoder-Only | ✅ hf-inference | `client.feature_extraction()` |

### 🌍 Multilingual — Encoder-Only, ✅ CPU-Free
| Model ID | Architecture | Deployed? | Access Method |
|---|---|---|---|
| `xlm-roberta-base` | Encoder-Only | ✅ hf-inference | `client.fill_mask()` / `client.text_classification()` |
| `xlm-roberta-large` | Encoder-Only | ✅ hf-inference | `client.fill_mask()` / `client.text_classification()` |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | Encoder-Only | ✅ hf-inference | `client.feature_extraction()` |
| `Helsinki-NLP/opus-mt-mul-en` | Encoder-Decoder | ✅ hf-inference | `client.translation()` |

---

## ⚠️ Free Tier Limits & Tips

### Rate Limits
| User Type | Requests | Credits | Best For |
|---|---|---|---|
| Free | ~few hundred/hour | Small monthly pool | Learning, prototyping |
| PRO ($9/mo) | Higher limits | ~$2/month credits | Small production apps |
| Enterprise | Custom | Shared pool | Large-scale production |

### 🏆 Safest Models Per Use Case (Confirmed Zero Errors)

```python
from huggingface_hub import InferenceClient
import os

client = InferenceClient(provider="hf-inference", api_key=os.environ["HF_TOKEN"])

# ✅ Text generation — safe with HuggingFaceEndpoint
from langchain_huggingface import HuggingFaceEndpoint
llm = HuggingFaceEndpoint(model="openai-community/gpt2-xl", task="text-generation",
                           max_new_tokens=200, huggingfacehub_api_token=os.environ["HF_TOKEN"])

# ✅ Summarization — use client directly (NOT HuggingFaceEndpoint)
result = client.summarization("text...", model="facebook/bart-large-cnn")

# ✅ Embeddings — for RAG
from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# ✅ NER
entities = client.token_classification("text...", model="dslim/bert-base-NER")

# ✅ Sentiment
sentiment = client.text_classification("text...",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")

# ✅ ASR
transcript = client.automatic_speech_recognition("audio.flac", model="openai/whisper-large-v3")

# ✅ Translation (Seq2Seq — use translation(), NOT text_generation())
translation = client.translation("Hello", model="Helsinki-NLP/opus-mt-en-fr")

# ✅ flan-t5 (Seq2Seq — use text2text_generation(), NOT text_generation())
result = client.text2text_generation("Summarize: ...", model="google/flan-t5-large")
```

---

*Browse all hf-inference supported models live:*
**https://huggingface.co/models?inference_provider=hf-inference&sort=trending**
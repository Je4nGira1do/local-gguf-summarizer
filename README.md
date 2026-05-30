# Local & Private Document Summarizer (0% Tokens, 100% Privacy)

> [!NOTE]
> **Educational Baseline:** This repository is a lightweight, educational POC (Proof of Concept). It's designed to show how a translation pipeline and strict constraints (GBNF) work in local environments using minimal resources. Feel free to clone it, test it, or break it to see how it handles local inference under the hood.

This repository contains a lightweight, high-performance Python script to summarize long text files **completely locally on your machine**. By utilizing the power of tiny, instruction-tuned open-source models (like `Qwen2.5-0.5B-Instruct` or `Llama-3.2-1B-Instruct` in **GGUF** format) and the efficient C++ bindings of `llama.cpp`, you can parse, categorize, and summarize sensitive documents without ever letting your data leave your computer.

---

## Why Go Local?

| Feature | ☁️ Cloud APIs (OpenAI, Gemini) | 💻 Local LLM (`llama.cpp` + Python) |
| :--- | :--- | :--- |
| **Privacy & Security** | Data goes to external servers (compliance risk) | **100% Private**. Data never leaves your machine. |
| **Cost** | Charged per input/output token (accumulates rapidly) | **$0.00**. Completely free to run, forever. |
| **Offline Capability** | Requires an active, fast internet connection | **100% Offline**. Works anywhere, even without net. |
| **Latency & Control** | Network overhead + API rate limits | Runs instantly at the speed of your local CPU/GPU. |

> [!TIP]
> This setup is perfect for processing confidential PDFs, internal company memos, proprietary source code, healthcare transcripts (HIPAA), or legal contracts where cloud uploads are strictly prohibited.

---

## How It Works under the Hood

```mermaid
graph TD
    A[Input Text File] --> B[Sliding-Window Chunking]
    B -->|Splits into 6000-char paragraphs| C[llama.cpp Engine]
    C -->|Processes via GBNF Grammars| D[Structured JSON Chunk Summaries]
    D -->|Synthesized by LLM if multiple chunks| E[Unified Master Summary JSON]
    E --> F[Saved to local JSON & Printed]
    
    subgraph "Local Offline Sandbox"
        C
        D
        E
    end
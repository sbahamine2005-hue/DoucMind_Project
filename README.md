# DoucMind

DoucMind is a chat assistant for PDF documents, built with Streamlit, LangGraph and Groq (`openai/gpt-oss-120b`). It answers from your documents when they are relevant, and from the model's own knowledge otherwise. Each of those answers is scored by an LLM judge and retried if the score is too low.

## Features

- **PDF question answering:** upload a PDF and ask about it.
- **Routing:** a similarity score decides between the document pipeline and the model alone.
- **Self-checking:** an LLM judge scores each answer; weak answers trigger a query rewrite (up to 2 retries).
- **Conversation memory:** follow-up questions work, with state stored in PostgreSQL.
- **Tool calling:** web search (Tavily), Wikipedia, and a calculator served over MCP.
- **History:** reopen past conversations.
- **Tracing:** tokens, cost, latency and error rate from LangSmith.

## How it works

```mermaid
flowchart TD
    Q[User message] --> T{Starts with @tools?}
    T -- yes --> TC[Model with enabled tools] --> A[Answer]
    T -- no --> P[Rewrite follow-up using history] --> R[Retrieve chunks]
    R --> S{Similarity 0.55 or higher?}
    S -- yes --> RAG[Answer from documents]
    S -- no --> M[Answer from model]
    RAG --> J{Judge score 7 or higher?}
    M --> J
    J -- no --> W[Rewrite query] --> R
    J -- yes --> A
```

After 2 retries, the best scoring answer is returned.

| Part | Choice |
|---|---|
| LLM | `openai/gpt-oss-120b` on Groq |
| Embeddings | `BAAI/bge-base-en-v1.5` (runs locally) |
| Vector store | Chroma, cosine distance, MMR retrieval |
| Chunking | 1200 characters, 120 overlap |
| Memory | LangGraph PostgreSQL checkpointer |

## Installation

You need Python 3.11 or newer, a PostgreSQL database and a Groq API key.

```bash
git clone https://github.com/sbahamine2005-hue/DoucMind_Project.git
cd DoucMind_Project
python -m venv .venv
```

Activate the environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the packages:

```bash
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project folder:

```env
GROQ_API_KEY=your_key
DATABASE_URL=postgresql://user:password@host:5432/database

# Tracing page
LANGSMITH_API_KEY=your_key
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=my_nlp_project

# Web search tool
TAVILY_API_KEY=your_key
```

Never commit this file.

## Usage

```bash
streamlit run app.py
```

The first start downloads the embedding model, so it takes longer.

1. Open **Chat** and use **Upload PDF** to add a document.
2. Ask your questions.
3. To use tools, switch them on in **Tools**, then start your message with `@tools`:

```
@tools what is the square root of 144 plus 2 to the power of 10?
```

## Tests

Run the tests from the project folder. They call the Groq API (except the retrieval test), so rate limits apply.

| Command | What it measures |
|---|---|
| `python -m tests.judge_test` | Judge scores against 15 expected scores |
| `python -m tests.rewriting_test` | Query rewriting on 15 unclear questions |
| `python -m tests.retrival_test` | Hit@k and MRR on 30 questions |
| `python -m tests.global_test` | Routing and answers on 30 end-to-end questions |

The global test expects the "Willow Lane Community Garden" document to be uploaded first. It is not included in this repository.

## Project structure

```
app.py               Entry point and page navigation
chat.py              RAG pipeline, judge and LangGraph graph
tools_chat.py        Tool calling (@tools)
app_pages/           Home, Chat, Tools, History, Tracing
ui/                  Shared layout and session state
avatar/              Tool icons
tests/               Test scripts and scenarios
```

## Limitations

- All uploaded PDFs share one vector store.
- Scanned PDFs without a text layer are not supported.
- `@tools` requests do not use the PDFs or the conversation memory.
- Chat history is saved in a local file, so the app is meant for a single user.

## Possible improvements

- Let the model choose its tools without the `@tools` prefix, with document search as one of them.
- Add a dedicated re-ranking model after retrieval.

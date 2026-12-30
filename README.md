# Codebase Onboarding Agent

An autonomous **LangGraph + ChromaDB + FastAPI + Streamlit** onboarding assistant that ingests public GitHub repositories, indexes code with line-aware chunking, explores repositories using state-injected tools, and answers developer questions with **deterministically verified `[file_path:Lstart-Lend]` citations** (never guessing when evidence is missing).

Built to run at **₹0 API cost** (Groq + Google Gemini free tiers) and **< 50 MB local ML RAM** on an 8 GB CPU-only machine.

## Live Demo

- **Streamlit UI:** [https://codebase-sg.streamlit.app/](https://codebase-sg.streamlit.app/)
- **FastAPI Backend (Render):** [Health Check](https://codebase-onboarding-agent-isno.onrender.com/health) · [Swagger Docs](https://codebase-onboarding-agent-isno.onrender.com/docs)

---

## Architecture Overview

```mermaid
flowchart LR
    User["Developer / Streamlit UI"] -->|POST /repos/index| API["FastAPI Backend"]
    User -->|POST /query| API

    subgraph Ingestion ["Phase 1 & 3: Ingestion & Incremental Sync"]
        Git["git_loader.py<br/>(depth=1, noise/secret filter)"] --> Chunk["chunker.py<br/>(55-80 lines, 12 overlap)"]
        Chunk --> Embed["embeddings.py<br/>(Gemini 768-dim, token-aware batches)"]
        Embed --> Chroma[("ChromaDB PersistentClient<br/>cosine HNSW")]
        GitDiff["incremental.py<br/>(git diff --no-renames + delete-then-add)"] --> Chroma
    end

    subgraph Agent ["Phase 2: Cyclic 4-Node LangGraph (SqliteSaver API / MemorySaver CLI)"]
        START((START)) --> A["agent<br/>(Groq -> Gemini -> Qwen fallback)"]
        A -->|tool_calls| T["tools<br/>(search_code, read_code,<br/>grep_symbol, list_files)"]
        T -->|steps < 5| A
        T -->|steps >= 5| ANS["answer<br/>(tools unbound)"]
        A -->|done| ANS
        ANS --> V["verify<br/>(Pure Python $0 disk +<br/>seen_evidence check)"]
        V -->|invalid & retries <= 1| A
        V -->|valid or retries > 1| END((END))
    end

    API --> Ingestion
    API --> Agent
    T --> Chroma
```

---

## Key Engineering Highlights & Design Trade-offs

| Design Choice | Why Chosen Over Alternatives |
| :--- | :--- |
| **Line-Aware Context-Enriched Chunking** (`55–80` lines, `12` overlap) | Preserves exact 1-indexed `start_line`/`end_line` and prefers `def`/`class`/blank boundaries; naive character splitting breaks line citations. |
| **Explicit Gemini API Embeddings (`768`-dim Matryoshka)** | Keeps local RAM `< 50 MB` (avoids downloading Chroma's local ONNX model or heavy PyTorch) and cuts HNSW memory/disk 4x vs `3072`-dim. |
| **Token-Aware Batching (`<= 20` chunks, `<= 8k` est. tokens)** | Prevents single large code batches from exceeding Gemini Free Tier's `30,000 TPM` limit and respects server `retry in Xs` headers with jitter. |
| **4-Node Graph (`agent <-> tools -> answer -> verify`)** | Checking `steps >= 5` in `route_after_tools` prevents dangling unanswered `tool_calls` (`400` API errors), while an unbound `answer` node ensures clean synthesis even at step limits. |
| **Pure Python `verify` Node (`$0`, deterministic)** | Regex-extracts `[file:Lstart-Lend]` citations and validates disk existence, line bounds, and `seen_evidence` coverage without an extra LLM judge call. |
| **State-Injected Sandboxed Tools** | `repo_id` and `repo_root` are injected from `AgentState` (never LLM arguments), enforcing `Path.resolve().is_relative_to(repo_root)` and blocking `.git`/`.env`. |
| **Incremental `git diff` (`delete-then-add`)** | Runs `git diff --name-status --no-renames` and deletes old file chunks before re-adding, preventing stale "ghost chunks" when modified files shrink. |
| **3-Tier LLM Fallback (`max_retries=0` on Groq Tiers)** | `Groq (openai/gpt-oss-120b, .env)` -> `Gemini (gemini-3.5-flash-lite, .env, max_retries=2)` -> `Groq (qwen/qwen3.8-27b, hardcoded in factory.py)`, avoiding hidden `25s` SDK `Retry-After` stalls. |
| **LangSmith LLMOps, PII Anonymizer & Evals** | Traces non-LangChain spans (`@traceable` on ChromaDB, tools, `verify`, and `git diff` sync), scrubs API keys/emails client-side, logs 👍/👎 UI feedback (`POST /feedback`), versions prompts, and tracks 16-case A/B experiments. |

---

## Measured Benchmarks (Reproducible)

Evaluated via [`evals/run_eval.py`](evals/run_eval.py) across **16 ground-truth questions** (`13` answerable + `3` out-of-scope hallucination traps) spanning **4 public repositories** (`pallets/itsdangerous`, `pallets/markupsafe`, `tiangolo/asyncer`, `sahilgoury7/codebase-onboarding-agent-`):

| Metric | Measured Result | Notes |
| :--- | :--- | :--- |
| **Retrieval Hit@5** | **`100.0%`** | `13/13` answerable queries surfaced an expected file in top-5 vector hits |
| **Retrieval Recall@5** | **`96.2%`** | Pure vector search; remaining multi-file hops resolved via `read_code` / `grep_symbol` |
| **Citation Verification Rate** | **`93.8%`** (`15/16` strict) | `0` unverified/hallucinated file or line claims (`mk_04` cited 1 valid file on an out-of-scope refusal) |
| **Answer Correctness (Gemini Judge)** | **`93.8%`** (`4.88 / 5.0` avg) | Graded against source-verified expected facts + out-of-scope refusal (`langsmith_eval.py` uses the 3-tier judge chain) |
| **Query Latency (`p50` / `p95`)** | **`6.64s` / `17.5s`** | `2.81` average tool steps per query |
| **Incremental `git diff` Speedup** | **`388.2s -> 2.21s`** (`99.4%` faster) | `pallets/itsdangerous` full index (`90` chunks) vs 1-file diff (`1` chunk, `98.9%` reduction) |
| **Total API Cost** | **`₹0`** | Groq + Google AI Studio free tiers |

Full per-case report: [`evals/results/latest_report.md`](evals/results/latest_report.md). *(Note: saved report previews predate commit `c5cb962`, which added English vs Roman-script Hinglish language matching in `answer_node`.)*

---

## Project Structure

```text
codebase-onboarding-agent/
├── src/
│   ├── config.py                # Fail-fast pydantic-settings config & LangSmith anonymizer
│   ├── cli.py                   # One-shot & interactive CLI runner (--sync / --reindex)
│   ├── api/
│   │   ├── main.py              # FastAPI endpoints (/health, /repos, /repos/index, /query, /repos/snippet, /feedback)
│   │   └── schemas.py           # Strict Pydantic request/response contracts
│   ├── graph/
│   │   ├── state.py             # AgentState TypedDict & immutable interval-merging evidence map
│   │   ├── tools.py             # State-injected search_code, read_code, grep_symbol, list_files
│   │   ├── nodes.py             # agent (turn-boundary trimmer), tools, answer, Python verify
│   │   └── workflow.py          # StateGraph wiring, 3 conditional routers, SqliteSaver helper
│   ├── ingestion/
│   │   ├── git_loader.py        # Shallow clone (--depth 1) & top-down noise/secret filtering
│   │   ├── chunker.py           # Line-aware, boundary-respecting context-enriched chunker
│   │   ├── embeddings.py        # Gemini EmbeddingFunction with token-aware batching & 429 retry
│   │   ├── vectorstore.py       # ChromaDB PersistentClient (cosine) & model mismatch guard
│   │   ├── manifest.py          # Crash-safe atomic index_meta.json store
│   │   └── incremental.py       # git pull --ff-only + git diff --no-renames + delete-then-add
│   ├── llm/
│   │   ├── factory.py           # Groq primary -> Gemini Flash -> Secondary Groq fallback chain
│   │   └── prompts.py           # LangSmith Prompt Hub push/pull template helpers
│   └── ui/
│       ├── client.py            # Decoupled HTTP client for Streamlit
│       └── app.py               # Streamlit UI with repo switcher, citations & 👍/👎 feedback
├── evals/
│   ├── dataset.json             # 16 ground-truth cases across 4 repos
│   ├── run_eval.py              # Automated Recall@5, Citation, Correctness & Latency runner
│   ├── langsmith_eval.py        # LangSmith Dataset sync & A/B experiment runner
│   └── results/                 # Saved JSON & Markdown benchmark reports
├── tests/                       # 46 unit & integration tests (pytest)
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### 1. Local Setup (Python 3.12 Recommended)

```bash
git clone https://github.com/sahilgoury7/codebase-onboarding-agent-.git
cd codebase-onboarding-agent-

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Fill in GROQ_API_KEY and GEMINI_API_KEY in `.env` (LANGSMITH_TRACING is optional)
```

### 2. Run the Full App (FastAPI + Streamlit)

**Terminal 1 — FastAPI Backend:**
```bash
uvicorn src.api.main:app --reload
```
Swagger API docs available at `http://127.0.0.1:8000/docs`.

**Terminal 2 — Streamlit UI:**
```bash
streamlit run src/ui/app.py
```
Open `http://localhost:8501`, paste a public GitHub URL (e.g., `https://github.com/pallets/markupsafe`), click **Index / Sync**, and start asking questions.

### 3. CLI Runner

```bash
python -m src.cli --repo https://github.com/pallets/itsdangerous --question "How does URLSafeTimedSerializer work?"
# Or interactive multi-turn chat:
python -m src.cli --repo https://github.com/pallets/itsdangerous
```

### 4. Docker Compose

```bash
docker compose up --build
```
Starts `api` (`:8000`) and `ui` (`:8501`) with `./data` mounted for ChromaDB and SQLite checkpoint persistence.

### 5. Run Tests, Evaluations & Optional LangSmith LLMOps

```bash
# Offline unit & API test suite (46 tests)
python -m pytest -v

# Live 16-query local evaluation suite across 4 repositories
python -m evals.run_eval

# Optional (requires LANGSMITH_TRACING=true + LANGSMITH_API_KEY in `.env`):
# Sync all 16 cases to LangSmith Dataset & run tracked experiments
python -m evals.langsmith_eval --max-steps 5
# Push system prompts to LangSmith Prompt Hub
python -m src.llm.prompts
```

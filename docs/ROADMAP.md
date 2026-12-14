# Codebase Onboarding Agent — Execution Roadmap (Phase 0 -> Phase 6)

> **Goal:** Ek production-grade, zero-cost (`Groq + Gemini`), 8 GB RAM friendly **LangGraph Codebase Onboarding Agent** banana aur har single line ko interview ke liye master karna.  
> **Estimated Pace:** ~2–3 focused hours/day -> **MVP Working (Phase 0–2): ~8–10 days** | **Full Portfolio + Evals + Docker (Phase 0–6): ~18–21 days**.  
> **Related Docs:** [PROJECT_DECISIONS.md](PROJECT_DECISIONS.md) | [DEVELOPER_DOCS.md](DEVELOPER_DOCS.md) | [INTERVIEW_PREP.md](INTERVIEW_PREP.md)

---

## Visual Milestone Flow
```text
[Phase 0: Setup & Config]
        │
        ▼
[Phase 1: Git Loader + Line-Aware Chunker + Gemini/Chroma Indexer]
        │
        ▼
[Phase 2: 4-Node LangGraph Agent + 4 Tools + Python VERIFY]  <── CORE MVP READY!
        │
        ▼
[Phase 3: Incremental git diff Indexing + Optional Tree-sitter A/B]
        │
        ▼
[Phase 4: FastAPI Backend + Streamlit UI + SqliteSaver]
        │
        ▼
[Phase 5: 15-20 Query Evaluation Suite (3-4 Repos)]          <── RESUME METRICS!
        │
        ▼
[Phase 6: Docker Packaging + GitHub Repo Push + Mock Interview]
```

---

## Phase 0: Project Foundation, Environment & GitHub Repo Setup
**Target Time:** Day 1 (1–2 hours)

### Files to Create
- `.gitignore`, `.env.example`, `.env` (local only)
- `requirements.txt` (Groq + Gemini + LangGraph + ChromaDB + GitPython + Pydantic + Pytest)
- `src/__init__.py`, `src/config.py` (`pydantic-settings` fail-fast validation)
- `tests/test_setup.py`

### Tasks
- [x] Isolated `.venv` create karna (prefer Python 3.11/3.12 if 3.14 wheel issues aayein)
- [x] Dependencies install karke `GROQ_API_KEY` aur `GEMINI_API_KEY` configure karna
- [x] Clean local `git init` aur apna remote GitHub repository connect karna (`docs/` + Phase 0 commit)

### Definition of Done (Verification)
- `python -m pytest -v tests/test_setup.py` -> **2 passed** (`test_core_imports`, `test_settings_and_dirs`).
- **Break-and-Fix Drill:** `.env` se key hata kar `ValidationError` fail-fast verify karna.

---

## Phase 1: Ingestion Pipeline (Git Loader, Line-Aware Chunker, Chroma Indexer)
**Target Time:** Days 2–4 (6–8 hours)

### Files to Create
- `src/ingestion/__init__.py`
- `src/ingestion/git_loader.py` — `git clone --depth 1` (timeout=60s), file tree builder, noise filter (`.git`, `.venv`, `node_modules`, binaries, lock files, `>200 KB`)
- `src/ingestion/chunker.py` — Line-aware, context-enriched chunker (`60–80 lines`, `10–15 overlap`, `# File | Lines | Language` header, logical boundary split)
- `src/ingestion/embeddings.py` — Explicit Gemini Embedding wrapper (`20–25` batch size, `429` exponential backoff retry)
- `src/ingestion/vectorstore.py` — Chroma `PersistentClient` (`hnsw:space = "cosine"`, `embedding_model` metadata check)
- `tests/test_ingestion.py`

### Tasks
- [x] Ek small/medium public GitHub repo (`30–100` files) clone aur filter karna
- [x] Har chunk mein `repo_id`, `file_path`, `start_line`, `end_line`, `language` verify karna
- [x] Batched Gemini embeddings run karke ChromaDB mein store karna

### Definition of Done (Verification)
- `pytest tests/test_ingestion.py` passes + real repo par semantic query `collection.query(...)` relevant code chunk with exact line numbers return kare.
- **Resume Metrics Logged:** `files_indexed`, `total_chunks`, `indexing_time_sec`, `files_per_sec` (saved in `PROJECT_DECISIONS.md` Section 11).

---

## Phase 2: Core LangGraph Agent (MVP Working Brain!)
**Target Time:** Days 5–9 (10–12 hours)

### Files to Create
- `src/llm/factory.py` — `build_llm()` (`Groq openai/gpt-oss-120b` primary + `Gemini gemini-3.5-flash-lite` + `Groq qwen/qwen3.8-27b` fallback)
- `src/graph/state.py` — `AgentState` (`TypedDict` + `add_messages` + `seen_evidence` + `steps` + `verify_attempts`)
- `src/graph/tools.py` — State-injected `search_code` (`top_k=5`), `read_code` (line-numbered, max `150` lines, path-traversal guard), `grep_symbol` (max `20` matches, `re.escape` fallback), `list_files` (max `100` entries)
- `src/graph/nodes.py` — `agent` (with turn-boundary trimmer), `tools` (custom wrapper tracking `steps` & `seen_evidence`), `answer` (unbound tools, strict `[file:Lstart-Lend]`), `verify` (pure Python `$0` checker)
- `src/graph/workflow.py` — `StateGraph` + `route_after_agent`, `route_after_tools`, `route_after_verify` + `MemorySaver` (`recursion_limit=20`)
- `src/cli.py` — Interactive CLI runner for testing questions & multi-turn follow-ups
- `tests/test_graph.py` & `tests/test_verify.py`

### Tasks
- [x] `build_llm()` fallback chain + `AgentState` + 4 state-injected sandboxed tools banana
- [x] `agent`, `tools`, `answer`, `verify` nodes aur 3 conditional routers compile karna
- [x] CLI se live repo par 3 test cases + fake-citation Break-and-Fix verify karna

### Definition of Done (Verification)
- CLI se real repo par 3 test cases pass hon:
  1. Architecture/setup question -> multi-file citations verified
  2. Impact/symbol question -> `grep_symbol` + `read_code` chain working
  3. Unrelated question -> *"Codebase mein proof nahi mila"* (zero hallucination)
- **Break-and-Fix Drill:** Fake citation inject karke `verify` node ko `unverified_claims` catch karte dekhna; multi-turn follow-up par Groq `429` na aana.

---

## Phase 3: Incremental `git diff` Indexing (+ Optional Upgrade)
**Target Time:** Days 10–11 (4–5 hours)

### Files to Create / Update
- `src/ingestion/manifest.py` — `data/index_meta.json` (`commit_sha`, `embedding_model`) crash-safe commit
- `src/ingestion/incremental.py` — `git pull --ff-only`, `git diff --name-status --no-renames`, `delete-then-add` sync in Chroma, full re-index fallback if `old_sha` missing
- `tests/test_incremental.py`

### Tasks
- [x] Atomic manifest store (`os.replace`) aur incremental `git diff` sync pipeline implement karna
- [x] Add / shrinking Modify (zero ghost chunks) / Delete + full-fallback tests aur live benchmark log karna

### Definition of Done (Verification)
- Test repo mein 1 file Add, 1 Modify (shrink lines -> verify zero ghost chunks!), 1 Delete simulate karke sirf changed files re-embed hon.
- **Resume Metrics Logged:** Full index time/chunks vs Incremental `git diff` time/chunks (`%` reduction).

---

## Phase 4: FastAPI Backend + Streamlit UI + Persistent Checkpointer
**Target Time:** Days 12–14 (6–8 hours)

### Files to Create
- `src/api/schemas.py` — Pydantic request/response models (`IndexRequest`, `IndexResponse`, `QueryRequest`, `QueryResponse`)
- `src/api/main.py` — `POST /repos/index`, `POST /query`, `GET /repos`, `GET /repos/tree`, `GET /repos/snippet`, `GET /health` (clean `try/except`, HTTP `400`/`404`/`503`, zero stack trace leaks)
- `src/ui/client.py` & `src/ui/app.py` — Decoupled Streamlit UI (GitHub URL input, repo switcher, indexing summary card, repo file tree, chat interface, expandable verified code citations + steps/latency debug panel)
- `pyproject.toml` (`testpaths = ["tests"]`) + `tests/test_api.py`
- Upgrade `MemorySaver` -> `SqliteSaver` (`data/checkpoints.db`) in `workflow.py`

### Tasks
- [x] `SqliteSaver` checkpointer + FastAPI REST endpoints + strict Pydantic schemas banana
- [x] Decoupled Streamlit UI + Swagger/UI end-to-end tests (`tests/test_api.py`) verify karna

### Definition of Done (Verification)
- FastAPI Swagger (`/docs`) par `POST /repos/index` aur `POST /query` cleanly return karein.
- Streamlit UI se end-to-end repo index + multi-turn Q&A with clickable/expandable code snippets chale.

---

## Phase 5: Evaluation Suite (15–20 Queries across 3–4 Repos)
**Target Time:** Days 15–17 (6–8 hours)

### Files to Create
- `evals/__init__.py`, `evals/dataset.json` — 16 ground-truth questions across 4 public repos (`pallets/itsdangerous`, `pallets/markupsafe`, `tiangolo/asyncer`, `sahilgoury7/codebase-onboarding-agent-`) with expected `file_paths` & key facts + out-of-scope traps
- `evals/run_eval.py` & `tests/test_evals.py` — Automated runner measuring:
  1. **Retrieval Hit Rate / Recall@5** (expected file retrieved?)
  2. **Citation Verification Rate (%)** (`verify` pass rate — 0 fake paths)
  3. **Answer Correctness Score** (rubric / LLM-judge using Gemini Flash)
  4. **Latency (p50 / p95)** & **Avg Tool Steps**

### Tasks
- [x] 16-query ground-truth dataset + automated eval runner aur unit tests (`tests/test_evals.py`) banana
- [x] Live evaluation run karke real metrics `evals/results/latest_report.md` aur `README.md` mein log karna

### Definition of Done (Verification)
- `python -m evals.run_eval` runs cleanly and generates a saved JSON/Markdown report.
- **Resume Metrics Logged:** Real, reproducible baseline vs tuned numbers in `PROJECT_DECISIONS.md` & `README.md`.

---

## Phase 6: Docker Packaging, README & Final Interview Readiness
**Target Time:** Days 18–20 (4–6 hours)

### Files to Create
- `.dockerignore`, `Dockerfile` & `docker-compose.yml` (FastAPI + Streamlit + persisted `./data` volume)
- `README.md` — Problem statement, Mermaid architecture diagram, design tradeoffs, setup steps, live demo links, and measured Phase 5 benchmark table

### Tasks
- [x] `.dockerignore`, `Dockerfile`, `docker-compose.yml` aur production `README.md` complete karna
- [x] Full `pytest` suite (`38 passed`) + Render (Docker backend) & Streamlit Community Cloud deploy karna
- [ ] `INTERVIEW_PREP.md` ke saare Q&As (41 questions) bina notes dekhe 60-second crisp explanations mein drill karna

### Definition of Done (Verification)
- `docker compose up --build` / cloud deployment (`https://codebase-sg.streamlit.app/`) se app cleanly start ho aur ek sample query pass kare.
- `INTERVIEW_PREP.md` ke saare Q&As bina notes dekhe 60-second crisp explanations mein drill karna.
- Clean GitHub push (`main`) + resume bullet points drafted from **only measured metrics**.

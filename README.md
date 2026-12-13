# AuditSafe — Grounded RAG for GDPR Compliance Q&A

AuditSafe is a Retrieval-Augmented Generation (RAG) microservice that answers questions about the **EU General Data Protection Regulation (GDPR)**. Every answer is grounded in, and cites, the regulation text. When no relevant clause is found, the service **declines to answer instead of guessing**.

Built with **FastAPI, LangChain, FAISS and AWS Bedrock** (Claude 3 Sonnet + Amazon Titan Text Embeddings V2), packaged as a Docker container for deployment on AWS Fargate.

---

## Why this project

Compliance questions are high-stakes: a confident but wrong answer is worse than no answer. AuditSafe is designed around three ideas:

1. **Retrieve precisely, generate with full context.** Use parent-child chunking.
2. **Refuse when unsure.** Use a relevance threshold that skips the LLM when retrieval is weak.
3. **Stay grounded.** Use a strict, deterministic prompt that answers only from the retrieved text and cites sections.

---

## Architecture

```
                        ┌──────────────────────── Offline ingestion ────────────────────────┐
                        │                                                                    │
  data/gdpr.txt ──► Parent splitter (1,000 chars) ──► Child splitter (200 chars, 50 overlap)  │
                        │            │                          │                            │
                        │            ▼                          ▼                            │
                        │   metadata.json              Titan Text Embeddings V2              │
                        │  (parent_id → text)                   │                            │
                        │                                       ▼                            │
                        │                               FAISS index (children)               │
                        └────────────────────────────────────────────────────────────────────┘

  User query ──► FastAPI /query
                    │
                    ▼
           Embed query (Titan V2) ──► FAISS top-k=3 child chunks
                    │
                    ▼
           L2 distance ≤ 0.8 ?  ── no ──► "No relevant policy documents found" (LLM not called)
                    │ yes
                    ▼
           Map child → parent section (deduplicated)
                    │
                    ▼
           Claude 3 Sonnet (temperature 0, grounded system prompt)
                    │
                    ▼
           { answer, sources, latency_seconds }
```

### Parent-child (hierarchical) retrieval
Small chunks embed precisely but lose context, and large chunks keep context but retrieve poorly. AuditSafe uses both sizes:

| Layer | Size | Purpose |
|---|---|---|
| Child chunks | 200 chars, 50 overlap | Embedded in FAISS for precise semantic matching |
| Parent sections | 1,000 chars | Sent to the LLM so legal clauses are not cut mid-thought |

Each child stores its `parent_id`. At query time, matched children are mapped back to their parent sections, and those sections are deduplicated before being sent to the LLM.

### Hallucination guardrails
- **Relevance threshold:** FAISS L2 distance must be ≤ `0.8`. Off-topic queries (e.g. *"How do I bake a cake?"*) return no context, and the LLM is never called.
- **Grounded system prompt:** the model may answer *only* from the provided context. If the answer isn't there, it must say so, must not invent laws, and must cite sections where available.
- **Deterministic generation:** temperature `0.0`.

---

## Tech stack

| Layer | Technology |
|---|---|
| API | FastAPI, Pydantic, Uvicorn |
| Orchestration | LangChain (LCEL: prompt → LLM → output parser) |
| LLM | Claude 3 Sonnet via AWS Bedrock |
| Embeddings | Amazon Titan Text Embeddings V2 via AWS Bedrock |
| Vector store | FAISS (CPU) |
| Packaging | Docker (python:3.10-slim) |
| Cloud | AWS Bedrock, AWS Fargate |

---

## Project structure

```
AuditSafe-RAG/
├── app/
│   ├── main.py                 # FastAPI app: /, /query, /health
│   ├── models/api_schemas.py   # Pydantic request/response models
│   ├── services/
│   │   ├── ingestion.py        # Parent-child chunking + FAISS index build
│   │   ├── retrieval.py        # Vector search, threshold filter, parent lookup
│   │   └── generation.py       # Bedrock Claude chain with grounded prompt
│   └── static/index.html       # Minimal web UI
├── data/gdpr.txt               # Source corpus (full GDPR text)
├── faiss_index/                # Prebuilt FAISS index (child chunks)
├── metadata.json               # parent_id → parent section text
├── Dockerfile
└── requirements.txt
```

---

## API

### `POST /query`
```json
// Request
{ "query": "What is the right to erasure?" }

// Response
{
  "answer": "Under Article 17, the data subject has the right to obtain ... [Article 17]",
  "sources": ["<parent section text used as context>", "..."],
  "latency_seconds": 2.41
}
```
`query` must be at least 5 characters.

### `GET /health`
Returns `{"status": "healthy"}` once the index and models are loaded. Otherwise it returns `503`, which suits load-balancer health checks.

### `GET /`
Serves the web UI.

---

## Running locally

**Prerequisites**
- Python 3.10+
- AWS credentials with Bedrock access in `us-east-1`
- Model access enabled for **Claude 3 Sonnet** and **Titan Text Embeddings V2**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# (Optional) rebuild the index from data/gdpr.txt
python -m app.services.ingestion

# Start the API
uvicorn app.main:app --reload --port 8000
# Open http://localhost:8000
```

### With Docker
```bash
docker build -t auditsafe-rag .
docker run -p 8080:80 \
  -e AWS_ACCESS_KEY_ID=... -e AWS_SECRET_ACCESS_KEY=... -e AWS_DEFAULT_REGION=us-east-1 \
  auditsafe-rag
```
The FAISS index and parent metadata are baked into the image, so the container starts ready to serve without a separate ingestion step.

---

## Design notes

- **Startup loading:** the FAISS index, embeddings client and LLM chain load once at startup rather than per request.
- **Fail fast:** if the index fails to load, startup raises so the orchestrator restarts the container instead of serving broken responses.
- **Latency reporting:** every response includes `latency_seconds` for monitoring.

## Possible improvements
- Evaluate retrieval and answer quality on a labelled "golden" question set (e.g. RAGAS) and tune the threshold from that data.
- Move parent storage from `metadata.json` to a managed store (DynamoDB or S3) and load the index from S3.
- Add hybrid search (BM25 + vectors) and a re-ranker.
- Support multiple regulations with per-document metadata filtering.

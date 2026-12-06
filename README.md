# AuroraStays QnA

A retrieval-augmented generation (RAG) assistant that answers hotel-staff questions from AuroraStay's policy documents. Each answer is grounded in the retrieved policy text and shown alongside its source chunks.

Built as Project 4 (Deploying AI Solutions) of the PGP in AI/ML: Business Applications, UT Austin McCombs × Great Learning. AuroraStay Hotels is a fictional company from the course case study, and the policy PDFs and evaluation data are course-provided.

## Results

| Metric | Threshold | Baseline (test) | Improved (eval) | Improved (test, unseen) |
|---|---|---|---|---|
| Faithfulness | ≥ 0.85 | 0.929 | **0.990** | **0.980** |
| Contextual Recall | ≥ 0.80 | 0.763 | **0.923** | **0.941** |
| Contextual Precision | ≥ 0.75 | 0.569 | **0.762** | 0.718 |
| Answer Relevancy | ≥ 0.75 | 0.734 | **0.914** | **0.910** |
| Queries confidently answered (composite ≥ 0.75) | ≥ 50% | 70% | **90%** | **96.7%** |
| Mean composite | | 0.777 | 0.913 | 0.904 |

Scores are LLM-judged (DeepEval GEval, `gpt-4o` as judge) on 10 evaluation and 10 test questions. Improved scores are averages of 3 runs. Every design choice was made on the evaluation set only; the test set was used once at the end.

## How it works

1. **Parse.** Docling converts the four policy PDFs to markdown and keeps their tables.
2. **Chunk.** A custom section- and table-aware splitter limits each chunk to 120 tokens, because the embedding model reads at most 128. Every chunk is prefixed with `Document | Section`, table pieces repeat their header row, and navigation and metadata blocks are removed.
3. **Retrieve.**
   - `HarishMaths/Hotel-Policy-Embedding` + FAISS with maximal marginal relevance (MMR) retrieval, so near-duplicate chunks don't crowd the results.
   - Fused with BM25 keyword search by reciprocal rank fusion.
   - Re-ranked with the `BAAI/bge-reranker-base` cross-encoder, keeping the top `k = 8`.
   - Multi-part questions are first split into sub-questions.
4. **Look up properties.** When a question names a property by code, name or city, that property's row (check-in/out, parking, pets, breakfast) is added to the context directly.
5. **Generate.** `gpt-4o-mini` (temperature 0) answers from the retrieved context under strict grounding rules, answers the parts it can, and cites its source.
6. **Evaluate.** Answers are scored on faithfulness, contextual recall, contextual precision and answer relevancy, combined into a weighted composite that routes each answer to Auto Answer or Manual Lookup.
7. **Serve.** A Flask API (`backend/`) and a Streamlit UI (`frontend/`), each with its own Dockerfile, run in GitHub Codespaces. `backend/pipeline_config.json` records the selected improvements, so the API runs exactly the evaluated configuration.

### How the improvements were chosen

Each improvement was added one at a time on the evaluation set (3 runs each), with a decision rule fixed in advance. Cheap steps were kept unless they hurt the composite by more than 0.01. Steps that add a dependency, model or LLM call had to raise it by more than 0.01.

| Step | Composite (eval) | Decision |
|---|---|---|
| Baseline | 0.811 | |
| 1. Remove boilerplate chunks | 0.809 | kept |
| 2. MMR retrieval | 0.818 | kept |
| 3. "Answer the parts you can" rule | 0.839 | kept |
| 4. Property profile lookup | 0.865 | kept |
| 5. Hybrid BM25 + dense | 0.879 | kept |
| 6. Cross-encoder re-ranking | 0.904 | kept |
| 7. Query decomposition | 0.916 | kept |
| 8. `bge-small-en-v1.5` embeddings | 0.908 | dropped |

## Repository layout

```
backend/     Flask API: app.py, rag_utils.py (pipeline), pipeline_config.json, property_profiles.json,
             requirements.txt, Dockerfile, faiss_index/
frontend/    Streamlit UI: app.py, requirements.txt, Dockerfile
notebooks/   Full notebook: data understanding, RAG, evaluation, deployment, insights
data/raw/    Policy PDFs, evaluation.csv, test.csv
outputs/     Evaluation result tables (CSV) and an HTML export of the notebook
```

## Running it

### Backend (port 7860)
```sh
cd backend
docker build -t aurora-backend .
docker run -p 7860:7860 -e OPENAI_API_KEY=... -e OPENAI_API_BASE=https://api.openai.com/v1 aurora-backend
```

### Frontend (port 8501)
```sh
cd frontend
docker build -t aurora-frontend .
docker run -p 8501:8501 aurora-frontend
```

The frontend calls the backend at `http://localhost:7860`, so in Codespaces both run in the same environment.

### API endpoints

| Endpoint | Returns |
|---|---|
| `POST /v1/relevant_chunks` | The top-k chunks for a query |
| `POST /v1/answer_with_relevant_chunks` | The answer and its supporting chunks |
| `POST /v1/answer` | The answer only |

```sh
curl -X POST http://localhost:7860/v1/answer_with_relevant_chunks \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the pet fee at ASH-CHI Loop?", "k": 8}'
```

## Secrets

This repository contains no API keys. In GitHub Codespaces, add `OPENAI_API_KEY` and `OPENAI_API_BASE` as **Codespaces secrets**. When running locally, pass them as environment variables. `.env` and `config.json` are git-ignored.

## Re-running the notebook

The notebook was developed inside a course workspace. It reads data from `../data/raw` and writes the deployment files to `../artifacts/` (copied to `backend/` and `frontend/` here). It expects a `config.json` (or `.env`) with `OPENAI_API_KEY` and `OPENAI_API_BASE`, and Python 3.12 with the pinned packages in its first code cell.

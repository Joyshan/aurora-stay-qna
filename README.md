# AuroraStays QnA

A retrieval-augmented generation (RAG) assistant that answers hotel-staff questions from AuroraStay's policy documents. Each answer is grounded in the retrieved policy text and shown alongside its source chunks.

Built as Project 4 (Deploying AI Solutions) of the PGP in AI/ML: Business Applications, UT Austin McCombs × Great Learning. AuroraStay Hotels is a fictional company from the course case study, and the policy PDFs and evaluation data are course-provided.

## Results

| Metric | Threshold | Evaluation set | Test set (unseen) |
|---|---|---|---|
| Faithfulness | ≥ 0.85 | **0.931** | **0.899** |
| Contextual Recall | ≥ 0.80 | **0.801** | 0.633 |
| Contextual Precision | ≥ 0.75 | 0.671 | 0.486 |
| Answer Relevancy | ≥ 0.75 | **0.755** | 0.672 |
| Queries confidently answered (composite ≥ 0.75) | ≥ 50% | **70%** | **60%** |

Scores are LLM-judged (DeepEval GEval, `gpt-4o` as judge) on 10 evaluation and 10 test questions. Bold means the threshold was met. Answers stay faithful. The main weakness is retrieving single rows from the property tables. The full analysis and recommendations are at the end of the notebook.

## How it works

1. **Parse.** Docling converts the four policy PDFs to markdown and keeps their tables.
2. **Chunk.** A custom section- and table-aware splitter limits each chunk to 120 tokens, because the embedding model reads at most 128. Every chunk is prefixed with `Document | Section`, and table pieces repeat their header row.
3. **Embed and index.** Chunks are embedded with `HarishMaths/Hotel-Policy-Embedding` and stored in a FAISS index.
4. **Generate.** `gpt-4o-mini` (temperature 0) answers from the top `k = 6` chunks under strict grounding rules, and says so when the documents don't contain the answer.
5. **Evaluate.** Answers are scored on faithfulness, contextual recall, contextual precision and answer relevancy, then combined into a weighted composite that routes each answer to Auto Answer or Manual Lookup.
6. **Serve.** A Flask API (`backend/`) and a Streamlit UI (`frontend/`), each with its own Dockerfile, run in GitHub Codespaces.

## Repository layout

```
backend/     Flask API: app.py, rag_utils.py, requirements.txt, Dockerfile, faiss_index/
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
  -d '{"query": "What is the pet fee at ASH-CHI Loop?", "k": 6}'
```

## Secrets

This repository contains no API keys. In GitHub Codespaces, add `OPENAI_API_KEY` and `OPENAI_API_BASE` as **Codespaces secrets**. When running locally, pass them as environment variables. `.env` and `config.json` are git-ignored.

## Re-running the notebook

The notebook was developed inside a course workspace. It reads data from `../data/raw` and writes the deployment files to `../artifacts/` (copied to `backend/` and `frontend/` here). It expects a `config.json` (or `.env`) with `OPENAI_API_KEY` and `OPENAI_API_BASE`, and Python 3.12 with the pinned packages in its first code cell.

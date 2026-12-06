
FROM python:3.13.15-slim

WORKDIR /app
COPY . .

RUN pip install --no-cache-dir --upgrade pip

RUN pip install --no-cache-dir \
    torch \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt

ENV HF_HOME=/app/huggingface

# Download the models selected in pipeline_config.json at build time
# (embedding model always; cross-encoder re-ranker only if re-ranking was selected)
RUN python -c "\
import json; \
from sentence_transformers import SentenceTransformer, CrossEncoder; \
c = json.load(open('pipeline_config.json')); \
SentenceTransformer(c['embed_model'], device='cpu'); \
c['rerank'] and CrossEncoder(c['reranker_model'], device='cpu')"

# Force offline mode at runtime so it uses the cached model
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HUB_OFFLINE=1

CMD ["gunicorn", "-w", "1", "--timeout", "120", "-b", "0.0.0.0:7860", "app:rag_api"]


# =====================================================================
# Improved RAG pipeline: shared by the notebook and the deployed backend
# =====================================================================
import json
import re

from langchain_openai import ChatOpenAI

# ---------------------------------------------------------------------
# Generation rules
#   v1: the rules used for the baseline evaluation
#   v2: same rules, but rule 8 asks the model to answer the parts it can
#       instead of rejecting the whole question when one part is missing
# ---------------------------------------------------------------------
RULES_COMMON = """\
    1. Use ONLY the Retrieved Policy Information above. Do not use outside knowledge or general assumptions about hotels.
    2. If the question names a property (for example ASH-MIA Brickell or "Miami"), use only that property's values. Never transfer a fee, time, or limit from one property to another.
    3. Quote figures exactly as written (times, fees, caps, limits, deadlines), including units such as "per night", "per stay", "per person", and "local property time".
    4. Include the conditions and exceptions that change the answer (for example "subject to availability", "manager approval required", "verify the live property profile").
    5. If the question has more than one part, answer every part.
    6. Do not promise refunds, waivers, or outcomes that the policy says need approval. State who decides and what the guest or staff member should do next.
    7. Start with a direct answer in one to three sentences, then add only the supporting details that matter for this question. Leave out unrelated policy text."""

RULE_8 = {
    "v1": """
    8. If the retrieved information does not contain the answer, reply exactly: "The available policy documents do not contain enough information to answer this question. Please verify with the property team." Do not guess.""",
    "v2": """
    8. If the retrieved information answers only part of the question, answer that part fully and say briefly which part is not covered and that it should be verified with the property team. Only if nothing relevant was retrieved, reply exactly: "The available policy documents do not contain enough information to answer this question. Please verify with the property team." Never guess.""",
}

RULES_END = """
    9. If the retrieved pieces conflict, say so and give both values.
    10. Finish with one line starting "Source:" that names the document and section the answer came from."""


def build_rules(version="v1"):
    """Return the full rule text for a rules version ("v1" or "v2")."""
    return RULES_COMMON + RULE_8[version] + RULES_END


# ---------------------------------------------------------------------
# Step 4: property profile lookup
# ---------------------------------------------------------------------
def property_aliases(profile):
    """Names staff and guests use for a property, e.g. 'ASH-MIA Brickell, Miami FL'
    -> ['ASH-MIA Brickell', 'ASH-MIA', 'Brickell', 'Miami']."""
    label = profile["Property"]
    name_part, _, city_part = label.partition(",")
    code = name_part.split()[0]                       # ASH-MIA
    short_name = " ".join(name_part.split()[1:])      # Brickell
    city = " ".join(city_part.split()[:-1]) or city_part.strip()   # Miami (drop state code)
    return [a for a in [name_part.strip(), code, short_name, city] if a]


def match_properties(query, profiles):
    """Return the profiles whose code, name, or city is mentioned in the query."""
    hits = []
    for profile in profiles:
        for alias in property_aliases(profile):
            if re.search(r"(?<![A-Za-z0-9-])" + re.escape(alias) + r"(?![A-Za-z0-9-])", query, re.IGNORECASE):
                hits.append(profile)
                break
    return hits


def format_profile(profile):
    """Render one property row in the same 'Content / Metadata' format as retrieved chunks."""
    fields = "; ".join(f"{k}: {v}" for k, v in profile.items() if k != "Property")
    return (f"Content:\nProperty profile | {profile['Property']}\n{fields}\n\n"
            f"Metadata:\n{{'source': 'Room and Property Information Guide', 'section': '5. Property-specific matrix'}}")


# ---------------------------------------------------------------------
# Steps 2, 5, 6: candidate retrieval (MMR, BM25 hybrid, re-ranking)
# ---------------------------------------------------------------------
def reciprocal_rank_fusion(rank_lists, k_rrf=60):
    """Merge several ranked lists of chunks; chunks ranked high in any list rise to the top."""
    scores, by_text = {}, {}
    for ranked in rank_lists:
        for rank, doc in enumerate(ranked):
            scores[doc.page_content] = scores.get(doc.page_content, 0.0) + 1.0 / (k_rrf + rank + 1)
            by_text[doc.page_content] = doc
    return [by_text[t] for t in sorted(scores, key=scores.get, reverse=True)]


def bm25_tokenize(text):
    """Lower-case word/number tokens; keeps codes like 'ash-mia' and amounts like '$100' intact."""
    return re.findall(r"[a-z0-9$][a-z0-9$\-:.]*", text.lower())


def candidate_chunks(query, k, vectorstore, cfg, bm25=None, reranker=None):
    """Return the top-k chunks for one query according to the pipeline configuration."""
    widened = cfg["hybrid_bm25"] or cfg["rerank"]
    pool = max(k, cfg["candidate_pool"]) if widened else k   # wider pool only when a later stage re-orders it

    # Dense retrieval: plain similarity, or MMR to avoid near-duplicate chunks
    if cfg["mmr"]:
        dense = vectorstore.max_marginal_relevance_search(
            query, k=pool, fetch_k=pool * 3, lambda_mult=cfg["mmr_lambda"])
    else:
        dense = vectorstore.similarity_search(query, k=pool)
    ranked = dense

    # Hybrid: fuse with keyword (BM25) results so exact names and codes are not missed
    if cfg["hybrid_bm25"] and bm25 is not None:
        bm25.k = pool
        ranked = reciprocal_rank_fusion([dense, bm25.invoke(query)])

    # Re-rank the pool with a cross-encoder that reads query and chunk together
    if cfg["rerank"] and reranker is not None:
        scores = reranker.predict([(query, d.page_content) for d in ranked])
        ranked = [d for _, d in sorted(zip(scores, ranked), key=lambda pair: -pair[0])]

    return ranked[:k]


# ---------------------------------------------------------------------
# Step 7: split multi-part questions into sub-questions
# ---------------------------------------------------------------------
def decompose_query(query, llm):
    """Ask the LLM for 1-3 standalone sub-questions; fall back to the original query."""
    prompt = (
        "Split the hotel guest question below into the smallest set of standalone sub-questions "
        "needed to look up the answer in policy documents (1 to 3). Repeat the property name in each "
        "sub-question it applies to. If it is a single question, return it unchanged.\n"
        'Return only a JSON list of strings, for example ["...", "..."].\n\n'
        f"Question: {query}"
    )
    try:
        text = llm.invoke(prompt).content.strip()
        text = re.sub(r"^```(?:json)?|```$", "", text).strip()    # tolerate fenced JSON
        subs = [s for s in json.loads(text) if isinstance(s, str) and s.strip()]
        return subs[:3] or [query]
    except Exception:
        return [query]


# ---------------------------------------------------------------------
# Full retrieval + generation
# ---------------------------------------------------------------------
def retrieve_context(query, k, vectorstore, cfg, resources, llm=None):
    """Retrieve formatted context chunks for a query using every enabled improvement."""
    subs = decompose_query(query, llm) if (cfg["decompose"] and llm is not None) else [query]
    per_sub = [candidate_chunks(s, k, vectorstore, cfg, resources.get("bm25"), resources.get("reranker"))
               for s in subs]

    # Interleave sub-question results so each part contributes its best chunks first
    chunks, seen = [], set()
    for rank in range(k):
        for ranked in per_sub:
            if rank < len(ranked) and ranked[rank].page_content not in seen:
                seen.add(ranked[rank].page_content)
                chunks.append(ranked[rank])
    chunks = chunks[: k + 2 * (len(subs) - 1)]   # a little extra room per additional sub-question

    formatted = [f"Content:\n{d.page_content}\n\nMetadata:\n{d.metadata}" for d in chunks]
    if cfg["property_lookup"]:
        formatted = [format_profile(p) for p in match_properties(query, resources.get("properties", []))] + formatted
    return formatted


def generate_answer(query, retrieved_chunks, model, rules_version="v1"):
    """Prompt the LLM with the retrieved context and the chosen rule set."""
    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
{build_rules(rules_version)}

    Answer:
    """
    return model.invoke(prompt)


def rag_improved(query, k, vectorstore, cfg, resources, model_name="gpt-4o-mini",
                 temperature=0.0, top_p=1.0, max_tokens=512, api_key=None, base_url=None):
    """Improved RAG: configurable retrieval, property lookup, and rule set. Returns (answer, chunks)."""
    model = ChatOpenAI(model=model_name, temperature=temperature, top_p=top_p,
                       max_tokens=max_tokens, api_key=api_key, base_url=base_url)
    retrieved = retrieve_context(query, k, vectorstore, cfg, resources, llm=model)
    answer = generate_answer(query, retrieved, model, cfg["rules"])
    return answer.content, retrieved


# =====================================================================
# Backend glue: load the selected configuration and resources once
# =====================================================================
import os

from langchain_huggingface import HuggingFaceEmbeddings

with open("pipeline_config.json") as f:
    PIPELINE_CONFIG = json.load(f)          # improvements selected in the notebook
with open("property_profiles.json") as f:
    PROPERTY_PROFILES = json.load(f)        # rows of the property matrix

_resources = {}


def make_embeddings():
    """Embedding model used to build the saved index (with BGE's query prefix if applicable)."""
    query_kwargs = {"normalize_embeddings": True}
    if PIPELINE_CONFIG["embed_model"].startswith("BAAI/bge"):
        query_kwargs["prompt"] = PIPELINE_CONFIG["bge_query_prompt"]
    return HuggingFaceEmbeddings(
        model_name=PIPELINE_CONFIG["embed_model"],
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs=query_kwargs,
    )


def warm_up(vectorstore):
    """Build the BM25 index and load the re-ranker at startup instead of on the first request."""
    if _resources:
        return _resources
    _resources["properties"] = PROPERTY_PROFILES
    if PIPELINE_CONFIG["hybrid_bm25"]:
        from langchain_community.retrievers import BM25Retriever
        _resources["bm25"] = BM25Retriever.from_documents(
            list(vectorstore.docstore._dict.values()), preprocess_func=bm25_tokenize)
    if PIPELINE_CONFIG["rerank"]:
        from sentence_transformers import CrossEncoder
        _resources["reranker"] = CrossEncoder(PIPELINE_CONFIG["reranker_model"], device="cpu")
    return _resources


def _helper_llm():
    # Small model used only for query decomposition (if that step was selected)
    return ChatOpenAI(model="gpt-4o-mini", temperature=0,
                      api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_API_BASE"))


# Retrieve the top-k relevant chunks (same signature as before, used by /v1/relevant_chunks)
def retrieve(query: str, k: int = 2, vectorstore=None) -> list[str]:
    llm = _helper_llm() if PIPELINE_CONFIG["decompose"] else None
    return retrieve_context(query, k, vectorstore, PIPELINE_CONFIG, warm_up(vectorstore), llm=llm)


# Full RAG pipeline (same signature as before, used by the answer endpoints)
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    return rag_improved(
        query, k, vectorstore, PIPELINE_CONFIG, warm_up(vectorstore),
        model_name=model_name, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
        api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_API_BASE"),
    )

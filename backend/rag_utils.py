
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use ONLY the Retrieved Policy Information above. Do not use outside knowledge or general assumptions about hotels.
    2. If the question names a property (for example ASH-MIA Brickell or "Miami"), use only that property's values. Never transfer a fee, time, or limit from one property to another.
    3. Quote figures exactly as written (times, fees, caps, limits, deadlines), including units such as "per night", "per stay", "per person", and "local property time".
    4. Include the conditions and exceptions that change the answer (for example "subject to availability", "manager approval required", "verify the live property profile").
    5. If the question has more than one part, answer every part.
    6. Do not promise refunds, waivers, or outcomes that the policy says need approval. State who decides and what the guest or staff member should do next.
    7. Start with a direct answer in one to three sentences, then add only the supporting details that matter for this question. Leave out unrelated policy text.
    8. If the retrieved information does not contain the answer, reply exactly: "The available policy documents do not contain enough information to answer this question. Please verify with the property team." Do not guess.
    9. If the retrieved pieces conflict, say so and give both values.
    10. Finish with one line starting "Source:" that names the document and section the answer came from.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks

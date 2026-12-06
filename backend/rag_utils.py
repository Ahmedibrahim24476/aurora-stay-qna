
from langchain_openai import ChatOpenAI
import os

# Combine semantic similarity and keyword ranking for the full query and its parts.
def retrieve(query: str, k: int = 5, vectorstore=None) -> list[str]:
    import math
    import re
    from collections import Counter, defaultdict

    if vectorstore is None:
        raise ValueError('vectorstore is required')
    if k < 1:
        raise ValueError('k must be positive')

    documents = [vectorstore.docstore.search(vectorstore.index_to_docstore_id[i])
                 for i in sorted(vectorstore.index_to_docstore_id)]
    stop = {'a', 'an', 'and', 'are', 'at', 'be', 'can', 'do', 'does', 'for',
            'how', 'i', 'if', 'in', 'is', 'it', 'me', 'my', 'of', 'on', 'or',
            'the', 'to', 'was', 'what', 'when', 'where', 'will', 'with'}
    def tokens(text):
        return [x for x in re.findall(r'[a-z0-9]+', text.lower()) if x not in stop]
    def key(doc):
        return (doc.page_content, str(doc.metadata.get('source', '')))

    counts = [Counter(tokens(doc.page_content)) for doc in documents]
    lengths = [sum(c.values()) for c in counts]
    avg_len = sum(lengths) / max(len(lengths), 1)
    doc_frequency = Counter(t for c in counts for t in c)
    candidate_count = min(len(documents), max(10, 3 * k))
    fragments = [p.strip(' ,?.') for p in re.split(r'\b(?:and|also)\b|[?;]', query, flags=re.I)]
    queries = [query] + [p for p in fragments if len(tokens(p)) >= 2 and p.lower() != query.lower()]
    queries = list(dict.fromkeys(queries))
    scores = defaultdict(float)
    candidates = {}

    for search_query in queries:
        terms = set(tokens(search_query))
        lexical = []
        for doc, freq, length in zip(documents, counts, lengths):
            score = 0.0
            for term in terms:
                frequency = freq.get(term, 0)
                if frequency:
                    idf = math.log(1 + (len(documents) - doc_frequency[term] + 0.5) / (doc_frequency[term] + 0.5))
                    score += idf * frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * length / max(avg_len, 1)))
            if score:
                lexical.append((score, doc))
        lexical.sort(key=lambda item: item[0], reverse=True)
        semantic = vectorstore.similarity_search(search_query, k=candidate_count)
        for ranking in (semantic, [doc for _, doc in lexical[:candidate_count]]):
            for rank, doc in enumerate(ranking, 1):
                identity = key(doc)
                candidates[identity] = doc
                scores[identity] += 1.0 / (10 + rank)
    selected = sorted(scores, key=scores.get, reverse=True)[:k]
    return [f"Content:\n{candidates[item].page_content}\n\nMetadata:\n{candidates[item].metadata}"
            for item in selected]


# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an assistant helping AuroraStay hotel staff answer guest questions.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
        1. Answer using only the retrieved policy information, also when answering to well to give enough context about the info you are giving so that customers can be satisfied with the answer and understand the reasoning behind it.
        2. Give a clear, concise answer that directly addresses the question and always relate the answers to the relevant polices and guidelines.
        3. Include relevant conditions, deadlines, fees, exceptions, and required
       steps when they are supported by the retrieved information.
        4. Pay attention to property, room type, and rate plan. Do not assume
       that a policy applies to all properties or bookings and other related details such as pets.
        5. If a detail needed to answer is missing, say what is missing and ask
       for it when appropriate.
        6. for proterties that dont charge for pets and other unusual request state the policy that allows the free change and if there is a charge state the policy that gives power to enfore it but make sure the its in the relevant document
       "The available policy documents do not contain enough information
       to answer this question."
        8. If the retrieved passages conflict, describe the conflict without
       choosing one unless the passages provide a clear basis.
        9. Do not invent policies, fees, refunds, or exceptions.
        10. Cite the source document for each policy detail when source metadata
       is available. Do not invent a source or page number.
        11. Answer the specific question directly, including any relevant exceptions or special circumstances, such as pets or unusual requests, only when supported by the retrieved information, also look for relevant details eg policies about the specific problem.
        12. For every answer you give precision and clarity is highly important, avoid vague statement and are not in the retrived context.
        13. if a services in not in the documents porvided there is not need for further irrelenat information, that may now mislead the client simple say Check the live property profile or contact the property team rather than guessing.
        14. If the question asks about a specific property or amenity, answer each part using the applicable retrieved information and cite its source.
        15. If the retrieved information does not confirm a requested detail, state what is missing and advise staff to check the live property profile or contact the property team; do not guess.
        16. For complaints, include the relevant staff actions, documentation, escalation steps, and safety procedures when they appear in the retrieved information.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 5,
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

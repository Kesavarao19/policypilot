
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue
)

from src.config import (
    COLLECTION_NAME,
    TOP_K
)

from src.embeddings import generate_query_embedding

from src.vector_store import get_qdrant_client


# --------------------------------------------------
# 1. Retrieve relevant documents
# --------------------------------------------------

def retrieve_documents(
    client,
    query,
    top_k=TOP_K,
    score_threshold=0.4,
    source=None,
    page=None
):

    if not query.strip():
        raise ValueError("Query cannot be empty")

    if top_k < 1:
        raise ValueError("top_k must be positive")

    # Generate query embedding
    query_vector = generate_query_embedding(query)

    # Optional metadata filters
    conditions = []

    if source is not None:

        conditions.append(
            FieldCondition(
                key="source",
                match=MatchValue(value=source)
            )
        )

    if page is not None:

        conditions.append(
            FieldCondition(
                key="page",
                match=MatchValue(value=page)
            )
        )

    query_filter = (
        Filter(must=conditions)
        if conditions
        else None
    )

    # Search Qdrant
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        limit=top_k,
        score_threshold=score_threshold,
        query_filter=query_filter,
        with_payload=True,
        with_vectors=False
    ).points

    documents = []

    for result in results:

        payload = result.payload or {}

        documents.append({
            "text": payload["text"],
            "score": result.score,
            "metadata": {
                "source": payload["source"],
                "page": payload["page"],
                "chunk_id": payload["chunk_id"]
            }
        })

    return documents


# --------------------------------------------------
# 2. Retrieve vector chunks using graph metadata
# --------------------------------------------------

def retrieve_by_chunk_ids(client, chunk_ids):

    from uuid import uuid5, NAMESPACE_URL

    if not chunk_ids:
        return []

    point_ids = [
        str(uuid5(NAMESPACE_URL, chunk_id))
        for chunk_id in dict.fromkeys(chunk_ids)
    ]

    results = client.retrieve(
        collection_name=COLLECTION_NAME,
        ids=point_ids,
        with_payload=True,
        with_vectors=False
    )

    documents = []

    for result in results:

        payload = result.payload or {}

        documents.append({
            "text": payload["text"],
            "score": None,
            "metadata": {
                "source": payload["source"],
                "page": payload["page"],
                "chunk_id": payload["chunk_id"]
            }
        })

    return documents


# --------------------------------------------------
# 3. Build context for LLM
# --------------------------------------------------

def build_context(documents):

    context = []

    for index, document in enumerate(
        documents,
        start=1
    ):

        metadata = document["metadata"]

        context.append(
            f"[Source {index}]\n"
            f"Document: {metadata['source']}\n"
            f"Page: {metadata['page']}\n"
            f"Content: {document['text']}"
        )

    return "\n\n".join(context)


# --------------------------------------------------
# 4. Test retrieval
# --------------------------------------------------

if __name__ == "__main__":

    client = get_qdrant_client()

    try:

        query = input("Enter your question: ")

        documents = retrieve_documents(
            client,
            query
        )

        print("\nRETRIEVAL SUMMARY")
        print("=" * 60)

        print("Query:", query)
        print("Retrieved chunks:", len(documents))

        if not documents:

            print("No relevant documents found.")

        for index, document in enumerate(
            documents,
            start=1
        ):

            print("\n" + "-" * 60)

            print("Rank:", index)

            print(
                "Similarity score:",
                round(document["score"], 4)
            )

            print(
                "Page:",
                document["metadata"]["page"]
            )

            print(
                "Chunk ID:",
                document["metadata"]["chunk_id"]
            )

            print("\nContent:")
            print(document["text"])

        print("\nFINAL CONTEXT")
        print("=" * 60)

        print(build_context(documents))

    finally:

        client.close()

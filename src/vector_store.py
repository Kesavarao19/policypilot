
from uuid import uuid5, NAMESPACE_URL

from qdrant_client import QdrantClient

from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct
)

from src.config import (
    QDRANT_PATH,
    COLLECTION_NAME
)


# Initialize local Qdrant
def get_qdrant_client():

    return QdrantClient(
        path=str(QDRANT_PATH)
    )


# Create collection
def create_collection(client, vector_size=384):

    if not client.collection_exists(
        COLLECTION_NAME
    ):

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE
            )
        )

        print("Collection created:", COLLECTION_NAME)

    else:

        print("Collection already exists")


# Store embeddings and metadata
def store_embeddings(client, chunks, embeddings):

    if len(chunks) != len(embeddings):

        raise ValueError(
            "Chunk and embedding counts do not match"
        )

    points = []

    for chunk, embedding in zip(chunks, embeddings):

        chunk_id = chunk["metadata"]["chunk_id"]

        point_id = str(
            uuid5(NAMESPACE_URL, chunk_id)
        )

        point = PointStruct(
            id=point_id,

            vector=embedding.tolist(),

            payload={
                "text": chunk["text"],
                **chunk["metadata"]
            }
        )

        points.append(point)

    # Store in batches
    batch_size = 100

    for start in range(0, len(points), batch_size):

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[start:start + batch_size],
            wait=True
        )

    print("Vectors stored:", len(points))


# Count stored vectors
def get_collection_count(client):

    result = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    )

    return result.count


# Main execution
if __name__ == "__main__":

    from src.document_loader import load_pdf
    from src.preprocessing import preprocess
    from src.chunking import create_chunks
    from src.embeddings import generate_embeddings

    documents = load_pdf()

    documents = preprocess(documents)

    chunks = create_chunks(documents)

    embeddings = generate_embeddings(chunks)

    client = get_qdrant_client()

    try:

        create_collection(
            client,
            vector_size=embeddings.shape[1]
        )

        store_embeddings(
            client,
            chunks,
            embeddings
        )

        print("\nVECTOR DATABASE SUMMARY")
        print("-" * 40)

        print("Collection:", COLLECTION_NAME)

        print("Vector dimensions:", embeddings.shape[1])

        print(
            "Total stored vectors:",
            get_collection_count(client)
        )

    finally:

        client.close()

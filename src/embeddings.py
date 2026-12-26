
from functools import lru_cache
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embedding_model():

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu"
    )

    return model


def generate_embeddings(chunks):

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return embeddings


def generate_query_embedding(query):

    model = get_embedding_model()

    embedding = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return embedding


if __name__ == "__main__":

    from src.document_loader import load_pdf
    from src.preprocessing import preprocess
    from src.chunking import create_chunks

    documents = load_pdf()

    documents = preprocess(documents)

    chunks = create_chunks(documents)

    embeddings = generate_embeddings(chunks)

    print("\nEMBEDDING SUMMARY")
    print("-" * 40)

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)
    print("Embedding dimensions:", embeddings.shape[1])

    print("\nSample embedding:")
    print(embeddings[0][:10])

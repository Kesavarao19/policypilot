
from functools import lru_cache

from sentence_transformers import CrossEncoder

from src.config import (
    RERANK_MODEL,
    RERANK_DOCUMENT_TOP_K,
    RERANK_GRAPH_TOP_K,
    RERANK_BATCH_SIZE
)


@lru_cache(maxsize=1)
def get_reranker_model():

    print("Loading Cross-Encoder reranker...")

    model = CrossEncoder(
        RERANK_MODEL,
        device="cpu",
        max_length=512
    )

    print("Reranker loaded successfully")

    return model

def split_into_passages(text, max_words=80, overlap=15):

    if not 0 <= overlap < max_words:
        raise ValueError("Invalid passage overlap")

    words = text.split()

    if not words:
        return []

    passages = []

    step = max_words - overlap

    for start in range(0, len(words), step):

        end = start + max_words

        passage = " ".join(words[start:end])

        passages.append(passage)

        if end >= len(words):
            break

    return passages



def rerank_documents(
    question,
    documents,
    top_k=RERANK_DOCUMENT_TOP_K
):

    if not documents or top_k <= 0:
        return []

    model = get_reranker_model()

    pairs = []
    document_indices = []
    passages_list = []

    # Create smaller passages from each document

    for index, document in enumerate(documents):

        passages = split_into_passages(
            document["text"]
        )

        for passage in passages:

            pairs.append((question, passage))

            document_indices.append(index)

            passages_list.append(passage)

    if not pairs:
        return []

    # Score all question-passage pairs

    scores = model.predict(
        pairs,
        batch_size=RERANK_BATCH_SIZE,
        show_progress_bar=False
    )

    best_scores = {}
    best_passages = {}

    # Find the highest passage score per document

    for index, score, passage in zip(
        document_indices,
        scores,
        passages_list
    ):

        score = float(score)

        if (
            index not in best_scores
            or score > best_scores[index]
        ):

            best_scores[index] = score

            best_passages[index] = passage

    ranked_documents = []

    for index, document in enumerate(documents):

        if index not in best_scores:
            continue

        item = document.copy()

        item["rerank_score"] = best_scores[index]

        item["best_passage"] = best_passages[index]

        ranked_documents.append(item)

    ranked_documents.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return ranked_documents[:top_k]


def create_graph_text(item):

    relationship = item["relationship"].replace(
        "_", " "
    )

    return (
        f"{item['source']} "
        f"{relationship} "
        f"{item['target']}. "
        f"{item['evidence']}"
    )


def rerank_relationships(
    question,
    relationships,
    top_k=RERANK_GRAPH_TOP_K
):

    if not relationships or top_k <= 0:
        return []

    model = get_reranker_model()

    pairs = [
    (question, item["evidence"])
    for item in relationships
]

    scores = model.predict(
        pairs,
        batch_size=RERANK_BATCH_SIZE,
        show_progress_bar=False
    )

    ranked_relationships = []

    for item, score in zip(relationships, scores):

        relationship = item.copy()

        relationship["rerank_score"] = float(score)

        ranked_relationships.append(relationship)

    ranked_relationships.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return ranked_relationships[:top_k]


if __name__ == "__main__":

    question = "What is the annual leave policy?"

    documents = [
        {
            "text": "Employees receive a monthly salary."
        },
        {
            "text": "Employees are entitled to 12 "
                    "working days of paid annual leave."
        },
        {
            "text": "The probation period is three months."
        },
        {
            "text": "Employees receive compensatory leave "
                    "for working on public holidays."
        }
    ]

    results = rerank_documents(
        question,
        documents,
        top_k=4
    )

    print("\nRERANKING RESULTS")
    print("=" * 50)

    for index, item in enumerate(results, start=1):

        print(f"\nRank {index}")
        print("Text:", item["text"])
        print(
            "Rerank score:",
            round(item["rerank_score"], 4)
        )

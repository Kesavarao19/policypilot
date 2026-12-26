
import time
import numpy as np
from src.config import MULTI_HOP_ENABLED

from src.graph_traversal import MultiHopGraphRetriever

from src.config import (
    VECTOR_TOP_K,
    GRAPH_TOP_K,
    LINKED_TOP_K,
    VECTOR_SCORE_THRESHOLD,
    GRAPH_SCORE_THRESHOLD,
    RERANK_ENABLED
)

from src.vector_store import get_qdrant_client

from src.knowledge_graph import get_neo4j_driver

from src.retriever import (
    retrieve_documents,
    retrieve_by_chunk_ids,
    build_context
)

from src.graph_retriever import (
    SemanticGraphRetriever,
    build_graph_context
)

from src.embeddings import get_embedding_model

from src.reranker import (
    get_reranker_model,
    rerank_documents,
    rerank_relationships
)


# ==============================================
# DOCUMENT DEDUPLICATION
# ==============================================

def deduplicate_documents(documents):

    unique_documents = []
    seen_ids = set()
    seen_texts = set()

    for document in documents:

        chunk_id = document["metadata"]["chunk_id"]

        text = " ".join(
            document["text"].split()
        ).casefold()

        if chunk_id in seen_ids or text in seen_texts:
            continue

        seen_ids.add(chunk_id)
        seen_texts.add(text)

        unique_documents.append(document)

    return unique_documents


# ==============================================
# GRAPH RELATIONSHIP DEDUPLICATION
# ==============================================


def deduplicate_relationships(relationships):

    unique_relationships = []

    seen_facts = set()

    for item in relationships:

        fact_id = item.get("fact_id")

        if fact_id:

            key = ("fact_id", fact_id)

        else:

            key = (
                item["source"],
                item["relationship"],
                item["target"],
                item["document"],
                " ".join(
                    item["evidence"].split()
                ).casefold()
            )

        if key in seen_facts:
            continue

        seen_facts.add(key)

        unique_relationships.append(item)

    return unique_relationships


# ==============================================
# GRAPH-LINKED CHUNK IDS
# ==============================================

def get_linked_chunk_ids(relationships):

    chunk_ids = []

    for item in relationships:

        chunk_ids.extend(
            item.get("vector_chunk_ids") or []
        )

    return list(dict.fromkeys(chunk_ids))


# ==============================================
# RANK GRAPH-LINKED DOCUMENTS
# ==============================================

def rank_linked_documents(
    question,
    documents,
    top_k=LINKED_TOP_K
):

    if not documents or top_k <= 0:
        return []

    model = get_embedding_model()

    query_embedding = model.encode(
        question,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    texts = [
        document["text"]
        for document in documents
    ]

    embeddings = model.encode(
        texts,
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    scores = np.dot(
        embeddings,
        query_embedding
    )

    ranked_indices = np.argsort(scores)[::-1]

    results = []

    for index in ranked_indices:

        score = float(scores[index])

        if score < VECTOR_SCORE_THRESHOLD:
            continue

        document = documents[index].copy()

        document["score"] = score

        document["retrieval_type"] = "graph_linked"

        results.append(document)

        if len(results) >= top_k:
            break

    return results


# ==============================================
# HYBRID RETRIEVER
# ==============================================

class HybridRetriever:

    def __init__(self, qdrant_client, neo4j_driver):

        self.qdrant_client = qdrant_client

        self.graph_retriever = SemanticGraphRetriever(
        neo4j_driver
        )

        # Initialize multi-hop graph traversal

        self.graph_traversal = None

        if MULTI_HOP_ENABLED:

            self.graph_traversal = MultiHopGraphRetriever(
                neo4j_driver,
                self.graph_retriever
                    )

        # Load Cross-Encoder reranker

        if RERANK_ENABLED:

            get_reranker_model()

        print("Hybrid Retriever initialized successfully")

        print("Reranking enabled:", RERANK_ENABLED)

        print("Multi-hop enabled:", MULTI_HOP_ENABLED)


    
    def retrieve(self, question):

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty")

        start_time = time.perf_counter()

        # ======================================
        # 1. QDRANT SEMANTIC RETRIEVAL
        # ======================================

        vector_documents = retrieve_documents(
            self.qdrant_client,
            question,
            top_k=VECTOR_TOP_K,
            score_threshold=VECTOR_SCORE_THRESHOLD
        )

        for document in vector_documents:

            document["retrieval_type"] = "vector"

        
        # ======================================
        # 2. SEMANTIC GRAPH RETRIEVAL
        # ======================================

        seed_relationships = self.graph_retriever.retrieve(
            question,
            top_k=GRAPH_TOP_K,
            score_threshold=GRAPH_SCORE_THRESHOLD
        )

        for item in seed_relationships:

            item["hop"] = 0

            item["retrieval_type"] = "graph_semantic"


        # ======================================
        # 2.1 MULTI-HOP GRAPH TRAVERSAL
        # ======================================

        expanded_relationships = []

        graph_expansion_time = 0.0

        if MULTI_HOP_ENABLED and self.graph_traversal is not None:

            expansion_start = time.perf_counter()

            expanded_relationships = self.graph_traversal.expand(
                question,
                seed_relationships
            )

            graph_expansion_time = (
                time.perf_counter() - expansion_start
            )


        # ======================================
        # 2.2 COMBINE GRAPH RELATIONSHIPS
        # ======================================

        graph_relationships = (
            seed_relationships + expanded_relationships
        )

        maximum_hop = max(
            (
                item.get("hop", 0)
                for item in expanded_relationships
            ),
            default=0
        )


        # ======================================
        # 3. GET GRAPH-LINKED CHUNK IDS
        # ======================================

        linked_chunk_ids = get_linked_chunk_ids(
            graph_relationships
        )

        # ======================================
        # 4. RETRIEVE SUPPORTING DOCUMENTS
        # ======================================

        linked_documents = retrieve_by_chunk_ids(
            self.qdrant_client,
            linked_chunk_ids
        )

        # Exclude already retrieved chunks

        existing_ids = {
            document["metadata"]["chunk_id"]
            for document in vector_documents
        }

        linked_documents = [
            document
            for document in linked_documents
            if document["metadata"]["chunk_id"]
            not in existing_ids
        ]

        linked_candidates = len(linked_documents)

        # ======================================
        # 5. RANK GRAPH-LINKED DOCUMENTS
        # ======================================

        linked_documents = rank_linked_documents(
            question,
            linked_documents
        )

        # ======================================
        # 6. COMBINE AND DEDUPLICATE
        # ======================================

        all_documents = deduplicate_documents(
            vector_documents + linked_documents
        )

        all_documents.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        graph_relationships = deduplicate_relationships(
            graph_relationships
        )

        # Record candidate counts before reranking

        candidate_documents = len(all_documents)

        candidate_relationships = len(
            graph_relationships
        )

        initial_retrieval_time = (
            time.perf_counter() - start_time
        )

        # ======================================
        # 7. CROSS-ENCODER RERANKING
        # ======================================

        rerank_time = 0.0

        if RERANK_ENABLED:

            rerank_start = time.perf_counter()

            all_documents = rerank_documents(
                question,
                all_documents
            )

            graph_relationships = rerank_relationships(
                question,
                graph_relationships
            )

            rerank_time = (
                time.perf_counter() - rerank_start
            )

        # ======================================
        # 8. BUILD OPTIMIZED CONTEXT
        # ======================================

        document_context = build_context(
            all_documents
        )

        graph_context = build_graph_context(
            graph_relationships
        )

        context = (
            "DOCUMENT CONTEXT\n"
            "====================\n"
            f"{document_context}\n\n"
            "KNOWLEDGE GRAPH CONTEXT\n"
            "====================\n"
            f"{graph_context}"
        )

        # ======================================
        # 9. CALCULATE STATISTICS
        # ======================================

        before_count = (
            candidate_documents
            + candidate_relationships
        )

        after_count = (
            len(all_documents)
            + len(graph_relationships)
        )

        context_reduction = (
            ((before_count - after_count) / before_count) * 100
            if before_count > 0
            else 0.0
        )

        total_retrieval_time = (
            time.perf_counter() - start_time
        )

        # ======================================
        # 10. RETURN STRUCTURED RESULTS
        # ======================================

        return {
            "question": question,

            "documents": all_documents,

            "relationships": graph_relationships,

            "context": context,

            "statistics": {

                "vector_documents":
                    len(vector_documents),

                "linked_candidates":
                    linked_candidates,

                "linked_documents":
                    len(linked_documents),

                "candidate_documents":
                    candidate_documents,

                "candidate_relationships":
                    candidate_relationships,

                "unique_documents":
                    len(all_documents),

                "graph_relationships":
                    len(graph_relationships),

                "context_items_before":
                    before_count,

                "context_items_after":
                    after_count,

                "context_reduction_percent":
                    round(context_reduction, 2),

                "context_characters":
                    len(context),

                "rerank_enabled":
                    RERANK_ENABLED,

                "initial_retrieval_time":
                    round(initial_retrieval_time, 3),

                "rerank_time":
                    round(rerank_time, 3),

                "total_retrieval_time":
                    round(total_retrieval_time, 3),
                

                "multi_hop_enabled":
                    MULTI_HOP_ENABLED,

                "seed_relationships":
                    len(seed_relationships),

                "expanded_relationships":
                    len(expanded_relationships),

                "maximum_hop":
                    maximum_hop,

                "graph_expansion_time":
                    round(graph_expansion_time, 3),

                "final_expanded_relationships":
                    sum(
                        item.get("retrieval_type") == "graph_expansion"
                        for item in graph_relationships
                    ),

            }
        }


# ==============================================
# TEST HYBRID RETRIEVAL
# ==============================================


if __name__ == "__main__":

    qdrant_client = get_qdrant_client()

    try:

        neo4j_driver = get_neo4j_driver()

        try:

            retriever = HybridRetriever(
                qdrant_client,
                neo4j_driver
            )

            print("\n" + "=" * 50)
            print("POLICYPILOT - HYBRID RETRIEVAL")
            print("=" * 50)
            print("Type 'exit' to stop.")

            while True:

                question = input(
                    "\nEnter your question: "
                ).strip()

                if question.lower() == "exit":
                    break

                if not question:
                    continue

                result = retriever.retrieve(question)

                # Print retrieval statistics

                print("\n" + "=" * 50)
                print("HYBRID RETRIEVAL SUMMARY")
                print("=" * 50)

                for name, value in result["statistics"].items():

                    print(f"{name}: {value}")

                # Print retrieved documents

                print("\n" + "=" * 50)
                print("RETRIEVED DOCUMENTS")
                print("=" * 50)

                for index, document in enumerate(
                    result["documents"], start=1
                ):

                    print(f"\nDocument {index}")

                    print(
                        "Page:",
                        document["metadata"]["page"]
                    )

                    print(
                        "Similarity score:",
                        round(document["score"], 4)
                    )

                    if "rerank_score" in document:

                        print(
                            "Rerank score:",
                            round(document["rerank_score"], 4)
                        )

                    # Correct position for best passage

                    if "best_passage" in document:

                        print(
                            "Best matching passage:",
                            document["best_passage"]
                        )

                    print(
                        "Type:",
                        document["retrieval_type"]
                    )

                    print(
                        "Text:",
                        document["text"]
                    )

                # Print graph relationships

                print("\n" + "=" * 50)
                print("RETRIEVED GRAPH RELATIONSHIPS")
                print("=" * 50)

                for index, item in enumerate(
                    result["relationships"], start=1
                ):

                    print(f"\nRelationship {index}")

                    print("Source:", item["source"])

                    print(
                        "Relationship:",
                        item["relationship"]
                    )

                    print("Target:", item["target"])

                    print("Evidence:", item["evidence"])

                    print("Pages:", item["pages"])

                    print(
                    "Retrieval type:",
                    item.get("retrieval_type", "graph_semantic")
                    )

                    print(
                        "Hop:",
                        item.get("hop", 0)
                    )

                    print(
                        "Similarity score:",
                        round(item["score"], 4)
                    )

                    if "rerank_score" in item:

                        print(
                            "Rerank score:",
                            round(item["rerank_score"], 4)
                        )

                # Print final context

                print("\n" + "=" * 50)
                print("FINAL OPTIMIZED CONTEXT")
                print("=" * 50)

                print(result["context"])

        finally:

            neo4j_driver.close()

    finally:

        qdrant_client.close()

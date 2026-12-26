
import json
import csv
import time

from pathlib import Path
from statistics import mean

import src.hybrid_retriever as hybrid_module

from src.config import (
    VECTOR_TOP_K,
    VECTOR_SCORE_THRESHOLD
)

from src.vector_store import get_qdrant_client

from src.knowledge_graph import get_neo4j_driver

from src.retriever import retrieve_documents

from src.hybrid_retriever import HybridRetriever

from src.graph_traversal import MultiHopGraphRetriever

from src.reranker import get_reranker_model


# ==========================================
# EVALUATION CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

QUESTIONS_PATH = BASE_DIR / "test_questions.json"

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EVALUATION_TOP_K = 3


# ==========================================
# LOAD TEST QUESTIONS
# ==========================================

def load_test_questions():

    with open(
        QUESTIONS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ==========================================
# EVALUATION METRICS
# ==========================================

def calculate_hit_at_k(
    retrieved_pages,
    expected_pages,
    k
):

    retrieved = retrieved_pages[:k]

    expected = set(expected_pages)

    return int(
        any(
            page in expected
            for page in retrieved
        )
    )


def calculate_reciprocal_rank(
    retrieved_pages,
    expected_pages,
    k
):

    expected = set(expected_pages)

    for rank, page in enumerate(
        retrieved_pages[:k],
        start=1
    ):

        if page in expected:

            return 1.0 / rank

    return 0.0


def calculate_recall_at_k(
    retrieved_pages,
    expected_pages,
    k
):

    expected = set(expected_pages)

    if not expected:

        return 0.0

    retrieved = set(
        retrieved_pages[:k]
    )

    relevant = retrieved.intersection(
        expected
    )

    return len(relevant) / len(expected)


# ==========================================
# RETRIEVAL CONFIGURATIONS
# ==========================================

def retrieve_configuration(
    configuration,
    question,
    qdrant_client,
    hybrid_retriever
):

    start_time = time.perf_counter()

    statistics = {}

    # Configuration A: Vector-only

    if configuration == "vector_only":

        documents = retrieve_documents(
            qdrant_client,
            question,
            top_k=VECTOR_TOP_K,
            score_threshold=VECTOR_SCORE_THRESHOLD
        )

        relationships = []

    else:

        # Configuration B: Hybrid RAG

        if configuration == "hybrid":

            hybrid_module.RERANK_ENABLED = False

            hybrid_module.MULTI_HOP_ENABLED = False

        # Configuration C: Hybrid + Reranking

        elif configuration == "hybrid_rerank":

            hybrid_module.RERANK_ENABLED = True

            hybrid_module.MULTI_HOP_ENABLED = False

        # Configuration D: Complete PolicyPilot

        elif configuration == "complete":

            hybrid_module.RERANK_ENABLED = True

            hybrid_module.MULTI_HOP_ENABLED = True

        else:

            raise ValueError(
                f"Unknown configuration: {configuration}"
            )

        result = hybrid_retriever.retrieve(
            question
        )

        documents = result["documents"]

        relationships = result["relationships"]

        statistics = result["statistics"]

    retrieval_time = (
        time.perf_counter() - start_time
    )

    return {
        "documents": documents,
        "relationships": relationships,
        "retrieval_time": retrieval_time,
        "statistics": statistics
    }


# ==========================================
# EVALUATE SINGLE QUESTION
# ==========================================

def evaluate_question(
    configuration,
    test_case,
    qdrant_client,
    hybrid_retriever
):

    question = test_case["question"]

    expected_pages = test_case[
        "expected_pages"
    ]

    result = retrieve_configuration(
        configuration,
        question,
        qdrant_client,
        hybrid_retriever
    )

    documents = result["documents"]

    relationships = result["relationships"]

    retrieved_pages = [

        document["metadata"]["page"]

        for document in documents
    ]

    hit_at_1 = calculate_hit_at_k(
        retrieved_pages,
        expected_pages,
        k=1
    )

    hit_at_3 = calculate_hit_at_k(
        retrieved_pages,
        expected_pages,
        k=EVALUATION_TOP_K
    )

    reciprocal_rank = (
        calculate_reciprocal_rank(
            retrieved_pages,
            expected_pages,
            k=EVALUATION_TOP_K
        )
    )

    recall_at_3 = calculate_recall_at_k(
        retrieved_pages,
        expected_pages,
        k=EVALUATION_TOP_K
    )

    statistics = result["statistics"]

    return {

        "configuration": configuration,

        "question_id": test_case["id"],

        "question": question,

        "category": test_case["category"],

        "expected_pages": expected_pages,

        "retrieved_pages": retrieved_pages,

        "hit_at_1": hit_at_1,

        "hit_at_3": hit_at_3,

        "reciprocal_rank_at_3": round(
            reciprocal_rank, 4
        ),

        "recall_at_3": round(
            recall_at_3, 4
        ),

        "retrieval_time": round(
            result["retrieval_time"], 4
        ),

        "document_count": len(documents),

        "graph_count": len(relationships),

        "expanded_relationships":
            statistics.get(
                "expanded_relationships", 0
            ),

        "final_expanded_relationships":
            statistics.get(
                "final_expanded_relationships", 0
            ),

        "maximum_hop":
            statistics.get(
                "maximum_hop", 0
            )
    }


# ==========================================
# CALCULATE CONFIGURATION SUMMARY
# ==========================================

def summarize_results(
    configuration,
    results
):

    return {

        "configuration": configuration,

        "total_questions": len(results),

        "hit_at_1": round(
            mean(
                item["hit_at_1"]
                for item in results
            ), 4
        ),

        "hit_at_3": round(
            mean(
                item["hit_at_3"]
                for item in results
            ), 4
        ),

        "mrr_at_3": round(
            mean(
                item["reciprocal_rank_at_3"]
                for item in results
            ), 4
        ),

        "recall_at_3": round(
            mean(
                item["recall_at_3"]
                for item in results
            ), 4
        ),

        "average_retrieval_time": round(
            mean(
                item["retrieval_time"]
                for item in results
            ), 4
        ),

        "average_graph_count": round(
            mean(
                item["graph_count"]
                for item in results
            ), 2
        ),

        "questions_with_expansion": sum(
            item["expanded_relationships"] > 0
            for item in results
        ),

        "questions_with_final_expansion": sum(
            item["final_expanded_relationships"] > 0
            for item in results
        ),

        "questions_with_two_hops": sum(
            item["maximum_hop"] >= 2
            for item in results
        )
    }


# ==========================================
# SAVE EVALUATION RESULTS
# ==========================================

def save_results(
    all_results,
    summaries
):

    details_path = (
        RESULTS_DIR / "retrieval_details.json"
    )

    with open(
        details_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4,
            ensure_ascii=False
        )

    summary_path = (
        RESULTS_DIR / "retrieval_summary.csv"
    )

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                summaries[0].keys()
            )
        )

        writer.writeheader()

        writer.writerows(summaries)

    print("\nResults saved successfully")

    print(details_path)

    print(summary_path)


# ==========================================
# PRINT FINAL COMPARISON
# ==========================================

def print_comparison(summaries):

    print("\n" + "=" * 85)

    print("POLICYPILOT - RETRIEVAL EVALUATION")

    print("=" * 85)

    print(
        f"{'Configuration':<20}"
        f"{'Hit@1':>10}"
        f"{'Hit@3':>10}"
        f"{'MRR@3':>10}"
        f"{'Recall@3':>12}"
        f"{'Time(s)':>12}"
    )

    print("-" * 85)

    for item in summaries:

        print(
            f"{item['configuration']:<20}"
            f"{item['hit_at_1']:>10.4f}"
            f"{item['hit_at_3']:>10.4f}"
            f"{item['mrr_at_3']:>10.4f}"
            f"{item['recall_at_3']:>12.4f}"
            f"{item['average_retrieval_time']:>12.4f}"
        )


# ==========================================
# MAIN EVALUATION
# ==========================================

def main():

    test_questions = load_test_questions()

    if not test_questions:

        raise ValueError(
            "No evaluation questions found."
        )

    configurations = [

        "vector_only",

        "hybrid",

        "hybrid_rerank",

        "complete"
    ]

    all_results = []

    summaries = []

    # Preserve original configuration

    original_rerank = (
        hybrid_module.RERANK_ENABLED
    )

    original_multi_hop = (
        hybrid_module.MULTI_HOP_ENABLED
    )

    qdrant_client = get_qdrant_client()

    try:

        neo4j_driver = get_neo4j_driver()

        try:

            hybrid_module.RERANK_ENABLED = True

            hybrid_module.MULTI_HOP_ENABLED = True

            hybrid_retriever = HybridRetriever(
                qdrant_client,
                neo4j_driver
            )

            # Ensure traversal is initialized

            if hybrid_retriever.graph_traversal is None:

                hybrid_retriever.graph_traversal = (
                    MultiHopGraphRetriever(
                        neo4j_driver,
                        hybrid_retriever.graph_retriever
                    )
                )

            get_reranker_model()

            # Warm up each configuration
            # Warm-up timings are not recorded.

            print("\nWarming up retrieval models...")

            for configuration in configurations:

                retrieve_configuration(
                    configuration,
                    "What does the personnel policy cover?",
                    qdrant_client,
                    hybrid_retriever
                )

            # Rotate configuration order between
            # questions to reduce ordering bias.

            for index, test_case in enumerate(
                test_questions
            ):

                offset = index % len(configurations)

                ordered_configs = (
                    configurations[offset:]
                    + configurations[:offset]
                )

                print("\n" + "=" * 60)

                print(
                    test_case["id"],
                    test_case["question"]
                )

                print("=" * 60)

                for configuration in ordered_configs:

                    result = evaluate_question(
                        configuration,
                        test_case,
                        qdrant_client,
                        hybrid_retriever
                    )

                    all_results.append(result)

                    print(
                        f"{configuration:<18} | "
                        f"Hit@3: {result['hit_at_3']} | "
                        f"RR: {result['reciprocal_rank_at_3']:.4f} | "
                        f"Time: {result['retrieval_time']:.4f}s"
                    )

            # Summarize each configuration

            for configuration in configurations:

                results = [

                    item

                    for item in all_results

                    if item["configuration"]
                    == configuration
                ]

                summaries.append(
                    summarize_results(
                        configuration,
                        results
                    )
                )

            print_comparison(summaries)

            save_results(
                all_results,
                summaries
            )

        finally:

            neo4j_driver.close()

    finally:

        hybrid_module.RERANK_ENABLED = (
            original_rerank
        )

        hybrid_module.MULTI_HOP_ENABLED = (
            original_multi_hop
        )

        qdrant_client.close()


if __name__ == "__main__":

    main()

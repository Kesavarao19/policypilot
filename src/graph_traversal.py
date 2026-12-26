
import numpy as np
from collections import defaultdict

from src.config import (
    NEO4J_DATABASE,
    GRAPH_MAX_HOPS,
    GRAPH_EXPANSION_TOP_K,
    GRAPH_EXPANSION_THRESHOLD,
    GRAPH_MAX_NEIGHBORS
)

from src.embeddings import get_embedding_model

from src.graph_retriever import (
    create_relationship_text
)


class MultiHopGraphRetriever:

    def __init__(self, driver, semantic_retriever=None):

        self.driver = driver
        self.model = get_embedding_model()

        self.embedding_cache = {}
        self.adjacency_index = defaultdict(list)

        if semantic_retriever is None:
            from src.graph_retriever import SemanticGraphRetriever
            semantic_retriever = SemanticGraphRetriever(driver)

        for item, embedding in zip(
            semantic_retriever.relationships,
            semantic_retriever.embeddings
        ):

            fact_id = item.get("fact_id")

            if not fact_id:
                continue

            self.embedding_cache[fact_id] = embedding

            for entity_id in {
                item["source_id"],
                item["target_id"]
            }:
                self.adjacency_index[entity_id].append(item)

        print("Multi-Hop Graph Retriever initialized")

        print("Traversal mode: In-memory")

        print(
            "Cached graph embeddings:",
            len(self.embedding_cache)
        )

        print(
            "Indexed entities:",
            len(self.adjacency_index)
        )


    # ==========================================
    # GET CONNECTED RELATIONSHIPS FROM NEO4J
    # ==========================================

    def get_neighbors(
        self,
        entity_ids,
        excluded_fact_ids
    ):

        neighbors = {}

        for entity_id in entity_ids:

            for item in self.adjacency_index.get(
                entity_id, []
            ):

                fact_id = item["fact_id"]

                if fact_id in excluded_fact_ids:
                    continue

                neighbors[fact_id] = item

        results = sorted(
            neighbors.values(),
            key=lambda item: item["fact_id"]
        )

        return results[:GRAPH_MAX_NEIGHBORS]
    # ==========================================
    # SEMANTIC RANKING OF CONNECTED RELATIONSHIPS
    # ==========================================

    def rank_relationships(
        self,
        query_embedding,
        relationships,
        top_k
    ):

        if not relationships or top_k <= 0:
            return []

        # Identify missing embeddings

        missing_items = [

            item

            for item in relationships

            if item["fact_id"]
            not in self.embedding_cache
        ]

        # Generate embeddings only when necessary

        if missing_items:

            texts = [
                create_relationship_text(item)
                for item in missing_items
            ]

            embeddings = self.model.encode(
                texts,
                batch_size=16,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False
            )

            for item, embedding in zip(
                missing_items,
                embeddings
            ):

                self.embedding_cache[
                    item["fact_id"]
                ] = embedding

        results = []

        # Calculate cosine similarity

        for item in relationships:

            embedding = self.embedding_cache[
                item["fact_id"]
            ]

            score = float(
                np.dot(
                    embedding,
                    query_embedding
                )
            )

            if score < GRAPH_EXPANSION_THRESHOLD:
                continue

            relationship = item.copy()

            relationship["score"] = score

            results.append(relationship)

        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return results[:top_k]


    # ==========================================
    # MULTI-HOP GRAPH EXPANSION
    # ==========================================

    def expand(
        self,
        question,
        seed_relationships,
        max_hops=GRAPH_MAX_HOPS,
        top_k=GRAPH_EXPANSION_TOP_K
    ):

        if (
            not question.strip()
            or not seed_relationships
            or max_hops <= 0
            or top_k <= 0
        ):
            return []

        # Generate question embedding

        query_embedding = self.model.encode(
            question,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        visited_fact_ids = set()

        visited_entity_ids = set()

        frontier = set()

        expanded_relationships = []

        # ======================================
        # INITIALIZE SEED ENTITIES
        # ======================================

        for item in seed_relationships:

            fact_id = item.get("fact_id")

            if fact_id:

                visited_fact_ids.add(fact_id)

            for key in ("source_id", "target_id"):

                entity_id = item.get(key)

                if entity_id:

                    frontier.add(entity_id)

        visited_entity_ids.update(frontier)

        # ======================================
        # EXPLORE GRAPH HOP BY HOP
        # ======================================

        for hop in range(1, max_hops + 1):

            if not frontier:
                break

            remaining = (
                top_k - len(expanded_relationships)
            )

            if remaining <= 0:
                break

            # Retrieve actual connected facts

            neighbors = self.get_neighbors(
                frontier,
                visited_fact_ids
            )

            if not neighbors:
                break

            # Reserve capacity for later hops

            hops_left = max_hops - hop + 1

            hop_budget = max(
                1,
                remaining // hops_left
            )

            # Rank connected relationships

            ranked_neighbors = self.rank_relationships(
                query_embedding,
                neighbors,
                top_k=hop_budget
            )

            # Avoid revisiting examined facts

            visited_fact_ids.update(
                item["fact_id"]
                for item in neighbors
            )

            next_frontier = set()

            for item in ranked_neighbors:

                item["hop"] = hop

                item["retrieval_type"] = (
                    "graph_expansion"
                )

                expanded_relationships.append(item)

                # Find new connected entities

                for key in (
                    "source_id",
                    "target_id"
                ):

                    entity_id = item.get(key)

                    if (
                        entity_id
                        and entity_id
                        not in visited_entity_ids
                    ):

                        next_frontier.add(entity_id)

            visited_entity_ids.update(
                next_frontier
            )

            frontier = next_frontier

        # Rank all discovered relationships

        expanded_relationships.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return expanded_relationships[:top_k]


# ==============================================
# TEST MULTI-HOP GRAPH TRAVERSAL
# ==============================================

if __name__ == "__main__":

    import time

    from src.config import (
        GRAPH_TOP_K,
        GRAPH_SCORE_THRESHOLD
    )

    from src.knowledge_graph import (
        get_neo4j_driver
    )

    from src.graph_retriever import (
        SemanticGraphRetriever
    )

    driver = get_neo4j_driver()

    try:

        semantic_retriever = (
            SemanticGraphRetriever(driver)
        )

        traversal = MultiHopGraphRetriever(
            driver,
            semantic_retriever
        )

        print("\n" + "=" * 50)
        print("POLICYPILOT - MULTI-HOP GRAPH TRAVERSAL")
        print("=" * 50)

        print("Maximum configured hops:", GRAPH_MAX_HOPS)

        print("Type 'exit' to stop.")

        while True:

            question = input(
                "\nEnter your question: "
            ).strip()

            if question.lower() == "exit":
                break

            if not question:
                continue

            start_time = time.perf_counter()

            # Semantic seed retrieval

            seeds = semantic_retriever.retrieve(
                question,
                top_k=GRAPH_TOP_K,
                score_threshold=GRAPH_SCORE_THRESHOLD
            )

            semantic_time = (
                time.perf_counter() - start_time
            )

            # Multi-hop graph expansion

            expansion_start = time.perf_counter()

            expanded = traversal.expand(
                question,
                seeds
            )

            expansion_time = (
                time.perf_counter() - expansion_start
            )

            total_time = (
                time.perf_counter() - start_time
            )

            # ==================================
            # PRINT SEED RELATIONSHIPS
            # ==================================

            print("\n" + "=" * 50)
            print("SEED RELATIONSHIPS")
            print("=" * 50)

            for index, item in enumerate(
                seeds, start=1
            ):

                print(f"\nSeed {index}")

                print("Hop: 0")

                print(
                    item["source"],
                    "--",
                    item["relationship"],
                    "-->",
                    item["target"]
                )

                print(
                    "Score:",
                    round(item["score"], 4)
                )

                print(
                    "Evidence:",
                    item["evidence"]
                )

                print(
                    "Pages:",
                    item["pages"]
                )

            # ==================================
            # PRINT EXPANDED RELATIONSHIPS
            # ==================================

            print("\n" + "=" * 50)
            print("EXPANDED RELATIONSHIPS")
            print("=" * 50)

            if not expanded:

                print(
                    "No additional relevant "
                    "connected relationships found."
                )

            for index, item in enumerate(
                expanded, start=1
            ):

                print(f"\nRelationship {index}")

                print(
                    "Hop:",
                    item["hop"]
                )

                print(
                    item["source"],
                    "--",
                    item["relationship"],
                    "-->",
                    item["target"]
                )

                print(
                    "Score:",
                    round(item["score"], 4)
                )

                print(
                    "Evidence:",
                    item["evidence"]
                )

                print(
                    "Document:",
                    item["document"]
                )

                print(
                    "Pages:",
                    item["pages"]
                )

                print(
                    "Retrieval type:",
                    item["retrieval_type"]
                )

            # ==================================
            # PRINT TRAVERSAL STATISTICS
            # ==================================

            print("\n" + "=" * 50)
            print("GRAPH TRAVERSAL SUMMARY")
            print("=" * 50)

            print(
                "Total seed facts:",
                len(seeds)
            )

            print(
                "Total expanded facts:",
                len(expanded)
            )

            print(
                "Total graph facts:",
                len(seeds) + len(expanded)
            )

            print(
                "One-hop facts:",
                sum(
                    item["hop"] == 1
                    for item in expanded
                )
            )

            print(
                "Two-hop facts:",
                sum(
                    item["hop"] == 2
                    for item in expanded
                )
            )

            print(
                "Maximum expansion depth:",
                max(
                    (
                        item["hop"]
                        for item in expanded
                    ),
                    default=0
                )
            )

            print(
                "Semantic retrieval time:",
                round(semantic_time, 3),
                "seconds"
            )

            print(
                "Graph expansion time:",
                round(expansion_time, 3),
                "seconds"
            )

            print(
                "Total retrieval time:",
                round(total_time, 3),
                "seconds"
            )

    finally:

        driver.close()

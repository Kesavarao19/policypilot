
import numpy as np

from src.config import NEO4J_DATABASE, TOP_K
from src.knowledge_graph import get_neo4j_driver
from src.embeddings import get_embedding_model



def load_graph_relationships(driver):

    query = """
    MATCH (a:Entity)-[r:RELATED_TO]->(b:Entity)

    RETURN
        r.fact_id AS fact_id,

        a.entity_id AS source_id,
        a.name AS source,
        a.entity_type AS source_type,

        r.predicate AS relationship,

        b.entity_id AS target_id,
        b.name AS target,
        b.entity_type AS target_type,

        r.evidence AS evidence,
        r.document AS document,
        r.pages AS pages,
        r.chunk_id AS chunk_id,
        r.vector_chunk_ids AS vector_chunk_ids
    """

    with driver.session(
        database=NEO4J_DATABASE
    ) as session:

        results = session.run(query)

        return [
            record.data()
            for record in results
        ]



def create_relationship_text(item):

    relationship = item["relationship"].replace(
        "_", " "
    )

    return (
        f"{item['source']} "
        f"{relationship} "
        f"{item['target']}. "
        f"{item['evidence']}"
    )


class SemanticGraphRetriever:

    def __init__(self, driver):

        self.model = get_embedding_model()

        self.relationships = load_graph_relationships(
            driver
        )

        if not self.relationships:
            raise ValueError(
                "No graph relationships found"
            )

        print(
            "Loaded relationships:",
            len(self.relationships)
        )

        texts = [
            create_relationship_text(item)
            for item in self.relationships
        ]

        self.embeddings = self.model.encode(
            texts,
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        print(
            "Graph embedding shape:",
            self.embeddings.shape
        )

    def retrieve(
        self,
        question,
        top_k=TOP_K,
        score_threshold=0.25
    ):

        if not question.strip():
            return []

        query_embedding = self.model.encode(
            question,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        scores = np.dot(
            self.embeddings,
            query_embedding
        )

        ranked_indices = np.argsort(
            scores
        )[::-1][:top_k]

        results = []

        for index in ranked_indices:

            score = float(scores[index])

            if score < score_threshold:
                continue

            item = self.relationships[index].copy()

            item["score"] = score

            results.append(item)

        return results


def build_graph_context(relationships):

    context = []

    for index, item in enumerate(
        relationships, start=1
    ):

        pages = ", ".join(
            str(page)
            for page in (item["pages"] or [])
        )

        context.append(
            f"[Graph Source {index}]\n"
            f"Source: {item['source']}\n"
            f"Relationship: {item['relationship']}\n"
            f"Target: {item['target']}\n"
            f"Evidence: {item['evidence']}\n"
            f"Document: {item['document']}\n"
            f"Pages: {pages}"
        )

    return "\n\n".join(context)


if __name__ == "__main__":

    driver = get_neo4j_driver()

    try:

        retriever = SemanticGraphRetriever(driver)

        while True:

            question = input(
                "\nEnter your question: "
            ).strip()

            if question.lower() == "exit":
                break

            if not question:
                continue

            results = retriever.retrieve(
                question,
                top_k=5
            )

            print("\n" + "=" * 50)
            print("SEMANTIC GRAPH RETRIEVAL")
            print("=" * 50)

            if not results:

                print("No relevant relationships found.")
                continue

            for index, item in enumerate(
                results, start=1
            ):

                print(f"\nResult {index}")
                print("Source:", item["source"])
                print("Relationship:", item["relationship"])
                print("Target:", item["target"])
                print("Evidence:", item["evidence"])
                print("Pages:", item["pages"])
                print("Score:", round(item["score"], 4))

            print("\nGRAPH CONTEXT\n")

            print(build_graph_context(results))

    finally:

        driver.close()

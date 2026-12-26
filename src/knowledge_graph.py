import os
import json
import hashlib

from neo4j import GraphDatabase

from src.config import (
    NEO4J_URI,
    NEO4J_USERNAME,
    NEO4J_PASSWORD,
    NEO4J_DATABASE
)


# --------------------------------------------------
# 1. Connect to Neo4j
# --------------------------------------------------

def get_neo4j_driver():
    if not NEO4J_URI or not NEO4J_PASSWORD:
        raise ValueError("Neo4j credentials are missing")

    if not (NEO4J_URI.startswith("neo4j+s://") or NEO4J_URI.startswith("neo4j+ssc://")):
        raise ValueError("Use your Neo4j Aura Cloud URI (neo4j+s:// or neo4j+ssc://)")

    uri = NEO4J_URI
    allow_ssc = os.getenv("NEO4J_ALLOW_SSC", "").strip().lower() in {"1", "true", "yes"}

    # Dev-only fallback for networks with TLS inspection/self-signed proxy certs
    if allow_ssc and uri.startswith("neo4j+s://"):
        uri = "neo4j+ssc://" + uri[len("neo4j+s://"):]
        print("Warning: Using neo4j+ssc:// (relaxed TLS verification) for:", uri)
    else:
        print("Connecting to:", uri)

    driver = GraphDatabase.driver(
        uri,
        auth=(NEO4J_USERNAME, NEO4J_PASSWORD),
        connection_timeout=30,
    )

    try:
        driver.verify_connectivity()
        print("Connected to Neo4j Aura Cloud successfully")
        return driver
    except Exception:
        driver.close()
        raise


# --------------------------------------------------
# 2. Generate unique entity ID
# --------------------------------------------------

def generate_entity_id(name, entity_type):

    normalized_name = " ".join(
        name.casefold().split()
    )

    normalized_type = " ".join(
        entity_type.casefold().split()
    )

    content = json.dumps([
        normalized_name,
        normalized_type
    ])

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# 3. Create database constraints
# --------------------------------------------------

def create_constraints(driver):

    queries = [

        """
        CREATE CONSTRAINT entity_id_unique
        IF NOT EXISTS
        FOR (e:Entity)
        REQUIRE e.entity_id IS UNIQUE
        """,

        """
        CREATE CONSTRAINT chunk_id_unique
        IF NOT EXISTS
        FOR (c:GraphChunk)
        REQUIRE c.chunk_id IS UNIQUE
        """

    ]

    with driver.session(
        database=NEO4J_DATABASE
    ) as session:

        for query in queries:

            session.run(query).consume()

    print("Database constraints created")


# --------------------------------------------------
# 4. Prepare graph records
# --------------------------------------------------

def prepare_graph_records(graph_data):

    records = []

    for item in graph_data:

        metadata = item["metadata"]

        source_id = generate_entity_id(
            item["source"],
            item["source_type"]
        )

        target_id = generate_entity_id(
            item["target"],
            item["target_type"]
        )

        fact_content = json.dumps([
            source_id,
            item["relationship"],
            target_id,
            item["evidence"],
            metadata["chunk_id"]
        ], ensure_ascii=False)

        fact_id = hashlib.sha256(
            fact_content.encode("utf-8")
        ).hexdigest()

        records.append({

            "fact_id": fact_id,

            "source_id": source_id,
            "source_name": item["source"],
            "source_type": item["source_type"],

            "target_id": target_id,
            "target_name": item["target"],
            "target_type": item["target_type"],

            "predicate": item["relationship"],
            "evidence": item["evidence"],

            "document": metadata["source"],

            "chunk_id": metadata["chunk_id"],

            "page": metadata["page"],

            "pages": metadata.get(
                "pages",
                [metadata["page"]]
            ),

            "vector_chunk_ids": metadata.get(
                "vector_chunk_ids",
                [metadata["chunk_id"]]
            )

        })

    return records


# --------------------------------------------------
# 5. Insert graph records
# --------------------------------------------------

def insert_batch(tx, records):

    query = """
    UNWIND $records AS row

    MERGE (source:Entity {
        entity_id: row.source_id
    })

    SET source.name = row.source_name,
        source.entity_type = row.source_type

    MERGE (target:Entity {
        entity_id: row.target_id
    })

    SET target.name = row.target_name,
        target.entity_type = row.target_type

    MERGE (chunk:GraphChunk {
        chunk_id: row.chunk_id
    })

    SET chunk.document = row.document,
        chunk.pages = row.pages,
        chunk.vector_chunk_ids = row.vector_chunk_ids

    MERGE (source)-[r:RELATED_TO {
        fact_id: row.fact_id
    }]->(target)

    SET r.predicate = row.predicate,
        r.evidence = row.evidence,
        r.document = row.document,
        r.pages = row.pages,
        r.chunk_id = row.chunk_id,
        r.vector_chunk_ids = row.vector_chunk_ids

    MERGE (source)-[:MENTIONED_IN]->(chunk)

    MERGE (target)-[:MENTIONED_IN]->(chunk)
    """

    result = tx.run(
        query,
        records=records
    )

    return result.consume().counters


# --------------------------------------------------
# 6. Store complete knowledge graph
# --------------------------------------------------

def store_knowledge_graph(
    driver,
    graph_data,
    batch_size=100
):

    if not graph_data:

        print("No graph data available")
        return

    records = prepare_graph_records(
        graph_data
    )

    total_nodes_created = 0

    total_relationships_created = 0

    with driver.session(
        database=NEO4J_DATABASE
    ) as session:

        for start in range(
            0,
            len(records),
            batch_size
        ):

            batch = records[
                start:start + batch_size
            ]

            counters = session.execute_write(
                insert_batch,
                batch
            )

            total_nodes_created += (
                counters.nodes_created
            )

            total_relationships_created += (
                counters.relationships_created
            )

            print(
                f"Processed "
                f"{min(start + batch_size, len(records))}"
                f"/{len(records)} records"
            )

    print("\nGRAPH INSERTION SUMMARY")

    print(
        "New nodes:",
        total_nodes_created
    )

    print(
        "New relationships:",
        total_relationships_created
    )


# --------------------------------------------------
# 7. Get knowledge graph statistics
# --------------------------------------------------

def get_graph_statistics(driver):

    queries = {

        "entities": """
            MATCH (n:Entity)
            RETURN count(n) AS total
        """,

        "graph_chunks": """
            MATCH (n:GraphChunk)
            RETURN count(n) AS total
        """,

        "policy_relationships": """
            MATCH ()-[r:RELATED_TO]->()
            RETURN count(r) AS total
        """,

        "chunk_connections": """
            MATCH ()-[r:MENTIONED_IN]->()
            RETURN count(r) AS total
        """

    }

    statistics = {}

    with driver.session(
        database=NEO4J_DATABASE
    ) as session:

        for name, query in queries.items():

            record = session.run(
                query
            ).single()

            statistics[name] = record["total"]

    return statistics


# --------------------------------------------------
# 8. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    from src.document_loader import load_pdf

    from src.preprocessing import preprocess

    from src.chunking import (
        create_chunks,
        create_graph_chunks
    )

    from src.entity_extraction import (
        load_cache,
        get_cache_key
    )

    documents = load_pdf()

    documents = preprocess(documents)

    chunks = create_chunks(documents)

    graph_chunks = create_graph_chunks(chunks)

    # Load successful extractions from cache
    cache = load_cache()

    graph_data = []

    missing_chunks = []

    for chunk in graph_chunks:

        cache_key = get_cache_key(chunk)

        if cache_key not in cache:

            missing_chunks.append(
                chunk["metadata"]["chunk_id"]
            )

            continue

        for relationship in cache[cache_key]:

            graph_data.append({

                **relationship,

                "metadata": chunk["metadata"].copy()

            })

    print("Total graph chunks:", len(graph_chunks))

    print("Available relationships:", len(graph_data))

    print("Unprocessed chunks:", len(missing_chunks))

    if not graph_data:

        print(
            "Run entity_extraction.py first"
        )

        raise SystemExit(0)

    driver = get_neo4j_driver()

    try:

        print("Connected to Neo4j successfully")

        create_constraints(driver)

        store_knowledge_graph(
            driver,
            graph_data
        )

        statistics = get_graph_statistics(
            driver
        )

        print("\nKNOWLEDGE GRAPH SUMMARY")
        print("=" * 50)

        for name, count in statistics.items():

            print(f"{name}: {count}")

    finally:

        driver.close()

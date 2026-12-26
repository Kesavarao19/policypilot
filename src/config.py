import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env",override=True)

PDF_PATH = BASE_DIR / os.getenv(
    "PDF_PATH", "data/HR_Policy.pdf"
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL")

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "all-MiniLM-L6-v2"
)

QDRANT_PATH = BASE_DIR / os.getenv(
    "QDRANT_PATH", "qdrant_data"
)

COLLECTION_NAME = os.getenv(
    "COLLECTION_NAME", "iima_hr_policy"
)

GRAPH_CHUNK_SIZE = int(
    os.getenv("GRAPH_CHUNK_SIZE", 4000)
)

GRAPH_CHUNK_OVERLAP = int(
    os.getenv("GRAPH_CHUNK_OVERLAP", 200)
)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))
TOP_K = int(os.getenv("TOP_K", 5))

NEO4J_URI = os.getenv("NEO4J_URI")

NEO4J_USERNAME = os.getenv(
    "NEO4J_USERNAME", "neo4j"
)

NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

NEO4J_DATABASE = os.getenv(
    "NEO4J_DATABASE", "neo4j"
)

VECTOR_TOP_K = int(os.getenv("VECTOR_TOP_K", 5))

GRAPH_TOP_K = int(os.getenv("GRAPH_TOP_K", 5))

LINKED_TOP_K = int(os.getenv("LINKED_TOP_K", 3))

VECTOR_SCORE_THRESHOLD = float(
    os.getenv("VECTOR_SCORE_THRESHOLD", 0.30)
)

GRAPH_SCORE_THRESHOLD = float(
    os.getenv("GRAPH_SCORE_THRESHOLD", 0.40)
)

LLM_TEMPERATURE = float(
    os.getenv("LLM_TEMPERATURE", 0)
)

MAX_COMPLETION_TOKENS = int(
    os.getenv("MAX_COMPLETION_TOKENS", 1024)
)

RERANK_ENABLED = (
    os.getenv("RERANK_ENABLED", "true").lower()
    == "true"
)

RERANK_MODEL = os.getenv(
    "RERANK_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

RERANK_DOCUMENT_TOP_K = int(
    os.getenv("RERANK_DOCUMENT_TOP_K", 3)
)

RERANK_GRAPH_TOP_K = int(
    os.getenv("RERANK_GRAPH_TOP_K", 3)
)

RERANK_BATCH_SIZE = int(
    os.getenv("RERANK_BATCH_SIZE", 4)
)

MULTI_HOP_ENABLED = (
    os.getenv("MULTI_HOP_ENABLED", "true").lower()
    == "true"
)

GRAPH_MAX_HOPS = int(
    os.getenv("GRAPH_MAX_HOPS", 2)
)

GRAPH_EXPANSION_TOP_K = int(
    os.getenv("GRAPH_EXPANSION_TOP_K", 5)
)

GRAPH_EXPANSION_THRESHOLD = float(
    os.getenv("GRAPH_EXPANSION_THRESHOLD", 0.30)
)

GRAPH_MAX_NEIGHBORS = int(
    os.getenv("GRAPH_MAX_NEIGHBORS", 100)
)
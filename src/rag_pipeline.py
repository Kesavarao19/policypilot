
import re
import time
import unicodedata

from groq import (
    Groq,
    RateLimitError,
    APIConnectionError,
    APITimeoutError,
    APIStatusError
)

from src.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_TEMPERATURE,
    MAX_COMPLETION_TOKENS
)

from src.prompts import (
    SYSTEM_PROMPT,
    build_user_prompt
)

from src.vector_store import get_qdrant_client
from src.knowledge_graph import get_neo4j_driver
from src.hybrid_retriever import HybridRetriever


INSUFFICIENT_INFORMATION = (
    "The provided policy documents do not contain "
    "sufficient information to answer this question."
)


def get_groq_client():

    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing")

    if not GROQ_MODEL:
        raise ValueError("GROQ_MODEL is missing")

    return Groq(
        api_key=GROQ_API_KEY,
        max_retries=0,
        timeout=90.0
    )


def build_source_map(retrieval_result):

    sources = {}

    for index, document in enumerate(
        retrieval_result["documents"], start=1
    ):

        metadata = document["metadata"]

        sources[f"Source {index}"] = {
            "document": metadata["source"],
            "pages": [metadata["page"]],
            "type": "document",
            "evidence": document["text"]
        }

    for index, item in enumerate(
        retrieval_result["relationships"], start=1
    ):

        sources[f"Graph Source {index}"] = {
            "document": item["document"],
            "pages": item["pages"],
            "type": "knowledge_graph",
            "evidence": item["evidence"]
        }

    return sources

def normalize_citations(answer):

    pattern = (
        r"[\[【［]\s*"
        r"((?:Graph\s+)?Source)\s*(\d+)"
        r"\s*[\]】］]"
    )

    def replace_citation(match):

        source_type = " ".join(
            match.group(1).split()
        ).title()

        source_number = int(match.group(2))

        return f"[{source_type} {source_number}]"

    return re.sub(
        pattern,
        replace_citation,
        answer,
        flags=re.IGNORECASE
    )
def validate_citations(answer, source_map):

    answer = normalize_citations(answer)

    references = list(
        dict.fromkeys(
            re.findall(
                r"\[((?:Graph )?Source \d+)\]",
                answer
            )
        )
    )

    valid_sources = []
    invalid_sources = []

    for reference in references:

        if reference in source_map:

            valid_sources.append({
                "reference": reference,
                **source_map[reference]
            })

        else:

            invalid_sources.append(reference)

    return valid_sources, invalid_sources
class RAGPipeline:

    def __init__(
        self,
        qdrant_client,
        neo4j_driver
    ):

        self.groq_client = get_groq_client()

        self.retriever = HybridRetriever(
            qdrant_client,
            neo4j_driver
        )

    def generate_answer(self, question):

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty")

        start_time = time.perf_counter()

        # Step 1: Hybrid retrieval

        retrieval_result = self.retriever.retrieve(
            question
        )

        retrieval_time = (
            time.perf_counter() - start_time
        )

        documents = retrieval_result["documents"]

        relationships = retrieval_result["relationships"]

        # Step 2: Avoid unnecessary API calls

        if not documents and not relationships:

            return {
                "question": question,
                "answer": INSUFFICIENT_INFORMATION,
                "sources": [],
                "invalid_citations": [],
                "citation_status": "not_required",
                "status": "insufficient_context",
                "token_usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0
                },
                "retrieval_statistics":
                    retrieval_result["statistics"],
                "retrieval_time": round(retrieval_time, 3),
                "generation_time": 0,
                "total_time": round(retrieval_time, 3)
            }

        # Step 3: Prepare prompt

        user_prompt = build_user_prompt(
            question,
            retrieval_result["context"]
        )

        source_map = build_source_map(
            retrieval_result
        )

        model_options = {}

        if GROQ_MODEL.startswith("openai/gpt-oss"):

            model_options["reasoning_effort"] = "low"

        # Step 4: Generate answer

        generation_start = time.perf_counter()

        response = self.groq_client.chat.completions.create(

            model=GROQ_MODEL,

            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],

            temperature=LLM_TEMPERATURE,

            max_completion_tokens=MAX_COMPLETION_TOKENS,

            **model_options
        )

        generation_time = (
            time.perf_counter() - generation_start
        )

        choice = response.choices[0]

        answer = (choice.message.content or "").strip()
        answer = normalize_citations(answer)

        if not answer:
            raise ValueError("Groq returned an empty answer")

        # Step 5: Validate source references

        sources, invalid_citations = validate_citations(
            answer,
            source_map
        )

        if invalid_citations:

            citation_status = "invalid_references"

        elif sources:

            citation_status = "references_valid"

        elif answer == INSUFFICIENT_INFORMATION:

            citation_status = "not_required"

        else:

            citation_status = "missing_citations"

        # Step 6: Track token usage

        usage = response.usage

        token_usage = {
            "input_tokens":
                usage.prompt_tokens if usage else None,

            "output_tokens":
                usage.completion_tokens if usage else None,

            "total_tokens":
                usage.total_tokens if usage else None
        }

        total_time = time.perf_counter() - start_time

        # Step 7: Return structured response

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "invalid_citations": invalid_citations,
            "citation_status": citation_status,
            "status": (
                "truncated"
                if choice.finish_reason == "length"
                else "generated"
            ),
            "token_usage": token_usage,
            "retrieval_statistics":
                retrieval_result["statistics"],
            "retrieval_time": round(retrieval_time, 3),
            "generation_time": round(generation_time, 3),
            "total_time": round(total_time, 3),
            "retrieved_context": retrieval_result["context"]
        }


if __name__ == "__main__":

    qdrant_client = get_qdrant_client()

    try:

        neo4j_driver = get_neo4j_driver()

        try:

            pipeline = RAGPipeline(
                qdrant_client,
                neo4j_driver
            )

            print("\n" + "=" * 50)
            print("POLICYPILOT - GRAPH ENHANCED RAG")
            print("=" * 50)
            print("Model:", GROQ_MODEL)
            print("Type 'exit' to stop.")

            while True:

                question = input(
                    "\nEnter your question: "
                ).strip()

                if question.lower() == "exit":
                    break

                if not question:
                    continue

                try:

                    result = pipeline.generate_answer(
                        question
                    )

                    print("\n" + "=" * 50)
                    print("ANSWER")
                    print("=" * 50)

                    print(result["answer"])

                    print("\nSOURCES")
                    print("-" * 50)

                    for source in result["sources"]:

                        print(
                            f"[{source['reference']}]"
                        )

                        print(
                            "Document:",
                            source["document"]
                        )

                        print(
                            "Pages:",
                            source["pages"]
                        )

                        print(
                            "Type:",
                            source["type"]
                        )

                    print(
                        "\nCitation status:",
                        result["citation_status"]
                    )

                    if result["invalid_citations"]:

                        print(
                            "Warning: Invalid citations:",
                            result["invalid_citations"]
                        )

                    if result["status"] == "truncated":

                        print(
                            "Warning: Answer was truncated."
                        )

                    print("\nTOKEN USAGE")
                    print("-" * 50)

                    for name, value in (
                        result["token_usage"].items()
                    ):

                        print(f"{name}: {value}")

                    print("\nPERFORMANCE")
                    print("-" * 50)

                    print(
                        "Retrieval time:",
                        result["retrieval_time"],
                        "seconds"
                    )

                    print(
                        "Generation time:",
                        result["generation_time"],
                        "seconds"
                    )

                    print(
                        "Total time:",
                        result["total_time"],
                        "seconds"
                    )

                except RateLimitError as error:

                    print("\nGroq rate limit reached.")

                    retry_after = error.response.headers.get(
                        "retry-after"
                    )

                    if retry_after:
                        print("Retry after:", retry_after)

                    print("Please try again later.")

                except (APIConnectionError, APITimeoutError):

                    print(
                        "Unable to connect to Groq API."
                    )

                except APIStatusError as error:

                    print(
                        "Groq API error:",
                        error.status_code
                    )

                except ValueError as error:

                    print("Error:", error)

        finally:

            neo4j_driver.close()

    finally:

        qdrant_client.close()

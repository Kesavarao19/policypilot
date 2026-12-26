
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    GRAPH_CHUNK_SIZE,
    GRAPH_CHUNK_OVERLAP
)

from src.document_loader import load_pdf
from src.preprocessing import preprocess


# --------------------------------------------------
# 1. Vector chunking
# --------------------------------------------------

def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len
    )

    chunks = []

    for doc in documents:

        texts = splitter.split_text(doc["text"])

        for index, text in enumerate(texts):

            metadata = doc["metadata"].copy()

            metadata["chunk_id"] = (
                f"{metadata['source']}_"
                f"{metadata['page']}_{index}"
            )

            chunks.append({
                "text": text,
                "metadata": metadata
            })

    return chunks


# --------------------------------------------------
# 2. Graph chunking
# --------------------------------------------------

def create_graph_chunks(chunks):

    if not chunks:
        return []

    if not 0 <= GRAPH_CHUNK_OVERLAP < GRAPH_CHUNK_SIZE:
        raise ValueError("Invalid graph chunk overlap")

    graph_chunks = []

    sources = {}

    # Group chunks by source document
    for chunk in chunks:

        source = chunk["metadata"]["source"]

        sources.setdefault(source, []).append(chunk)

    for source, source_chunks in sources.items():

        text_parts = []
        positions = []

        cursor = 0

        # Combine vector chunks and record positions
        for chunk in source_chunks:

            text = chunk["text"]

            start = cursor
            end = start + len(text)

            positions.append({
                "start": start,
                "end": end,
                "metadata": chunk["metadata"]
            })

            text_parts.append(text)

            cursor = end + 2

        full_text = "\n\n".join(text_parts)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=GRAPH_CHUNK_SIZE,
            chunk_overlap=GRAPH_CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
            add_start_index=True
        )

        split_documents = splitter.create_documents(
            [full_text]
        )

        for index, document in enumerate(split_documents):

            text = document.page_content

            start = document.metadata["start_index"]
            end = start + len(text)

            if start < 0:
                raise ValueError(
                    "Unable to locate graph chunk"
                )

            related_chunks = [
                position["metadata"]
                for position in positions
                if position["start"] < end
                and position["end"] > start
            ]

            pages = sorted({
                metadata["page"]
                for metadata in related_chunks
            })

            vector_chunk_ids = [
                metadata["chunk_id"]
                for metadata in related_chunks
            ]

            graph_chunks.append({
                "text": text,
                "metadata": {
                    "source": source,
                    "page": pages[0],
                    "page_end": pages[-1],
                    "pages": pages,
                    "chunk_id": f"{source}_graph_{index}",
                    "vector_chunk_ids": vector_chunk_ids
                }
            })

    return graph_chunks


# --------------------------------------------------
# 3. Test chunking
# --------------------------------------------------

if __name__ == "__main__":

    documents = load_pdf()

    documents = preprocess(documents)

    chunks = create_chunks(documents)

    graph_chunks = create_graph_chunks(chunks)

    print("\nCHUNKING SUMMARY")
    print("-" * 40)

    print("Vector chunks:", len(chunks))
    print("Graph chunks:", len(graph_chunks))

    if chunks:

        print("\nVector chunk length:")
        print(len(chunks[0]["text"]))

    if graph_chunks:

        print("\nGraph chunk length:")
        print(len(graph_chunks[0]["text"]))

        print("\nGraph chunk metadata:")
        print(graph_chunks[0]["metadata"])


import re
import hashlib

from src.document_loader import load_pdf


FOOTER_PATTERN = re.compile(
    r"^Serve\s+Train\s+Educate\s+People['’]s\s+"
    r"Society,\s*Srikalahasti\s*\d*$",
    re.IGNORECASE
)


def clean_text(text, page_number=None):

    paragraphs = []

    for paragraph in re.split(r"\n\s*\n", text):

        clean_lines = []

        for line in paragraph.splitlines():

            line = " ".join(line.split())

            if not line:
                continue

            # Remove repeated organization footer
            if FOOTER_PATTERN.fullmatch(line):
                continue

            # Remove repeated Policies footer
            if line.casefold() == "policies":
                continue

            # Remove standalone page number
            if line == str(page_number):
                continue

            clean_lines.append(line)

        if clean_lines:

            paragraph = " ".join(clean_lines)

            paragraphs.append(paragraph)

    # Preserve paragraph boundaries
    text = "\n\n".join(paragraphs)

    return text.strip()


def preprocess(documents):

    cleaned = []
    seen = set()

    skipped_pages = 0
    duplicate_pages = 0

    for doc in documents:

        page_number = doc["metadata"]["page"]

        # Remove cover and index
        if page_number in (1, 2):

            skipped_pages += 1
            continue

        text = clean_text(
            doc["text"],
            page_number
        )

        # Remove empty pages
        if not text:

            skipped_pages += 1
            continue

        # Generate hash for duplicate detection
        normalized_text = " ".join(text.split())

        text_hash = hashlib.sha256(
            normalized_text.encode("utf-8")
        ).hexdigest()

        if text_hash in seen:

            duplicate_pages += 1
            continue

        seen.add(text_hash)

        cleaned.append({
            "text": text,
            "metadata": doc["metadata"].copy()
        })

    print("\nPREPROCESSING SUMMARY")
    print("-" * 40)

    print("Original pages:", len(documents))
    print("Skipped pages:", skipped_pages)
    print("Duplicate pages:", duplicate_pages)
    print("Cleaned pages:", len(cleaned))

    return cleaned


if __name__ == "__main__":

    documents = load_pdf()

    cleaned_documents = preprocess(documents)

    if cleaned_documents:

        print("\nSample cleaned document:\n")

        print(cleaned_documents[0]["text"])

        print("\nMetadata:")

        print(cleaned_documents[0]["metadata"])

import pymupdf
from pathlib import Path
from src.config import PDF_PATH


def load_pdf(pdf_path=PDF_PATH):

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    documents = []

    with pymupdf.open(pdf_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text", sort=True).strip()

            if not text:
                continue

            documents.append({
                "text": text,
                "metadata": {
                    "source": pdf_path.name,
                    "page": page_number
                }
            })

    return documents


if __name__ == "__main__":

    documents = load_pdf()

    print("Total extracted pages:", len(documents))

    if documents:
        print("\nSample document:")
        print(documents[0])
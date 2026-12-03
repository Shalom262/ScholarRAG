"""Entry point for the ScholarRAG application."""

import logging
from pathlib import Path

from src.document_loader import load_documents


def main() -> None: 
    """Load local PDFs and display page statistics and a short preview."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    raw_directory = Path(__file__).resolve().parent / "data" / "raw"
    try:
        pages = load_documents(raw_directory)
    except (OSError, ValueError) as error:
        logging.getLogger(__name__).error("Cannot load documents: %s", error)
        return

    sources = {page["metadata"]["source"] for page in pages}
    print(f"Successfully loaded PDF sources: {len(sources)}")
    print(f"Successfully extracted pages: {len(pages)}")

    if not pages:
        print("No extractable pages found. Add text-based PDFs to data/raw.")
        return

    for page in pages:
        metadata = page["metadata"]
        print(
            f"Source: {metadata['source']} | Page: {metadata['page']} | "
            f"Characters: {len(page['content'])}"
        )

    print("\nFirst page preview (up to 300 characters):")
    print(pages[0]["content"][:300])


if __name__ == "__main__":
    main()

"""Entry point for the ScholarRAG application."""

import argparse
import json
import logging
from pathlib import Path
import sys

from src.document_loader import load_documents
from src.text_splitter import chunk_documents


def main(argv: list[str] | None = None) -> int:
    """Load PDFs, chunk their pages, and export JSON with a short summary."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    logger = logging.getLogger(__name__)
    parser = argparse.ArgumentParser(
        description="Extract PDF pages and export document chunks."
    )
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    parser.add_argument(
        "--strategy", choices=("fixed", "boundary"), default="fixed"
    )
    arguments = parser.parse_args(argv)
    configuration = {
        "chunk_size": arguments.chunk_size,
        "chunk_overlap": arguments.chunk_overlap,
        "strategy": arguments.strategy,
    }
    try:
        # Use the chunker's validation before reading any documents.
        chunk_documents([], **configuration)
    except (TypeError, ValueError) as error:
        parser.error(str(error))

    project_root = Path(__file__).resolve().parent
    raw_directory = project_root / "data" / "raw"
    output_path = project_root / "data" / "processed" / "chunks.json"
    try:
        pages = load_documents(raw_directory)
    except (OSError, ValueError) as error:
        logger.error("Cannot load documents: %s", error)
        return 1

    try:
        chunks = chunk_documents(pages, **configuration)
    except (TypeError, ValueError, KeyError) as error:
        logger.error("Cannot chunk documents: %s", error)
        return 1

    try:
        serialized_chunks = json.dumps(chunks, ensure_ascii=False, indent=2)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized_chunks + "\n", encoding="utf-8")
    except (OSError, TypeError, ValueError) as error:
        logger.error("Cannot export chunks to '%s': %s", output_path, error)
        return 1

    sources = {page["metadata"]["source"] for page in pages}
    extracted_characters = sum(len(page["content"]) for page in pages)
    chunk_lengths = [len(chunk["content"]) for chunk in chunks]
    indexed_characters = sum(chunk_lengths)
    average_length = indexed_characters / len(chunks) if chunks else 0.0
    print(f"Successfully loaded PDF sources: {len(sources)}")
    print(f"Successfully extracted pages: {len(pages)}")
    print(f"Total extracted characters: {extracted_characters}")
    print(f"Chunking strategy: {arguments.strategy}")
    print(f"Chunk size: {arguments.chunk_size}")
    print(f"Chunk overlap: {arguments.chunk_overlap}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Minimum chunk length: {min(chunk_lengths, default=0)}")
    print(f"Maximum chunk length: {max(chunk_lengths, default=0)}")
    print(f"Average chunk length: {average_length:.2f}")
    print(
        f"Total indexed characters (including overlap): {indexed_characters}"
    )
    print(f"Saved chunks to: {output_path}")

    if not pages:
        print("No extractable pages found. Add text-based PDFs to data/raw.")
    if chunks:
        print("\nFirst chunk metadata:")
        print(json.dumps(chunks[0]["metadata"], ensure_ascii=False))
        print("First chunk preview (up to 300 characters):")
        print(chunks[0]["content"][:300])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

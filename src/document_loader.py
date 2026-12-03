"""Load extractable PDF text into page records."""

import logging
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PyPdfError


logger = logging.getLogger(__name__)


def load_pdf(file_path: str | Path) -> list[dict[str, Any]]:
    """Load nonempty pages, rejecting invalid and encrypted PDFs."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"PDF path is not a file: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file: {path}")

    records: list[dict[str, Any]] = []
    try:
        with path.open("rb") as pdf_file:
            reader = PdfReader(pdf_file)
            if reader.is_encrypted:
                raise ValueError(
                    f"Password-protected PDF is not supported: {path}"
                )

            for page_number, page in enumerate(reader.pages, start=1):
                content = (page.extract_text() or "").strip()
                if not content:
                    logger.warning(
                        "Skipping page %d in %s: no extractable text.",
                        page_number,
                        path,
                    )
                    continue
                records.append({
                    "content": content,
                    "metadata": {"source": path.name, "page": page_number},
                })
    except PyPdfError as error:
        raise ValueError(
            f"Cannot read PDF '{path}': invalid, corrupt, or unsupported PDF "
            f"({error})."
        ) from error
    except OSError as error:
        raise OSError(f"Cannot access PDF '{path}': {error}") from error

    return records


def load_documents(directory_path: str | Path) -> list[dict[str, Any]]:
    """Load PDFs in filename order from one directory, logging failures."""
    directory = Path(directory_path)
    if not directory.exists():
        raise FileNotFoundError(
            f"Document directory does not exist: {directory}"
        )
    if not directory.is_dir():
        raise NotADirectoryError(
            f"Document path is not a directory: {directory}"
        )

    pdf_paths = sorted(
        (path for path in directory.iterdir()
         if path.suffix.lower() == ".pdf"),
        key=lambda path: path.name,
    )
    records: list[dict[str, Any]] = []
    for path in pdf_paths:
        try:
            if path.is_file():
                records.extend(load_pdf(path))
        except Exception as error:
            # Isolate document failures, including unexpected parser errors.
            logger.error("Failed to load PDF '%s': %s", path, error)
    return records

"""Split page text into fixed-size or boundary-aware character windows."""

from typing import Any


def _validate_configuration(chunk_size: int, chunk_overlap: int) -> None:
    """Reject invalid window sizes and overlaps, including booleans."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be a positive integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
        raise TypeError("chunk_overlap must be a non-negative integer.")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size."
        )


def split_text(
    text: str, chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[dict[str, Any]]:
    """Return exact text slices with zero-based, end-exclusive offsets."""
    _validate_configuration(chunk_size, chunk_overlap)
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    if not text.strip():
        return []

    chunks: list[dict[str, Any]] = []
    stride = chunk_size - chunk_overlap
    for start_char in range(0, len(text), stride):
        end_char = min(start_char + chunk_size, len(text))
        content = text[start_char:end_char]
        if content.strip():
            chunks.append({
                "content": content,
                "start_char": start_char,
                "end_char": end_char,
            })
        if end_char == len(text):
            break
    return chunks


def split_text_boundary_aware(
    text: str, chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[dict[str, Any]]:
    """Prefer paragraph, line, then whitespace ends; keep exact text slices."""
    _validate_configuration(chunk_size, chunk_overlap)
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    if not text.strip():
        return []

    chunks: list[dict[str, Any]] = []
    start_char = 0
    previous_end = 0
    while start_char < len(text):
        proposed_end = min(start_char + chunk_size, len(text))
        end_char = proposed_end
        if proposed_end < len(text):
            search_start = start_char + (3 * chunk_size) // 4
            # Boundaries must advance both the next start and covered text.
            minimum_end = max(
                search_start + 1,
                start_char + chunk_overlap + 1,
                previous_end + 1,
            )
            paragraph_end = line_end = whitespace_end = 0
            for candidate_end in range(proposed_end, minimum_end - 1, -1):
                if text.endswith(
                    ("\r\n\r\n", "\n\n", "\r\r"), search_start, candidate_end
                ):
                    paragraph_end = candidate_end
                    break
                if not line_end and text.endswith(
                    ("\r\n", "\n", "\r"), search_start, candidate_end
                ):
                    line_end = candidate_end
                if not whitespace_end and text[candidate_end - 1].isspace():
                    whitespace_end = candidate_end
            end_char = (
                paragraph_end or line_end or whitespace_end or proposed_end
            )

        content = text[start_char:end_char]
        if content.strip():
            chunks.append({
                "content": content,
                "start_char": start_char,
                "end_char": end_char,
            })
        if end_char == len(text):
            break
        previous_end = end_char
        start_char = end_char - chunk_overlap
    return chunks


def chunk_documents(
    documents: list[dict[str, Any]],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    strategy: str = "fixed",
) -> list[dict[str, Any]]:
    """Split pages independently, copying metadata and adding chunk IDs."""
    _validate_configuration(chunk_size, chunk_overlap)
    if strategy not in ("fixed", "boundary"):
        raise ValueError("strategy must be 'fixed' or 'boundary'.")
    splitter = split_text if strategy == "fixed" else split_text_boundary_aware
    chunks: list[dict[str, Any]] = []
    for document in documents:
        page_chunks = splitter(
            document["content"], chunk_size, chunk_overlap
        )
        for chunk_index, chunk in enumerate(page_chunks):
            metadata = document["metadata"].copy()
            metadata.update({
                "chunk_id": (
                    f"{metadata['source']}_page_{metadata['page']}"
                    f"_chunk_{chunk_index}"
                ),
                "chunk_index": chunk_index,
                "start_char": chunk["start_char"],
                "end_char": chunk["end_char"],
            })
            chunks.append({"content": chunk["content"], "metadata": metadata})
    return chunks

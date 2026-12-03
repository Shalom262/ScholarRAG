"""Deterministic standard-library tests for character-based splitting."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from src.text_splitter import (
    chunk_documents,
    split_text,
    split_text_boundary_aware,
)


class SplitTextTests(unittest.TestCase):
    """Check offsets, exact content, boundaries, and configuration errors."""

    def test_default_windows(self) -> None:
        text = "a" * 1900
        chunks = split_text(text)
        self.assertEqual(
            [(chunk["start_char"], chunk["end_char"]) for chunk in chunks],
            [(0, 1000), (800, 1800), (1600, 1900)],
        )
        for chunk in chunks:
            self.assertEqual(
                chunk["content"], text[chunk["start_char"]:chunk["end_char"]]
            )

    def test_overlap_and_partial_final_window(self) -> None:
        self.assertEqual(split_text("abcdefghij", 5, 2), [
            {"content": "abcde", "start_char": 0, "end_char": 5},
            {"content": "defgh", "start_char": 3, "end_char": 8},
            {"content": "ghij", "start_char": 6, "end_char": 10},
        ])

    def test_zero_overlap(self) -> None:
        self.assertEqual(split_text("abcdefg", 3, 0), [
            {"content": "abc", "start_char": 0, "end_char": 3},
            {"content": "def", "start_char": 3, "end_char": 6},
            {"content": "g", "start_char": 6, "end_char": 7},
        ])

    def test_no_redundant_trailing_overlap(self) -> None:
        for text, size, overlap, expected_count in (
            ("abc", 5, 2, 1),
            ("abcde", 5, 2, 1),
            ("abcdefgh", 5, 2, 2),
            ("abcdef", 5, 4, 2),
        ):
            with self.subTest(text=text, size=size, overlap=overlap):
                chunks = split_text(text, size, overlap)
                self.assertEqual(len(chunks), expected_count)
                self.assertEqual(chunks[-1]["end_char"], len(text))

    def test_single_character_windows(self) -> None:
        self.assertEqual(split_text("ab", 1, 0), [
            {"content": "a", "start_char": 0, "end_char": 1},
            {"content": "b", "start_char": 1, "end_char": 2},
        ])

    def test_empty_and_whitespace_only(self) -> None:
        for text in ("", "   ", "\t\r\n", "\u2003"):
            with self.subTest(text=text):
                self.assertEqual(split_text(text), [])

    def test_preserves_whitespace_and_unicode_offsets(self) -> None:
        text = "  é🙂\r\nXYZ\t "
        chunks = split_text(text, 5, 1)
        self.assertEqual(chunks[0], {
            "content": text[:5], "start_char": 0, "end_char": 5,
        })
        for chunk in chunks:
            self.assertEqual(
                chunk["content"], text[chunk["start_char"]:chunk["end_char"]]
            )
        self.assertTrue(chunks[-1]["content"].endswith("\t "))

    def test_skips_whitespace_windows_without_shifting_offsets(self) -> None:
        self.assertEqual(split_text("   abc   def   ", 3, 0), [
            {"content": "abc", "start_char": 3, "end_char": 6},
            {"content": "def", "start_char": 9, "end_char": 12},
        ])

    def test_invalid_size_types(self) -> None:
        for size in (True, False, 2.5, "10", None):
            with self.subTest(size=size):
                with self.assertRaisesRegex(TypeError, "chunk_size"):
                    split_text("abc", size, 0)

    def test_invalid_size_values(self) -> None:
        for size in (0, -1):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, "chunk_size"):
                    split_text("abc", size, 0)

    def test_invalid_overlap_types(self) -> None:
        for overlap in (True, False, 1.5, "1", None):
            with self.subTest(overlap=overlap):
                with self.assertRaisesRegex(TypeError, "chunk_overlap"):
                    split_text("abc", 5, overlap)

    def test_invalid_overlap_values(self) -> None:
        for overlap in (-1, 5, 6):
            with self.subTest(overlap=overlap):
                with self.assertRaisesRegex(ValueError, "chunk_overlap"):
                    split_text("abc", 5, overlap)

    def test_validates_configuration_for_empty_text(self) -> None:
        with self.assertRaises(ValueError):
            split_text("", 0, 0)

    def test_rejects_non_string_text(self) -> None:
        for text in (None, 123, b"abc", []):
            with self.subTest(text=text):
                with self.assertRaisesRegex(TypeError, "text"):
                    split_text(text)


class ChunkDocumentsTests(unittest.TestCase):
    """Check page isolation, metadata copies, and deterministic output."""

    def test_page_boundaries_metadata_and_deterministic_ids(self) -> None:
        documents = [
            {"content": "abcdefgh",
             "metadata": {"source": "paper.pdf", "page": 1, "title": "Paper"}},
            {"content": "xyz",
             "metadata": {"source": "paper.pdf", "page": 3}},
            {"content": "other",
             "metadata": {"source": "other.pdf", "page": 1}},
        ]
        original = deepcopy(documents)
        chunks = chunk_documents(documents, 5, 2)
        expected = [
            ("abcde", "paper.pdf", 1, 0, 0, 5),
            ("defgh", "paper.pdf", 1, 1, 3, 8),
            ("xyz", "paper.pdf", 3, 0, 0, 3),
            ("other", "other.pdf", 1, 0, 0, 5),
        ]
        self.assertEqual(len(chunks), len(expected))
        for chunk, values in zip(chunks, expected):
            content, source, page, index, start, end = values
            metadata = {
                "source": source,
                "page": page,
                "chunk_id": f"{source}_page_{page}_chunk_{index}",
                "chunk_index": index,
                "start_char": start,
                "end_char": end,
            }
            if source == "paper.pdf" and page == 1:
                metadata["title"] = "Paper"
            self.assertEqual(chunk, {"content": content, "metadata": metadata})
        self.assertEqual(documents, original)
        self.assertEqual(chunk_documents(documents, 5, 2), chunks)
        self.assertEqual(len({c["metadata"]["chunk_id"] for c in chunks}), 4)

    def test_each_chunk_has_independent_metadata(self) -> None:
        metadata = {"source": "paper.pdf", "page": 1}
        documents = [{"content": "abcdef", "metadata": metadata}]
        chunks = chunk_documents(documents, 3, 0)
        self.assertIsNot(chunks[0]["metadata"], metadata)
        self.assertIsNot(chunks[0]["metadata"], chunks[1]["metadata"])
        chunks[0]["metadata"]["source"] = "changed.pdf"
        self.assertEqual(metadata["source"], "paper.pdf")
        self.assertEqual(chunks[1]["metadata"]["source"], "paper.pdf")

    def test_whitespace_skips_keep_consecutive_indexes(self) -> None:
        documents = [
            {"content": "   ", "metadata": {"source": "p.pdf", "page": 1}},
            {"content": "   abc   def",
             "metadata": {"source": "p.pdf", "page": 2}},
        ]
        chunks = chunk_documents(documents, 3, 0)
        self.assertEqual([c["content"] for c in chunks], ["abc", "def"])
        self.assertEqual(
            [c["metadata"]["chunk_index"] for c in chunks], [0, 1]
        )
        self.assertEqual(
            [c["metadata"]["start_char"] for c in chunks], [3, 9]
        )
        self.assertTrue(all(c["metadata"]["page"] == 2 for c in chunks))

    def test_uses_split_text_with_configured_windows(self) -> None:
        documents = [
            {"content": "abcdef",
             "metadata": {"source": "paper.pdf", "page": 1}},
        ]
        with patch("src.text_splitter.split_text", wraps=split_text) as split:
            chunks = chunk_documents(documents, 4, 1)
        split.assert_called_once_with("abcdef", 4, 1)
        self.assertEqual([c["content"] for c in chunks], ["abcd", "def"])

    def test_empty_documents(self) -> None:
        self.assertEqual(chunk_documents([]), [])

    def test_validates_configuration_with_empty_documents(self) -> None:
        for size, overlap, error_type in (
            (True, 0, TypeError),
            (False, 0, TypeError),
            (2.5, 0, TypeError),
            ("5", 0, TypeError),
            (None, 0, TypeError),
            (0, 0, ValueError),
            (-1, 0, ValueError),
            (5, True, TypeError),
            (5, False, TypeError),
            (5, 1.5, TypeError),
            (5, "1", TypeError),
            (5, None, TypeError),
            (5, -1, ValueError),
            (5, 5, ValueError),
            (5, 6, ValueError),
        ):
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(error_type):
                    chunk_documents([], size, overlap)


class BothSplitterContractTests(unittest.TestCase):
    """Apply the same public contract checks to both splitting strategies."""

    splitters = (split_text, split_text_boundary_aware)

    def test_empty_and_whitespace_inputs(self) -> None:
        for splitter in self.splitters:
            for text in ("", " ", "\t\r\n", "\u2003"):
                with self.subTest(splitter=splitter.__name__, text=text):
                    self.assertEqual(splitter(text), [])

    def test_short_exact_and_long_windows(self) -> None:
        for splitter in self.splitters:
            for text in ("ABC", "ABCDE"):
                with self.subTest(splitter=splitter.__name__, text=text):
                    self.assertEqual(splitter(text, 5, 2), [{
                        "content": text,
                        "start_char": 0,
                        "end_char": len(text),
                    }])
            self.assertEqual(len(splitter("ABCDEF", 5, 2)), 2)

    def test_known_sliding_window_example(self) -> None:
        expected = [
            {"content": "ABCDE", "start_char": 0, "end_char": 5},
            {"content": "DEFGH", "start_char": 3, "end_char": 8},
            {"content": "GHIJK", "start_char": 6, "end_char": 11},
            {"content": "JKL", "start_char": 9, "end_char": 12},
        ]
        for splitter in self.splitters:
            with self.subTest(splitter=splitter.__name__):
                self.assertEqual(splitter("ABCDEFGHIJKL", 5, 2), expected)

    def test_zero_and_high_overlap_without_redundant_tail(self) -> None:
        for splitter in self.splitters:
            with self.subTest(splitter=splitter.__name__):
                self.assertEqual(splitter("ABCDEFGHIJ", 5, 0), [
                    {"content": "ABCDE", "start_char": 0, "end_char": 5},
                    {"content": "FGHIJ", "start_char": 5, "end_char": 10},
                ])
                chunks = splitter("ABCDEFGH", 5, 4)
                self.assertEqual(
                    [chunk["content"] for chunk in chunks],
                    ["ABCDE", "BCDEF", "CDEFG", "DEFGH"],
                )
                self.assertEqual(chunks[-1]["end_char"], 8)

    def test_validation_for_both_splitters(self) -> None:
        for splitter in self.splitters:
            for size, overlap, error in (
                (0, 0, ValueError), (-1, 0, ValueError),
                (True, 0, TypeError), (False, 0, TypeError),
                (1.5, 0, TypeError), ("5", 0, TypeError),
                (None, 0, TypeError), (5, -1, ValueError),
                (5, 5, ValueError), (5, 6, ValueError),
                (5, True, TypeError), (5, False, TypeError),
                (5, 1.5, TypeError), (5, "1", TypeError),
                (5, None, TypeError),
            ):
                with self.subTest(
                    splitter=splitter.__name__, size=size, overlap=overlap
                ):
                    with self.assertRaises(error):
                        splitter("ABC", size, overlap)

    def test_multilingual_offsets_limits_progress_and_coverage(self) -> None:
        text = "  தமிழ் සිංහල English\r\n\nதமிழ் සිංහල\tEnglish  "
        for splitter in self.splitters:
            for size in (1, 5, 12, 20):
                for overlap in (0, size // 2, size - 1):
                    with self.subTest(
                        splitter=splitter.__name__, size=size, overlap=overlap
                    ):
                        chunks = splitter(text, size, overlap)
                        covered = set()
                        previous_start = previous_end = -1
                        self.assertLessEqual(len(chunks), len(text))
                        for chunk in chunks:
                            start, end = chunk["start_char"], chunk["end_char"]
                            self.assertGreater(start, previous_start)
                            self.assertGreater(end, previous_end)
                            self.assertGreaterEqual(start, 0)
                            self.assertLessEqual(end, len(text))
                            self.assertTrue(0 < end - start <= size)
                            self.assertEqual(chunk["content"], text[start:end])
                            self.assertTrue(chunk["content"].strip())
                            covered.update(range(start, end))
                            previous_start, previous_end = start, end
                        self.assertTrue(all(
                            index in covered
                            for index, char in enumerate(text)
                            if not char.isspace()
                        ))

    def test_metadata_copies_and_ids_for_both_strategies(self) -> None:
        documents = [
            {"content": "a" * 15 + "\n\n" + "b" * 20,
             "metadata": {"source": "paper.pdf", "page": page, "title": "T"}}
            for page in (1, 3)
        ]
        original = deepcopy(documents)
        for strategy in ("fixed", "boundary"):
            with self.subTest(strategy=strategy):
                chunks = chunk_documents(documents, 20, 2, strategy)
                self.assertEqual(documents, original)
                self.assertEqual(
                    chunk_documents(documents, 20, 2, strategy), chunks
                )
                for page in (1, 3):
                    page_chunks = [
                        c for c in chunks if c["metadata"]["page"] == page
                    ]
                    for index, chunk in enumerate(page_chunks):
                        metadata = chunk["metadata"]
                        self.assertEqual(metadata["source"], "paper.pdf")
                        self.assertEqual(metadata["title"], "T")
                        self.assertEqual(metadata["chunk_index"], index)
                        self.assertEqual(
                            metadata["chunk_id"],
                            f"paper.pdf_page_{page}_chunk_{index}",
                        )
                self.assertEqual(
                    len({id(c["metadata"]) for c in chunks}), len(chunks)
                )
                chunks[0]["metadata"]["title"] = "Changed"
                self.assertEqual(documents, original)

    def test_document_validation_for_empty_collections(self) -> None:
        for strategy in ("fixed", "boundary"):
            self.assertEqual(chunk_documents([], strategy=strategy), [])
            for size, overlap, error in (
                (0, 0, ValueError), (-1, 0, ValueError),
                (True, 0, TypeError), (2.5, 0, TypeError),
                (5, -1, ValueError), (5, 5, ValueError),
                (5, True, TypeError), (5, 1.5, TypeError),
            ):
                with self.subTest(
                    strategy=strategy, size=size, overlap=overlap
                ):
                    with self.assertRaises(error):
                        chunk_documents([], size, overlap, strategy)
        for strategy in ("", "unknown", "FIXED", None, True, 1, [], {}):
            with self.subTest(strategy=strategy):
                with self.assertRaisesRegex(ValueError, "strategy"):
                    chunk_documents([], strategy=strategy)


if __name__ == "__main__":
    unittest.main()

"""Offline tests for boundary selection, progress, and content coverage."""

from copy import deepcopy
from itertools import product
import unittest

from src.text_splitter import (
    chunk_documents,
    split_text,
    split_text_boundary_aware,
)


class BoundarySplitterTests(unittest.TestCase):
    """Verify separator priority and safe character windows."""

    def test_prefers_paragraph_over_nearer_line_and_space(self) -> None:
        text = "a" * 15 + "\n\n" + "b\n " + "b" * 20
        chunks = split_text_boundary_aware(text, 20, 2)
        self.assertEqual(chunks[0]["end_char"], 17)
        self.assertEqual(chunks[1]["start_char"], 15)

    def test_prefers_line_over_nearer_whitespace(self) -> None:
        text = "a" * 15 + "\n" + "bb " + "c" * 20
        self.assertEqual(
            split_text_boundary_aware(text, 20, 0)[0]["end_char"], 16
        )

    def test_uses_nearest_separator_of_selected_type(self) -> None:
        for suffix, expected_end in (
            ("\n\n\n\nZ", 19),
            ("\nb\nbZ", 18),
            (" b\tbZ", 18),
        ):
            with self.subTest(suffix=suffix):
                text = "a" * 15 + suffix + "z" * 20
                self.assertEqual(
                    split_text_boundary_aware(text, 20, 0)[0]["end_char"],
                    expected_end,
                )

    def test_handles_windows_paragraph_breaks(self) -> None:
        text = "a" * 15 + "\r\n\r\n" + "b" * 20
        chunk = split_text_boundary_aware(text, 20, 0)[0]
        self.assertEqual(chunk["content"], text[:19])
        self.assertEqual(chunk["end_char"], 19)

    def test_ignores_boundaries_outside_final_quarter(self) -> None:
        text = "a" * 13 + "\n\n" + "b" * 30
        self.assertEqual(
            split_text_boundary_aware(text, 20, 0)[0]["end_char"], 20
        )

    def test_no_boundary_matches_fixed_splitter(self) -> None:
        text = "abcdefghijklmnopqrstuvwxyz" * 4
        self.assertEqual(
            split_text_boundary_aware(text, 20, 4), split_text(text, 20, 4)
        )

    def test_fitting_remainder_is_not_split_at_boundary(self) -> None:
        text = "a" * 15 + "\n\n" + "b"
        self.assertEqual(split_text_boundary_aware(text, 20, 2), [{
            "content": text, "start_char": 0, "end_char": len(text),
        }])

    def test_high_overlap_rejects_nonadvancing_boundary(self) -> None:
        text = "a" * 17 + "\n\n" + "b" * 10
        chunks = split_text_boundary_aware(text, 20, 19)
        self.assertEqual(chunks[0]["end_char"], 20)
        self.assertEqual(chunks[1]["start_char"], 1)
        self.assertEqual(chunks[-1]["end_char"], len(text))
        self.assertEqual(len(chunks), len(text) - 20 + 1)

    def test_empty_whitespace_and_skipped_windows(self) -> None:
        for text in ("", " \t\r\n", "\u2003"):
            self.assertEqual(split_text_boundary_aware(text), [])
        self.assertEqual(
            split_text_boundary_aware("   abc   def   ", 3, 0),
            [
                {"content": "abc", "start_char": 3, "end_char": 6},
                {"content": "def", "start_char": 9, "end_char": 12},
            ],
        )

    def test_validation_matches_fixed_splitter(self) -> None:
        cases = [
            ("", 0, 0), ("", -1, 0), ("", True, 0),
            ("", False, 0), ("", 1.5, 0), ("", "5", 0),
            ("", 5, -1), ("", 5, 5), ("", 5, 6),
            ("", 5, True), ("", 5, False), ("", 5, 1.5),
            ("", 5, "1"), ("", 5, None), (None, 5, 0),
            (123, 5, 0), (b"abc", 5, 0),
        ]
        for text, size, overlap in cases:
            with self.subTest(text=text, size=size, overlap=overlap):
                try:
                    split_text(text, size, overlap)
                except (TypeError, ValueError) as expected_error:
                    with self.assertRaises(type(expected_error)) as actual:
                        split_text_boundary_aware(text, size, overlap)
                    self.assertEqual(
                        str(actual.exception), str(expected_error)
                    )
                else:
                    self.fail("Invalid fixture unexpectedly accepted")

    def test_unicode_offsets_and_content_are_exact(self) -> None:
        text = "  \u00e9\U0001f642\r\nalpha\t beta\n\ngamma "
        chunks = split_text_boundary_aware(text, 12, 3)
        for chunk in chunks:
            self.assertEqual(
                chunk["content"], text[chunk["start_char"]:chunk["end_char"]]
            )
        self.assertEqual(chunks[0]["start_char"], 0)
        self.assertEqual(chunks[-1]["end_char"], len(text))

    def test_small_windows_cover_all_nonwhitespace_and_make_progress(
        self,
    ) -> None:
        # Exhaust short strings across every valid overlap for sizes 1 to 6.
        for length in range(7):
            for characters in product("a \n", repeat=length):
                text = "".join(characters)
                for size in range(1, 7):
                    for overlap in range(size):
                        chunks = split_text_boundary_aware(text, size, overlap)
                        covered = set()
                        previous_start = previous_end = -1
                        for chunk in chunks:
                            start = chunk["start_char"]
                            end = chunk["end_char"]
                            self.assertGreater(start, previous_start)
                            self.assertGreater(end, previous_end)
                            self.assertLessEqual(end - start, size)
                            self.assertTrue(chunk["content"].strip())
                            self.assertEqual(chunk["content"], text[start:end])
                            covered.update(range(start, end))
                            previous_start, previous_end = start, end
                        self.assertTrue(all(
                            index in covered
                            for index, char in enumerate(text)
                            if not char.isspace()
                        ))


class BoundaryDocumentTests(unittest.TestCase):
    """Verify strategy selection without changing the page record contract."""

    def test_fixed_remains_default(self) -> None:
        documents = [{"content": "a" * 15 + "\n\n" + "b" * 20,
                      "metadata": {"source": "p.pdf", "page": 1}}]
        self.assertEqual(
            chunk_documents(documents, 20, 2),
            chunk_documents(documents, 20, 2, strategy="fixed"),
        )

    def test_boundary_strategy_preserves_pages_and_metadata(self) -> None:
        text = "a" * 15 + "\n\n" + "b" * 20
        documents = [
            {"content": text,
             "metadata": {"source": "p.pdf", "page": page, "title": "Paper"}}
            for page in (1, 3)
        ]
        original = deepcopy(documents)
        chunks = chunk_documents(documents, 20, 2, strategy="boundary")
        expected = split_text_boundary_aware(text, 20, 2)
        self.assertEqual(len(chunks), 2 * len(expected))
        for page_index, page in enumerate((1, 3)):
            for index, piece in enumerate(expected):
                chunk = chunks[page_index * len(expected) + index]
                self.assertEqual(chunk, {
                    "content": piece["content"],
                    "metadata": {
                        "source": "p.pdf", "page": page, "title": "Paper",
                        "chunk_id": f"p.pdf_page_{page}_chunk_{index}",
                        "chunk_index": index,
                        "start_char": piece["start_char"],
                        "end_char": piece["end_char"],
                    },
                })
                self.assertIsNot(
                    chunk["metadata"], documents[page_index]["metadata"]
                )
        self.assertEqual(documents, original)
        self.assertEqual(chunks[0]["metadata"]["end_char"], 17)

    def test_rejects_unknown_strategy_even_for_empty_input(self) -> None:
        for strategy in ("unknown", "FIXED", "", None, True, []):
            with self.subTest(strategy=strategy):
                with self.assertRaisesRegex(ValueError, "strategy"):
                    chunk_documents([], strategy=strategy)

    def test_boundary_validates_empty_input_configuration(self) -> None:
        self.assertEqual(chunk_documents([], strategy="boundary"), [])
        with self.assertRaisesRegex(ValueError, "chunk_overlap"):
            chunk_documents([], 5, 5, strategy="boundary")
        with self.assertRaisesRegex(TypeError, "chunk_size"):
            chunk_documents([], True, 0, strategy="boundary")


if __name__ == "__main__":
    unittest.main()

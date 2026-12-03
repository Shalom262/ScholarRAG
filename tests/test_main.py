"""Application tests using mocked ingestion and real temporary JSON files."""

from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO, TextIOWrapper
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import main as application
from src.text_splitter import chunk_documents


class MainTests(unittest.TestCase):
    """Verify command-line validation, summaries, and JSON export failures."""

    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.project_root = Path(temporary_directory.name)
        self.output_path = (
            self.project_root / "data" / "processed" / "chunks.json"
        )
        file_patch = patch("main.__file__", str(self.project_root / "main.py"))
        file_patch.start()
        self.addCleanup(file_patch.stop)

    def test_summary_counts_distinct_sources_and_limits_preview(self) -> None:
        first_content = "x" * 300 + "PREVIEW_MUST_STOP_HERE"
        pages = [
            {"content": first_content,
             "metadata": {"source": "a.pdf", "page": 1}},
            {"content": "Second page",
             "metadata": {"source": "a.pdf", "page": 3}},
            {"content": "Another document",
             "metadata": {"source": "b.pdf", "page": 2}},
        ]
        output = StringIO()
        with patch("main.load_documents", return_value=pages) as loader:
            with redirect_stdout(output):
                self.assertEqual(application.main([]), 0)
        loader.assert_called_once_with(self.project_root / "data" / "raw")
        text = output.getvalue()
        self.assertIn("Successfully loaded PDF sources: 2", text)
        self.assertIn("Successfully extracted pages: 3", text)
        self.assertIn("Chunking strategy: fixed", text)
        self.assertIn("Chunk size: 1000", text)
        self.assertIn("Chunk overlap: 200", text)
        self.assertIn("Total chunks: 3", text)
        total = sum(len(page["content"]) for page in pages)
        self.assertIn(f"Total extracted characters: {total}", text)
        self.assertIn("Minimum chunk length: 11", text)
        self.assertIn(f"Maximum chunk length: {len(first_content)}", text)
        self.assertIn(f"Average chunk length: {total / 3:.2f}", text)
        self.assertIn(
            f"Total indexed characters (including overlap): {total}", text
        )
        self.assertIn('"chunk_id": "a.pdf_page_1_chunk_0"', text)
        self.assertTrue(text.endswith("x" * 300 + "\n"))
        self.assertNotIn("PREVIEW_MUST_STOP_HERE", text)
        self.assertNotIn("Second page", text)
        self.assertEqual(
            json.loads(self.output_path.read_text(encoding="utf-8")),
            chunk_documents(pages),
        )

    def test_selected_strategy_and_overlap_are_exported(self) -> None:
        pages = [{"content": "a" * 15 + "\n\n" + "b" * 20,
                  "metadata": {"source": "p.pdf", "page": 1}}]
        for strategy in ("fixed", "boundary"):
            with self.subTest(strategy=strategy):
                output = StringIO()
                with patch("main.load_documents", return_value=pages):
                    with redirect_stdout(output):
                        result = application.main([
                            "--strategy", strategy, "--chunk-size", "20",
                            "--chunk-overlap", "2",
                        ])
                self.assertEqual(result, 0)
                exported = json.loads(
                    self.output_path.read_text(encoding="utf-8")
                )
                self.assertEqual(
                    exported, chunk_documents(pages, 20, 2, strategy)
                )
                expected_end = 20 if strategy == "fixed" else 17
                self.assertEqual(
                    exported[0]["metadata"]["end_char"], expected_end
                )
                indexed = sum(len(chunk["content"]) for chunk in exported)
                self.assertGreater(indexed, len(pages[0]["content"]))
                self.assertIn(
                    f"Total indexed characters (including overlap): {indexed}",
                    output.getvalue(),
                )

    def test_empty_results_replace_stale_json(self) -> None:
        self.output_path.parent.mkdir(parents=True)
        self.output_path.write_text('[{"stale": true}]', encoding="utf-8")
        output = StringIO()
        with patch("main.load_documents", return_value=[]):
            with redirect_stdout(output):
                self.assertEqual(application.main([]), 0)
        self.assertEqual(
            json.loads(self.output_path.read_text(encoding="utf-8")), []
        )
        text = output.getvalue()
        for label in (
            "Successfully loaded PDF sources", "Successfully extracted pages",
            "Total extracted characters", "Total chunks",
            "Minimum chunk length", "Maximum chunk length",
        ):
            self.assertIn(f"{label}: 0", text)
        self.assertIn("Average chunk length: 0.00", text)
        self.assertIn("No extractable pages found", text)
        self.assertNotIn("First chunk preview", text)

    def test_invalid_arguments_fail_before_ingestion(self) -> None:
        cases = (
            ["--chunk-size", "0"], ["--chunk-size", "-1"],
            ["--chunk-size", "abc"], ["--chunk-size", "True"],
            ["--chunk-overlap", "-1"], ["--chunk-overlap", "1000"],
            ["--chunk-overlap", "1.5"], ["--strategy", "unknown"],
        )
        for arguments in cases:
            with self.subTest(arguments=arguments):
                error_output = StringIO()
                with patch("main.load_documents") as loader:
                    with redirect_stderr(error_output):
                        with self.assertRaises(SystemExit) as error:
                            application.main(arguments)
                self.assertEqual(error.exception.code, 2)
                self.assertIn("error:", error_output.getvalue())
                loader.assert_not_called()
                self.assertFalse(self.output_path.exists())

    def test_directory_access_error_is_logged(self) -> None:
        with patch(
            "main.load_documents", side_effect=FileNotFoundError("missing")
        ):
            with self.assertLogs("main", level="ERROR") as logs:
                self.assertEqual(application.main([]), 1)
        self.assertIn("Cannot load documents: missing", logs.output[0])
        self.assertFalse(self.output_path.exists())

    def test_chunking_failure_is_logged(self) -> None:
        with patch("main.load_documents", return_value=[]):
            with patch(
                "main.chunk_documents", side_effect=[[], ValueError("failed")]
            ):
                with self.assertLogs("main", level="ERROR") as logs:
                    self.assertEqual(application.main([]), 1)
        self.assertIn("Cannot chunk documents: failed", logs.output[0])
        self.assertFalse(self.output_path.exists())

    def test_export_failure_is_not_reported_as_success(self) -> None:
        output = StringIO()
        with patch("main.load_documents", return_value=[]):
            with patch.object(
                Path, "write_text", side_effect=PermissionError("denied")
            ):
                with self.assertLogs("main", level="ERROR") as logs:
                    with redirect_stdout(output):
                        self.assertEqual(application.main([]), 1)
        self.assertIn("Cannot export chunks", logs.output[0])
        self.assertIn("denied", logs.output[0])
        self.assertNotIn("Saved chunks", output.getvalue())

    def test_processed_directory_creation_failure_is_logged(self) -> None:
        with patch("main.load_documents", return_value=[]):
            with patch.object(
                Path, "mkdir", side_effect=PermissionError("denied")
            ):
                with self.assertLogs("main", level="ERROR") as logs:
                    self.assertEqual(application.main([]), 1)
        self.assertIn("Cannot export chunks", logs.output[0])

    def test_json_preserves_unicode_and_creates_directory(self) -> None:
        pages = [{"content": "\u00e9\U0001f642",
                  "metadata": {"source": "\u00e9.pdf", "page": 1}}]
        with patch("main.load_documents", return_value=pages):
            with redirect_stdout(StringIO()):
                self.assertEqual(application.main([]), 0)
        text = self.output_path.read_bytes().decode("utf-8")
        self.assertIn("\u00e9\U0001f642", text)
        self.assertEqual(json.loads(text), chunk_documents(pages))

    def test_unicode_preview_with_windows_console_encoding(self) -> None:
        pages = [{"content": "Paper \u22c6\U0001f642",
                  "metadata": {"source": "paper.pdf", "page": 1}}]
        output_bytes = BytesIO()
        with TextIOWrapper(output_bytes, encoding="cp1252") as output:
            with patch("main.load_documents", return_value=pages):
                with redirect_stdout(output):
                    self.assertEqual(application.main([]), 0)
            output.flush()
            text = output_bytes.getvalue().decode("utf-8")
            self.assertIn(pages[0]["content"], text)


if __name__ == "__main__":
    unittest.main()

"""Tests for the ingestion application summary."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

import main as application


class MainTests(unittest.TestCase):
    """Verify reporting, input path resolution, and empty input handling."""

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
                application.main()
        loader.assert_called_once_with(
            Path(application.__file__).resolve().parent / "data" / "raw"
        )
        text = output.getvalue()
        self.assertIn("Successfully loaded PDF sources: 2", text)
        self.assertIn("Successfully extracted pages: 3", text)
        for page in pages:
            metadata = page["metadata"]
            self.assertIn(
                f"Source: {metadata['source']} | Page: {metadata['page']} | "
                f"Characters: {len(page['content'])}",
                text,
            )
        self.assertTrue(text.endswith("x" * 300 + "\n"))
        self.assertNotIn("PREVIEW_MUST_STOP_HERE", text)
        self.assertNotIn("Second page", text)
        self.assertNotIn("Another document", text)

    def test_empty_results(self) -> None:
        output = StringIO()
        with patch("main.load_documents", return_value=[]):
            with redirect_stdout(output):
                application.main()
        text = output.getvalue()
        self.assertIn("Successfully loaded PDF sources: 0", text)
        self.assertIn("Successfully extracted pages: 0", text)
        self.assertIn("No extractable pages found", text)
        self.assertNotIn("First page preview", text)

    def test_directory_access_error_is_logged(self) -> None:
        with patch(
            "main.load_documents", side_effect=FileNotFoundError("missing")
        ):
            with self.assertLogs("main", level="ERROR") as logs:
                application.main()
        self.assertIn("Cannot load documents: missing", logs.output[0])


if __name__ == "__main__":
    unittest.main()

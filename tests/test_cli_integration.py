"""End-to-end CLI tests with generated PDFs and isolated application copies."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from test_document_loader import write_pdf


class CliIntegrationTests(unittest.TestCase):
    """Run the actual entry point, loader, chunker, and JSON writer offline."""

    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.directory = Path(temporary_directory.name)
        self.project = self.directory / "project"
        self.project.mkdir()
        (self.project / "src").mkdir()
        self.raw_directory = self.project / "data" / "raw"
        self.raw_directory.mkdir(parents=True)
        self.output_path = self.project / "data" / "processed" / "chunks.json"
        source_root = Path(__file__).resolve().parent.parent
        for relative_path in (
            "main.py", "src/__init__.py", "src/document_loader.py",
            "src/text_splitter.py",
        ):
            shutil.copy2(
                source_root / relative_path, self.project / relative_path
            )

    def run_cli(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        """Bound each subprocess to ten seconds and run outside its project."""
        return subprocess.run(
            [sys.executable, "-B", str(self.project / "main.py"), *arguments],
            cwd=self.directory,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=False,
        )

    def test_real_pdf_to_json_for_both_strategies(self) -> None:
        write_pdf(self.raw_directory / "paper.pdf", ["ABCDEFGHIJKL", "XYZ"])
        for strategy in ("fixed", "boundary"):
            with self.subTest(strategy=strategy):
                result = self.run_cli(
                    "--strategy", strategy, "--chunk-size", "5",
                    "--chunk-overlap", "2",
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                self.assertIn("Successfully extracted pages: 2", result.stdout)
                self.assertIn(f"Chunking strategy: {strategy}", result.stdout)
                self.assertIn("Chunk size: 5", result.stdout)
                self.assertIn("Chunk overlap: 2", result.stdout)
                self.assertIn("Total chunks: 5", result.stdout)
                chunks = json.loads(
                    self.output_path.read_text(encoding="utf-8")
                )
                self.assertEqual(
                    [chunk["content"] for chunk in chunks],
                    ["ABCDE", "DEFGH", "GHIJK", "JKL", "XYZ"],
                )
                self.assertEqual(
                    [chunk["metadata"]["page"] for chunk in chunks],
                    [1, 1, 1, 1, 2],
                )
                self.assertEqual(chunks[-1]["metadata"], {
                    "source": "paper.pdf", "page": 2,
                    "chunk_id": "paper.pdf_page_2_chunk_0", "chunk_index": 0,
                    "start_char": 0, "end_char": 3,
                })

    def test_empty_ingestion_replaces_stale_json(self) -> None:
        self.output_path.parent.mkdir()
        self.output_path.write_text('[{"stale": true}]', encoding="utf-8")
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(self.output_path.read_text()), [])
        self.assertIn("Total chunks: 0", result.stdout)
        self.assertIn("Average chunk length: 0.00", result.stdout)

    def test_invalid_cli_configuration_preserves_previous_export(self) -> None:
        self.output_path.parent.mkdir()
        original = '[{"stale": true}]'
        self.output_path.write_text(original, encoding="utf-8")
        # Missing input must not mask invalid CLI configuration.
        self.raw_directory.rmdir()
        for arguments in (
            ("--chunk-size", "0"),
            ("--chunk-overlap", "1000"),
            ("--chunk-size", "1.5"),
            ("--strategy", "unknown"),
        ):
            with self.subTest(arguments=arguments):
                result = self.run_cli(*arguments)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("error:", result.stderr)
                self.assertNotIn("Cannot load documents", result.stderr)
                self.assertNotIn("Saved chunks", result.stdout)
                self.assertEqual(self.output_path.read_text(), original)


if __name__ == "__main__":
    unittest.main()

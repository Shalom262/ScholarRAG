"""Offline tests: real PDF fixtures and filesystem checks, then mocked units."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from pypdf import PdfWriter
from pypdf.errors import PdfReadError
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from src.document_loader import load_documents, load_pdf


def write_pdf(
    path: Path, texts: list[str], password: str | None = None
) -> None:
    """Write simple text pages without additional dependencies."""
    writer = PdfWriter()
    for text in texts:
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        stream = DecodedStreamObject()
        stream.set_data(
            f"BT /F1 12 Tf 10 100 Td ({text}) Tj ET".encode("ascii")
        )
        page[NameObject("/Contents")] = stream
    if password is not None:
        writer.encrypt(password, algorithm="RC4-128")
    writer.write(path)


class TemporaryDirectoryTestCase(unittest.TestCase):
    """Provide an isolated directory that is removed after each test."""

    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.directory = Path(self.temporary_directory.name)


class DocumentLoaderFixtureTests(TemporaryDirectoryTestCase):
    """Use real files and generated PDFs; no parser or loader mocks."""

    def test_extracts_trimmed_text_with_physical_page_numbers(self) -> None:
        path = self.directory / "paper.PDF"
        write_pdf(path, ["  First page  ", "   ", "Third page"])
        expected = [
            {"content": "First page", "metadata": {
                "source": "paper.PDF", "page": 1,
            }},
            {"content": "Third page", "metadata": {
                "source": "paper.PDF", "page": 3,
            }},
        ]
        for file_path in (path, str(path)):
            with self.subTest(input_type=type(file_path)):
                with self.assertLogs(
                    "src.document_loader", level="WARNING"
                ) as logs:
                    self.assertEqual(load_pdf(file_path), expected)
                self.assertIn("Skipping page 2", logs.output[0])

    def test_blank_pdf_returns_empty_list(self) -> None:
        path = self.directory / "blank.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=300, height=300)
        writer.write(path)
        with self.assertLogs("src.document_loader", level="WARNING"):
            self.assertEqual(load_pdf(path), [])

    def test_missing_file(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
            load_pdf(self.directory / "missing.pdf")

    def test_directory_is_not_a_pdf_file(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a file"):
            load_pdf(self.directory)

    def test_non_pdf_extension(self) -> None:
        path = self.directory / "paper.txt"
        path.write_text("text", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Expected a .pdf"):
            load_pdf(path)

    def test_invalid_and_corrupt_pdfs(self) -> None:
        path = self.directory / "broken.pdf"
        for content in (b"", b"not a PDF", b"%PDF-1.7\ntruncated"):
            with self.subTest(content=content):
                path.write_bytes(content)
                with self.assertRaisesRegex(ValueError, "invalid, corrupt"):
                    load_pdf(path)

    def test_password_protected_pdf(self) -> None:
        path = self.directory / "locked.pdf"
        write_pdf(path, ["Secret"], password="secret")
        with self.assertRaisesRegex(ValueError, "Password-protected"):
            load_pdf(path)

    def test_directory_order_and_failure_isolation(self) -> None:
        write_pdf(self.directory / "z.pdf", ["Last"])
        write_pdf(self.directory / "a.PDF", ["First"])
        write_pdf(self.directory / "locked.pdf", ["Secret"], password="secret")
        (self.directory / "broken.pdf").write_bytes(b"broken")
        (self.directory / "notes.txt").write_text("ignored", encoding="utf-8")
        nested = self.directory / "nested.pdf"
        nested.mkdir()
        write_pdf(nested / "child.pdf", ["Ignored"])
        with self.assertLogs("src.document_loader", level="ERROR") as logs:
            records = load_documents(str(self.directory))
        self.assertEqual(
            [record["content"] for record in records], ["First", "Last"]
        )
        self.assertEqual(len(logs.output), 2)
        for name in ("broken.pdf", "locked.pdf"):
            self.assertTrue(any(name in message for message in logs.output))

    def test_filename_order_with_multiple_pages(self) -> None:
        # Deliberately create files in a different order from filename sorting.
        for name in ("z.pdf", "b.pdf", "a.pdf"):
            write_pdf(self.directory / name, ["First", "Second"])
        records = load_documents(self.directory)
        self.assertEqual(
            records,
            [
                {"content": content,
                 "metadata": {"source": name, "page": number}}
                for name in ("a.pdf", "b.pdf", "z.pdf")
                for number, content in enumerate(("First", "Second"), start=1)
            ],
        )

    def test_empty_directory(self) -> None:
        self.assertEqual(load_documents(self.directory), [])

    def test_missing_directory(self) -> None:
        with self.assertRaisesRegex(
            FileNotFoundError, "directory does not exist"
        ):
            load_documents(self.directory / "missing")

    def test_file_instead_of_directory(self) -> None:
        path = self.directory / "file.pdf"
        path.touch()
        with self.assertRaisesRegex(NotADirectoryError, "not a directory"):
            load_documents(path)


class DocumentLoaderMockedUnitTests(TemporaryDirectoryTestCase):
    """Mock parser results and access errors; these do not verify PDF parsing."""

    def test_none_text_is_skipped(self) -> None:
        path = self.directory / "empty.pdf"
        path.touch()
        with patch("src.document_loader.PdfReader") as reader:
            reader.return_value.is_encrypted = False
            reader.return_value.pages = [
                Mock(extract_text=Mock(return_value=None))
            ]
            with self.assertLogs("src.document_loader", level="WARNING"):
                self.assertEqual(load_pdf(path), [])

    def test_file_access_failure(self) -> None:
        path = self.directory / "paper.pdf"
        path.touch()
        with patch.object(Path, "open", side_effect=PermissionError("denied")):
            with self.assertRaisesRegex(OSError, "Cannot access PDF") as error:
                load_pdf(path)
        self.assertIn(path.name, str(error.exception))
        self.assertIsInstance(error.exception.__cause__, PermissionError)

    def test_unexpected_document_failure_does_not_stop_batch(self) -> None:
        for name in ("a.pdf", "b.pdf"):
            (self.directory / name).touch()
        record = {
            "content": "Valid", "metadata": {"source": "b.pdf", "page": 1}
        }
        with patch("src.document_loader.load_pdf", side_effect=[
            RuntimeError("parser failed"), [record],
        ]) as loader:
            with self.assertLogs("src.document_loader", level="ERROR") as logs:
                self.assertEqual(load_documents(self.directory), [record])
        self.assertEqual(loader.call_count, 2)
        self.assertIn("a.pdf", logs.output[0])
        self.assertIn("parser failed", logs.output[0])

    def test_unreadable_document_does_not_stop_batch(self) -> None:
        for name in ("a.pdf", "b.pdf"):
            (self.directory / name).touch()
        real_open = Path.open

        def open_unless_denied(path: Path, *args, **kwargs):
            if path.name == "a.pdf":
                raise PermissionError("access denied")
            return real_open(path, *args, **kwargs)

        with patch.object(Path, "open", new=open_unless_denied):
            with patch("src.document_loader.PdfReader") as reader:
                reader.return_value.is_encrypted = False
                reader.return_value.pages = [
                    Mock(extract_text=Mock(return_value="Valid page"))
                ]
                with self.assertLogs(
                    "src.document_loader", level="ERROR"
                ) as logs:
                    records = load_documents(self.directory)
        self.assertEqual(records, [{
            "content": "Valid page",
            "metadata": {"source": "b.pdf", "page": 1},
        }])
        self.assertIn("a.pdf", logs.output[0])
        self.assertIn("access denied", logs.output[0])

    def test_page_extraction_failure_discards_partial_document(self) -> None:
        path = self.directory / "broken.pdf"
        path.touch()
        with patch("src.document_loader.PdfReader") as reader:
            reader.return_value.is_encrypted = False
            reader.return_value.pages = [
                Mock(extract_text=Mock(return_value="First page")),
                Mock(extract_text=Mock(side_effect=PdfReadError("bad page"))),
            ]
            with self.assertRaisesRegex(ValueError, "bad page"):
                load_pdf(path)
            with self.assertLogs("src.document_loader", level="ERROR"):
                self.assertEqual(load_documents(self.directory), [])


if __name__ == "__main__":
    unittest.main()

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from src.app import choose_pdf
from src.database import VectorStorageManager
from src.loader import DocumentPipeline


class CollectionFingerprintTests(unittest.TestCase):
    def test_collection_fingerprint_detects_current_source(self) -> None:
        with patch("src.database.chromadb.PersistentClient") as persistent_client:
            manager = VectorStorageManager.__new__(VectorStorageManager)
            manager.persist_dir = "test-vector-store"
            client = persistent_client.return_value
            client.list_collections.return_value = [SimpleNamespace(name="resume")]
            client.get_collection.return_value = SimpleNamespace(
                metadata={"source_fingerprint": "current"}
            )

            self.assertTrue(manager.collection_exists("resume"))
            self.assertTrue(manager.collection_is_current("resume", "current"))
            self.assertFalse(manager.collection_is_current("resume", "changed"))

    def test_collection_name_is_stable_per_pdf(self) -> None:
        pipeline = DocumentPipeline()
        with TemporaryDirectory() as temporary_directory:
            documents_dir = Path(temporary_directory)
            first_pdf = documents_dir / "first.pdf"
            second_pdf = documents_dir / "second.PDF"

            self.assertEqual(
                pipeline.collection_name(first_pdf, documents_dir),
                pipeline.collection_name(first_pdf, documents_dir),
            )
            self.assertNotEqual(
                pipeline.collection_name(first_pdf, documents_dir),
                pipeline.collection_name(second_pdf, documents_dir),
            )

    def test_pdf_selection_uses_one_valid_number(self) -> None:
        pdf_paths = [Path("first.pdf"), Path("second.pdf")]
        with patch("builtins.input", return_value="2"):
            self.assertEqual(choose_pdf(pdf_paths), Path("second.pdf"))

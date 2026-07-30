import hashlib
import os
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DocumentPipeline:
    def __init__(self,chunk_size:int=1000, chunk_overlap:int=150):
        print("Configuring built-in text splitter rules...")
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size = chunk_size,
            chunk_overlap = chunk_overlap,
            separators=["\n\n","\n"," ","",". "],
            length_function=len
        )

    def load_and_chunk_pdf(self,file_path:str) -> List[Document]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Target PDF file not found at: {file_path}")
        
        print(f"Parsing PDF document: {os.path.basename(file_path)}")
        loader = PyPDFLoader(file_path)
        raw_pages = loader.load()
        print(f"Successfully extracted {len(raw_pages)} raw pages.")

        chunks = self.splitter.split_documents(raw_pages)

        print(f"Generated {len(chunks)} text chunks for database ingestion.")
        return chunks

    @staticmethod
    def find_pdf_files(documents_dir: Path) -> List[Path]:
        """Return PDF files in a stable order, regardless of filename casing."""
        if not documents_dir.is_dir():
            return []
        return sorted(
            (path for path in documents_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"),
            key=lambda path: path.name.lower(),
        )

    @staticmethod
    def file_fingerprint(file_path: str) -> str:
        """Return a stable fingerprint used to detect changed source documents."""
        source_file = Path(file_path)
        if not source_file.is_file():
            raise FileNotFoundError(f"Target PDF file not found at: {file_path}")
        return hashlib.sha256(source_file.read_bytes()).hexdigest()

    @staticmethod
    def collection_name(file_path: Path, documents_dir: Path) -> str:
        """Create a stable, Chroma-safe collection name for one source PDF."""
        relative_name = file_path.relative_to(documents_dir).as_posix()
        name_hash = hashlib.sha256(relative_name.encode("utf-8")).hexdigest()[:16]
        return f"pdf_{name_hash}"


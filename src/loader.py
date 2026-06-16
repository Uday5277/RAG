import os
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


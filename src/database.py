from typing import List
from langchain_core.documents import Document
import chromadb
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
class VectorStorageManager:
    def __init__(self,persist_dir : str='../data/vector_store'):
        self.persist_dir = persist_dir
        
        print("Initilizing Huggingface embeddings...")

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        self.vector_store = None
    
    def create_or_load_store(self,collection_name : str, documents: List[Document] = None):
        if documents:
            print(f"Creating new vector store collection: {collection_name}...")

            self.vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_dir,
            collection_name=collection_name
        )
        else:
            print(f"Loading existing vector store from {self.persist_dir}...")
            self.vector_store = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embeddings
            )
    
    def similarity_search(self,query: str, k:int=3) -> List[Document]:
        print(f"Searching database for: {query}")

        retrieved_docs = self.vector_store.similarity_search(query,k)

        return retrieved_docs

                  
    

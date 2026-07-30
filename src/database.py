from pathlib import Path
from typing import Dict, List, Optional

from langchain_core.documents import Document
import chromadb
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from flashrank import Ranker, RerankRequest


class VectorStorageManager:
    """Create, load, and search a local Chroma collection."""

    def __init__(self, persist_dir: Optional[str] = None, model_cache_dir: Optional[str] = None):
        project_root = Path(__file__).resolve().parent.parent
        self.persist_dir = str(Path(persist_dir) if persist_dir else project_root / "data" / "vector_store")
        self.model_cache_dir = str(Path(model_cache_dir) if model_cache_dir else project_root / "data" / "models")

        print("Initializing local Ollama embeddings (nomic-embed-text)...")

        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        print("Initializing local FlashRank Reranker (ms-marco-MiniLM-L-12-v2)...")
        self.ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=self.model_cache_dir)
        self.vector_store = None
    
    def rerank_documents(self, query: str, documents: List[Document], top_n: int = 3) -> List[Document]:
        """
        Takes a list of retrieved documents, re-scores them relative to the query,
        and returns the top_n absolute best documents.
        """
        print(f"Reranking {len(documents)} documents down to top {top_n}...")

        if not documents:
            return []

        # FlashRank expects a specific list of dictionaries format
        passages = []
        for idx, doc in enumerate(documents):
            passages.append({
                "id": idx,
                "text": doc.page_content,
                "meta": doc.metadata
            })

        rank_request = RerankRequest(query=query, passages=passages)
        
        try:
            rerank_results = self.ranker.rerank(rank_request)
        except ValueError as error:
            if "token_type_ids" not in str(error):
                raise
            print("Reranker model is incompatible with this FlashRank version; using similarity ranking.")
            return documents[:top_n]

        final_reranked_docs = []

        for result in rerank_results[:top_n]:
            new_doc = Document(
                page_content=result["text"],
                metadata=result["meta"]
            )
            final_reranked_docs.append(new_doc)

        return final_reranked_docs

    def collection_exists(self, collection_name: str) -> bool:
        client = chromadb.PersistentClient(path=self.persist_dir)
        return collection_name in {collection.name for collection in client.list_collections()}

    def collection_is_current(self, collection_name: str, source_fingerprint: str) -> bool:
        """Return whether a collection was built from the current source PDF."""
        if not self.collection_exists(collection_name):
            return False

        client = chromadb.PersistentClient(path=self.persist_dir)
        collection = client.get_collection(collection_name)
        metadata = collection.metadata or {}
        return metadata.get("source_fingerprint") == source_fingerprint

    def delete_collection(self, collection_name: str) -> None:
        """Delete one named collection so it can be rebuilt from its source."""
        client = chromadb.PersistentClient(path=self.persist_dir)
        client.delete_collection(collection_name)

    def create_or_load_store(
        self,
        collection_name: str,
        documents: Optional[List[Document]] = None,
        collection_metadata: Optional[Dict[str, str]] = None,
    ) -> None:
        if documents is not None:
            if not documents:
                raise ValueError("Cannot create a vector store from an empty document list.")
            print(f"Creating new vector store collection: {collection_name}...")

            self.vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=self.persist_dir,
                collection_name=collection_name,
                collection_metadata=collection_metadata,
            )
        else:
            print(f"Loading existing vector store from {self.persist_dir}...")
            self.vector_store = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embeddings,
                collection_name=collection_name
            )
    
    def similarity_search(self, query: str, k: int = 3) -> List[Document]:
        print(f"Searching database for: {query}")

        if self.vector_store is None:
            raise RuntimeError("Vector store is not initialized.")

        return self.vector_store.similarity_search(query, k)

from typing import List
from langchain_core.documents import Document
import chromadb
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from flashrank import Ranker, RerankRequest
class VectorStorageManager:
    def __init__(self,persist_dir : str='../data/vector_store'):
        self.persist_dir = persist_dir
        
        print("Initilizing Huggingface embeddings...")

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        print("Initializing local FlashRank Reranker (ms-marco-MiniLM-L-6-v2)...")
        self.ranker = Ranker()
        self.vector_store = None
    
    def rerank_documents(self, query: str, documents: List[Document], top_n: int = 3) -> List[Document]:
        """
        Takes a list of retrieved documents, re-scores them relative to the query,
        and returns the top_n absolute best documents.
        """
        print(f"Reranking {len(documents)} documents down to top {top_n}...")
        
        # FlashRank expects a specific list of dictionaries format
        passages = []
        for idx, doc in enumerate(documents):
            passages.append({
                "id": idx,
                "text": doc.page_content,
                "meta": doc.metadata
            })
            
        # Create the formal rerank request object
        rank_request = RerankRequest(query=query, passages=passages)
        
        # Execute the mathematical cross-encoder re-scoring
        rerank_results = self.ranker.rerank(rank_request)
        
        # Re-map the sorted results back into standard LangChain Document objects
        final_reranked_docs = []
        # Take only up to top_n results
        for result in rerank_results[:top_n]:
            # Reconstruct the Document object matching our pipeline contract
            new_doc = Document(
                page_content=result["text"],
                metadata=result["meta"]
            )
            final_reranked_docs.append(new_doc)
            
        return final_reranked_docs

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

                  
    

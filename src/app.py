import os
from loader import DocumentPipeline
from database import VectorStorageManager
from generator import LLMGenerator

def main():
    pdf_path = r"C:\Users\Client\Desktop\RAG\complete pipeline\data\documents\RBI policy on Priority Sector Lending.pdf"
    collection_name = "Priority_Sector_Lending"

    print("=== STARTING CORPORATE COMPLIANCE AUDITOR RAG ENGINE ===")

    pipeline = DocumentPipeline()
    db_manager = VectorStorageManager()
    generator = LLMGenerator()

    if not os.path.exists("data/vector_store") or len(os.listdir("data/vector_store")) == 0:
        chunks = pipeline.load_and_chunk_pdf(pdf_path)
        db_manager.create_or_load_store(collection_name=collection_name,documents=chunks)

    else:
        db_manager.create_or_load_store(collection_name=collection_name)
    
    print("\nRAG Pipeline System Is Online and Loaded. Enter your questions below.")

    chat_history = []
    
    while True:
        user_query = input("\nAsk something about the DSA Paper (or type 'exit' to quit): ")
        if user_query.lower() == 'exit':
            break
            
        if not user_query.strip():
            continue
            

        processed_query = generator.contextualize_query(user_query, chat_history)
        
        broad_candidate_chunks = db_manager.similarity_search(processed_query, k=10)
        reranked_chunks = db_manager.rerank_documents(processed_query, broad_candidate_chunks, top_n=3)
        
        answer = generator.generate_answer(processed_query, reranked_chunks)
        
        print("\n================== AI RESPONDS ==================")
        print(answer)
        print("=================================================")
        
        chat_history.append(f"User: {user_query}")
        chat_history.append(f"AI: {answer}")

if __name__ == "__main__":
    main()
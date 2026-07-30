from pathlib import Path

try:  # Supports both `python src/app.py` and `python -m src.app`.
    from .loader import DocumentPipeline
    from .database import VectorStorageManager
    from .generator import LLMGenerator
except ImportError:
    from loader import DocumentPipeline
    from database import VectorStorageManager
    from generator import LLMGenerator


def choose_pdf(pdf_paths):
    """Prompt the user to select exactly one PDF to query."""
    print("\nAvailable PDFs:")
    for index, pdf_path in enumerate(pdf_paths, start=1):
        print(f"  {index}. {pdf_path.name}")

    while True:
        selection = input("Select a PDF by number (or type 'exit'): ").strip()
        if selection.lower() == "exit":
            return None
        try:
            selected_index = int(selection) - 1
            if 0 <= selected_index < len(pdf_paths):
                return pdf_paths[selected_index]
        except ValueError:
            pass

        print("Please enter a number from the list or 'exit'.")


def main():
    project_root = Path(__file__).resolve().parent.parent
    documents_dir = project_root / "data" / "documents"
    vector_store_path = project_root / "data" / "vector_store"

    print("=== STARTING LOCAL PDF RAG ENGINE ===")

    pipeline = DocumentPipeline()
    pdf_paths = pipeline.find_pdf_files(documents_dir)
    if not pdf_paths:
        print(f"No PDF files found in {documents_dir}. Add one or more PDFs and run again.")
        return

    pdf_path = choose_pdf(pdf_paths)
    if pdf_path is None:
        return

    collection_name = pipeline.collection_name(pdf_path, documents_dir)
    source_fingerprint = pipeline.file_fingerprint(str(pdf_path))
    db_manager = VectorStorageManager(persist_dir=str(vector_store_path))
    generator = LLMGenerator()

    if not db_manager.collection_is_current(collection_name, source_fingerprint):
        if db_manager.collection_exists(collection_name):
            print("Selected PDF changed or uses an older embedding model; rebuilding collection...")
            db_manager.delete_collection(collection_name)
        chunks = pipeline.load_and_chunk_pdf(str(pdf_path))
        db_manager.create_or_load_store(
            collection_name=collection_name,
            documents=chunks,
            collection_metadata={
                "source_fingerprint": source_fingerprint,
                "source_filename": pdf_path.name,
            },
        )

    else:
        db_manager.create_or_load_store(collection_name=collection_name)
    
    print("\nRAG Pipeline System Is Online and Loaded. Enter your questions below.")

    chat_history = []
    
    while True:
        user_query = input(f"\nAsk something about {pdf_path.name} (or type 'exit' to quit): ")
        if user_query.lower() == 'exit':
            break
            
        if not user_query.strip():
            continue
            

        processed_query = generator.contextualize_query(user_query, chat_history)
        
        broad_candidate_chunks = db_manager.similarity_search(processed_query, k=10)
        if not broad_candidate_chunks:
            print("\nNo relevant document content was found. Rebuild the collection and try again.")
            continue

        reranked_chunks = db_manager.rerank_documents(processed_query, broad_candidate_chunks, top_n=3)
        
        answer = generator.generate_answer(processed_query, reranked_chunks)
        
        print("\n================== AI RESPONDS ==================")
        print(answer)
        print("=================================================")
        
        chat_history.append(f"User: {user_query}")
        chat_history.append(f"AI: {answer}")

if __name__ == "__main__":
    main()

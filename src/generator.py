from typing import List
from langchain_core.documents import Document
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate

class LLMGenerator:
    def __init__(self,model_name="llama3"):
        self.model_name = model_name
        
        print(f"Connecting to local Ollama service using model: {model_name}...")

        self.llm = Ollama(model=model_name)

        raw_template = """You are a helpful and precise assistant. 
        Use the following pieces of retrieved context to answer the question at the end.

        Context:
        {context}

        Question:
        {question}

        Instructions:
        - Answer the question based ONLY on the provided context.
        - If the answer isn't there, say: "I do not have enough information."
        - Keep your answer concise and to the point.

        Answer:"""
        self.prompt = PromptTemplate(input_variables=["context","question"],
                                              template=raw_template)
        
    def generate_answer(self,query:str,retrived_docs:List[Document]) -> str:
        context_text = '\n\n'.join([doc.page_content for doc in retrived_docs])
        print("Formatting prompt and generating answer from LLM...")
        final_prompt = self.prompt.format(context=context_text,question=query)

        print("Sending prompt to LLM...")

        response = self.llm.invoke(final_prompt)

        return response
        
        
    

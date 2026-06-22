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
        
        condense_template = """
        Given the following chat history and a follow-up question, 
        rephrase the follow-up question to be a STANDALONE question 
        that can be understood without the chat history. 
        Do NOT answer the question, just reformulate it.
        If it is already a standalone question, return it verbatim.

        CRITICAL RULE: Output ONLY the raw rewritten question string. 
        Do NOT include introductory phrases like "Here is the standalone question:" or conversational filler. 
        Return ONLY the final standalone question.

        Chat History:
        {chat_history}

        Follow-up Question: {question}
        Standalone Question:"""
        
        self.condense_prompt = PromptTemplate(
            input_variables=["chat_history", "question"],
            template=condense_template
        )

    def contextualize_query(self, query: str, chat_history: list) -> str:
        """Rewrites a shorthand query into an independent query using chat history."""
        if not chat_history:
            return query
            
        print("Contextualizing query based on chat history...")
        
        history_str = "\n".join(chat_history)

        formatted_prompt = self.condense_prompt.format(chat_history=history_str, question=query)
 
        rewritten_query = self.llm.invoke(formatted_prompt).strip()
        
        print(f"-> Rewritten Query: '{rewritten_query}'")
        return rewritten_query
        
    def generate_answer(self,query:str,retrived_docs:List[Document]) -> str:
        context_text = '\n\n'.join([doc.page_content for doc in retrived_docs])
        print("Formatting prompt and generating answer from LLM...")
        final_prompt = self.prompt.format(context=context_text,question=query)

        print("Sending prompt to LLM...")

        response = self.llm.invoke(final_prompt)

        return response
        
        
    

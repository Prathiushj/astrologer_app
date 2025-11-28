import os
from langchain_openai import ChatOpenAI

def basic_llm_response(query: str):
    """Provides a basic, general response using the LLM for fallback conversations."""
    
    system_prompt = "You are a friendly, helpful, general-purpose chatbot. Answer concisely."
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    
    try:
        response = llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ])
        return response.content
    except Exception as e:
        return f"LLM Call Error: Could not generate response. Details: {e}"
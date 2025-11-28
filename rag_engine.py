import os
import json 
from dotenv import load_dotenv
from llm_engine import basic_llm_response

# LangChain / OpenAI imports
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# --- PATH SETUP ---
VECTOR_DIR = os.path.join(os.getcwd(), "data", "vectorstore")

def load_vectorstore():
    """Loads Chroma vectorstore."""
    print("\n--- 🔍 VECTORSTORE DEBUG INFO ---")
    print("VECTOR_DIR (Target):", VECTOR_DIR)
    
    exists = os.path.exists(VECTOR_DIR)
    print("Vectorstore Directory Exists? ->", exists)

    if not exists:
        print("ERROR: Directory not found. Please run chunk_text.py first.")
        return None
    
    try:
        embeddings = OpenAIEmbeddings() 
        vectordb = Chroma(
            persist_directory=VECTOR_DIR,
            embedding_function=embeddings,
        )
        print("✅ Vectorstore Loaded Successfully.")
        return vectordb
    except Exception as e:
        print(f"❌ CRITICAL Vectorstore load error: {e}")
        return None

def is_astrology_related(query: str, history: list) -> bool:
    """
    Uses the LLM itself to determine if the query is relevant to astrology 
    for the FIRST question in a chat.
    """
    # If there is existing history, we assume it's a conversational follow-up
    # and skip the strict filter to prevent blocking (THE GUARANTEED FIX)
    if len(history) > 0:
        return True 

    # If it's the first question, we proceed with the LLM classification
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
    
    # We use a highly structured system prompt for reliable JSON output
    system_prompt = f"""
You are a filter. Your task is to determine if the user's query is related to astrology (zodiac, planets, houses, compatibility, personality, etc.). This is the user's first question.

User Query: "{query}"

Respond ONLY with a JSON object: {{"is_relevant": true/false}}
"""
    try:
        response = llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Analyze the following query: {query}"},
        ])
        
        # Attempt to parse the JSON response
        result = json.loads(response.content.strip())
        return result.get("is_relevant", False)

    except Exception as e:
        print(f"Filter LLM Error, defaulting to true: {e}")
        return True 


def rag_answer(query: str, history: list):
    """
    Core function that handles all inputs, filtering, and RAG execution.
    """
    q = query.lower().strip()

    # 1️⃣ GREETINGS
    greetings = ["hi", "hello", "hey", "hii", "good morning", "good evening"]
    if any(g == q for g in greetings):
        return "Hello! 😊 I'm your expert astrology guide. Tell me your zodiac sign to begin!"

    # 2️⃣ CONTEXTUAL FILTER SOLUTION (Uses Layer 1 Logic)
    # The function now always returns True if history > 0
    if not is_astrology_related(query, history):
        return (
            "I'm designed to answer questions about astrology (zodiac signs, planets, "
            "houses, compatibility, etc.). Please keep your questions on topic."
        )

    # 3️⃣ RAG PIPELINE
    vectordb = load_vectorstore()
    
    if vectordb is None:
        return basic_llm_response(query) 

    # RAG Execution
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})
    docs = retriever.invoke(query)

    context = "\n\n".join([d.page_content for d in docs])

    # Convert history for LLM prompt
    history_text = "\n\n".join(f"[{m['role'].capitalize()}]: {m['content']}" for m in history)

    # Softened System Prompt
    system_prompt = f"""
You are an expert astrologer. **Prioritize** using the Context & Chat History to answer.
If the question is general astrology or the context is not helpful, use your **general astrology knowledge** to provide a concise, helpful answer.

Chat History:
{history_text}

Context (Knowledge Base):
{context}

Rules:
- Keep responses short (2–5 sentences).
- If the user's zodiac sign was mentioned earlier, remember it and reference it naturally.
- Be conversational and professional.
"""

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.6)

    # LLM call
    try:
        response = llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ])
        return response.content
    except Exception as e:
        return f"LLM Call Error: Could not generate response. Details: {e}"
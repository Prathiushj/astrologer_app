import os
import shutil
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

# --- Environment Setup and API Key Check ---
load_dotenv()
api = os.getenv("OPENAI_API_KEY")
if not api:
    raise Exception("OPENAI_API_KEY not found in .env. Please set it.")
os.environ["OPENAI_API_KEY"] = api

# --- PATH SETUP ---
VECTOR_DIR = os.path.join(os.getcwd(), "data", "vectorstore")
DATA_DIR = os.path.join(os.getcwd(), "data") # New path to the data directory

def chunk_and_embed_data():
    """
    Reads data from all .txt files in the data directory, 
    chunks it, and creates/persists the Chroma vector store.
    """
    
    all_raw_text = ""
    # 1. Loop through all files in the data directory
    for filename in os.listdir(DATA_DIR):
        if filename.endswith(".txt") and filename != "README.txt":
            file_path = os.path.join(DATA_DIR, filename)
            try:
                print(f"Reading data from: {filename}")
                with open(file_path, 'r', encoding='utf-8') as f:
                    # Add a separator between documents to help the splitter
                    all_raw_text += f.read() + "\n\n--- DOCUMENT END ---\n\n"
            except Exception as e:
                print(f"❌ ERROR reading {filename}: {e}")
                
    if not all_raw_text:
        print("❌ ERROR: No .txt files found in the 'data' directory or files were empty.")
        return
    
    # 2. Split text into manageable chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len,
        is_separator_regex=False,
    )
    docs = text_splitter.create_documents([all_raw_text])
    
    print(f"\nTotal chunks created: {len(docs)}")
    
    # 3. Initialize Embeddings
    embeddings = OpenAIEmbeddings()

    # 4. Create and persist the vector store
    if os.path.exists(VECTOR_DIR):
        print(f"Cleaning existing vectorstore directory: {VECTOR_DIR}")
        shutil.rmtree(VECTOR_DIR)
    
    os.makedirs(VECTOR_DIR, exist_ok=True)
    
    print(f"Creating vectorstore at: {VECTOR_DIR}...")
    
    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=VECTOR_DIR
    )
    
    print("✅ Vectorstore created successfully.")

if __name__ == "__main__":
    chunk_and_embed_data()
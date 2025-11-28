import streamlit as st
import os
from io import BytesIO
from llm_engine import basic_llm_response
from rag_engine import rag_answer
from PyPDF2 import PdfReader 
from dotenv import load_dotenv # <<< ADDED THIS IMPORT

# Load environment variables at the very beginning
load_dotenv() 

# --- Configuration ---
st.set_page_config(
    page_title="The Astro-Bot Oracle", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Thematic UI ---
def apply_custom_css():
    """Applies a celestial, dark theme to the Streamlit app."""
    st.markdown(
        """
        <style>
        /* Main background - Dark blue/purple for celestial feel */
        .stApp {
            background-color: #121223; 
            color: #E0E0FF; /* Light purple-white text */
        }
        
        /* Header/Title styling */
        h1 {
            color: #FFD700; /* Gold color */
            text-align: center;
            font-size: 2.5em;
            margin-bottom: 20px;
        }

        /* Chat bubbles */
        .stChatMessage {
            border-radius: 15px;
            padding: 10px 15px;
            margin: 10px 0;
            box-shadow: 2px 2px 8px rgba(0, 0, 0, 0.4);
        }

        /* User Message (Right) */
        .stChatMessage:nth-child(even) {
            background-color: #331A47; /* Darker purple */
            color: #FFFFFF;
            text-align: right;
            margin-left: 20%;
        }

        /* Bot Message (Left) */
        .stChatMessage:nth-child(odd) {
            background-color: #1E3A5F; /* Midnight blue */
            color: #E0E0FF;
            text-align: left;
            margin-right: 20%;
        }

        /* Sidebar styling */
        .css-1d391kg {
            background-color: #0A0A1A; /* Very dark background for sidebar */
        }
        
        /* User input area */
        .stTextInput > div > div > input {
            background-color: #282846; /* Slightly lighter input box */
            color: #FFFFFF;
            border: 1px solid #FFD700;
        }

        /* File Uploader styling */
        .stFileUploader {
            border: 2px dashed #4A2E70; /* Dashed purple border */
            border-radius: 10px;
            padding: 10px;
        }
        
        /* Info box styling */
        .stAlert {
            background-color: #4A2E70 !important;
            border-radius: 8px;
            color: #FFD700;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

# --- Helper Functions ---
def extract_text_from_pdf(uploaded_file):
    """Extracts text from a PDF file using PyPDF2."""
    text = ""
    try:
        pdf_reader = PdfReader(uploaded_file)
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
    except Exception as e:
        st.error(f"Error processing PDF: {e}")
        return None
    return text

def add_pdf_content_to_session(text_content):
    """Appends extracted PDF content to the chat history for context."""
    if 'pdf_content' not in st.session_state:
        st.session_state.pdf_content = []
    
    # Simple check to avoid adding the same large text multiple times
    if text_content not in st.session_state.pdf_content:
        st.session_state.pdf_content.append(text_content)
        st.session_state.messages.append(
            {"role": "assistant", "content": "✅ Horoscope PDF processed! I can now answer questions based on the uploaded data. Ask me about your chart placements."}
        )
        st.rerun()

# --- Sidebar Content ---
def sidebar_content():
    st.sidebar.title("🌌 Personalized Analysis")
    st.sidebar.markdown("---")
    
    st.sidebar.subheader("Upload Your Horoscope (PDF)")
    
    uploaded_file = st.sidebar.file_uploader(
        "Upload a PDF file containing your personal chart or report.", 
        type="pdf",
        key="pdf_uploader"
    )

    if uploaded_file:
        # Check if the file has already been processed in this session
        if uploaded_file.name not in st.session_state.get('uploaded_files', []):
            with st.spinner(f"Processing {uploaded_file.name}..."):
                pdf_text = extract_text_from_pdf(uploaded_file)
            
            if pdf_text:
                add_pdf_content_to_session(pdf_text)
                if 'uploaded_files' not in st.session_state:
                    st.session_state.uploaded_files = []
                st.session_state.uploaded_files.append(uploaded_file.name)
                st.rerun() 
            else:
                st.sidebar.error("Could not extract text from PDF.")
        else:
            st.sidebar.info("This file has already been processed.")
            
    st.sidebar.markdown("---")
    st.sidebar.subheader("About the Oracle")
    st.sidebar.info(
        "This bot uses a Retrieval-Augmented Generation (RAG) system based on your custom "
        "astrology knowledge base. It is designed to handle complex, contextual questions."
    )
    
# --- Main Application Logic ---

def main():
    # Final API Key Check
    if not os.getenv("OPENAI_API_KEY"):
        st.error(
            "🛑 API KEY MISSING! Please create a file named `.env` in your main project folder "
            "and add your OpenAI API key like this:\n\n"
            "`OPENAI_API_KEY=\"YOUR_KEY_HERE\"`"
        )
        st.stop()

    apply_custom_css()
    sidebar_content()

    st.title("The Astro-Bot Oracle")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hello! 🌕 I'm your expert astrology guide. Tell me your zodiac sign to begin, or upload your horoscope PDF in the sidebar for personalized analysis."}
        ]
        
    # --- Modify the rag_answer call to include PDF context ---
    def get_response(query):
        history = st.session_state.messages
        
        # 1. Combine PDF content into the prompt/context
        pdf_context = "\n\n".join(st.session_state.get('pdf_content', []))
        
        if pdf_context:
            # Inject PDF context into the query before sending to RAG
            full_query = f"Using this personalized chart data: [{pdf_context}]. Now, answer this question: {query}"
        else:
            full_query = query
        
        # 2. Get the RAG answer
        return rag_answer(full_query, history)


    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Accept user input
    if prompt := st.chat_input("Ask a question about your chart or astrology..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message in chat message container
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Consulting the stars..."):
                response = get_response(prompt)
                st.markdown(response)
        
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})

if __name__ == "__main__":
    
    # --- Dependency Check for PyPDF2 ---
    try:
        from PyPDF2 import PdfReader 
    except ImportError:
        st.error(
            "🛑 Dependency Error: Please run the following command to install PyPDF2 "
            "before running the app:\n\n`pip install PyPDF2`"
        )
        st.stop()
        
    main()
import streamlit as st
import os
from dotenv import load_dotenv
from ingest import IngestionPipeline
from rag_pipeline import RAGPipeline
from utils.loader import load_document

# Load environment variables
load_dotenv(override=True)

# Page configuration
st.set_page_config(
    page_title="RAG Chatbot Assistant",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS for modern UI and Dark/Light mode compatibility
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

    /* Global Body and Font Override */
    .stApp {
        font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }
    
    /* Sidebar styling overrides */
    [data-testid="stSidebar"] {
        background-color: var(--secondary-background-color) !important;
        border-right: 1px solid var(--border-color) !important;
    }
    
    /* File uploader styling */
    [data-testid="stFileUploader"] {
        background-color: var(--background-color) !important;
        border: 1px dashed var(--border-color) !important;
        border-radius: 14px !important;
        padding: 1.2rem !important;
        transition: all 0.3s ease !important;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #7c3aed !important;
    }
    [data-testid="stFileUploader"] section {
        background-color: transparent !important;
        border: none !important;
    }

    /* Primary button (Process Documents) */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #7c3aed, #06b6d4) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.6rem 1.5rem !important;
        font-weight: 600 !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 4px 12px rgba(124, 58, 237, 0.2) !important;
        width: 100%;
        margin-top: 10px;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-2px) scale(1.02) !important;
        box-shadow: 0 6px 20px rgba(124, 58, 237, 0.35) !important;
        background: linear-gradient(135deg, #8b5cf6, #0891b2) !important;
    }
    div.stButton > button[kind="primary"]:active {
        transform: translateY(0) scale(0.98) !important;
    }

    /* Custom suggestion card wrapper */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 16px !important;
        border: 1px solid var(--border-color) !important;
        background-color: var(--secondary-background-color) !important;
        padding: 1.25rem !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.02) !important;
        margin-bottom: 0.5rem;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: rgba(124, 58, 237, 0.4) !important;
        box-shadow: 0 12px 32px rgba(124, 58, 237, 0.08) !important;
        transform: translateY(-4px) scale(1.01);
    }

    /* Styled buttons inside suggestion cards */
    div.stButton > button:not([kind="primary"]) {
        border-radius: 10px !important;
        border: 1px solid var(--border-color) !important;
        background-color: rgba(124, 58, 237, 0.02) !important;
        color: var(--text-color) !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        padding: 0.45rem 1rem !important;
        transition: all 0.2s ease !important;
        width: 100%;
    }
    div.stButton > button:not([kind="primary"]):hover {
        border-color: #7c3aed !important;
        color: #7c3aed !important;
        background-color: rgba(124, 58, 237, 0.06) !important;
    }

    /* Chat Messages styling */
    [data-testid="stChatMessage"] {
        background-color: var(--secondary-background-color) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 18px !important;
        padding: 1rem 1.25rem !important;
        margin-bottom: 1.2rem !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.02) !important;
    }
    
    /* Source box citations */
    .source-box {
        background-color: var(--background-color);
        border-radius: 12px;
        padding: 14px;
        margin-top: 10px;
        margin-bottom: 10px;
        font-size: 0.88em;
        border: 1px solid var(--border-color);
        box-shadow: inset 0 2px 4px rgba(0,0,0,0.01);
    }
    .source-header {
        font-weight: 700;
        color: #7c3aed;
        margin-bottom: 6px;
    }

    /* Hero welcome UI */
    .hero-container {
        text-align: center;
        padding: 3rem 1rem 1rem 1rem;
        animation: fadeInUp 0.8s ease;
    }
    .hero-logo {
        font-size: 4rem;
        margin-bottom: 1rem;
        display: inline-block;
    }
    .hero-title {
        font-size: 2.8rem !important;
        font-weight: 800 !important;
        background: linear-gradient(135deg, #a78bfa, #22d3ee);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.8rem !important;
        letter-spacing: -0.03em !important;
    }
    .hero-subtitle {
        font-size: 1.1rem !important;
        color: var(--text-color);
        opacity: 0.7;
        max-width: 600px;
        margin: 0 auto 2.5rem auto !important;
        line-height: 1.6 !important;
    }
    
    /* Animation definition */
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(15px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* Chat input bar customization */
    [data-testid="stChatInput"] {
        border-radius: 16px !important;
        border: 1px solid var(--border-color) !important;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.04) !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: rgba(124, 58, 237, 0.4) !important;
        box-shadow: 0 8px 24px rgba(124, 58, 237, 0.08) !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "ingestion_pipeline" not in st.session_state:
    st.session_state.ingestion_pipeline = IngestionPipeline()
if "rag_pipeline" not in st.session_state:
    try:
        st.session_state.rag_pipeline = RAGPipeline()
    except ValueError as e:
        st.error(str(e))
        st.stop()
if "show_debug" not in st.session_state:
    st.session_state.show_debug = False

# Sidebar layout
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 1.5rem 0 1rem 0;">
        <span style="font-size: 3rem;">📁</span>
        <h2 style="margin-top: 0.5rem; font-weight: 800; font-size: 1.6rem; letter-spacing: -0.02em;">RAG Assistant</h2>
        <p style="font-size: 0.88rem; opacity: 0.7; margin-bottom: 1rem;">Upload documents (PDF, DOCX, TXT) to chat with them.</p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_files = st.file_uploader(
        "Upload your documents here", 
        type=["pdf", "docx", "txt"], 
        accept_multiple_files=True
    )

    if st.button("Process Documents", type="primary"):
        if not uploaded_files:
            st.warning("Please upload at least one document.")
        else:
            with st.spinner("Processing documents..."):
                progress_placeholder = st.empty()
                def update_progress(msg):
                    progress_placeholder.text(msg)

                for file in uploaded_files:
                    file_bytes = file.read()
                    file_name = file.name
                    
                    update_progress(f"Extracting text from {file_name}...")
                    extracted_text = load_document(file_name, file_bytes)
                    
                    if not extracted_text:
                        st.error(f"Failed to extract text or file is empty: {file_name}")
                        continue
                        
                    st.session_state.ingestion_pipeline.process_and_store(
                        extracted_text, 
                        source_name=file_name,
                        progress_callback=update_progress
                    )
                
                progress_placeholder.empty()
                st.success("Documents processed successfully!")

    st.divider()
    
    st.session_state.show_debug = st.checkbox("Show Retrieval Debugging Info", value=st.session_state.show_debug)
    
    if st.button("Clear Database"):
        with st.spinner("Clearing vector database..."):
            st.session_state.ingestion_pipeline.clear_database()
            st.session_state.messages = []
            st.success("Database cleared!")

# Main Chat Area - Check if we show suggestion dashboard or chat history
if not st.session_state.messages:
    st.markdown("""
    <div class="hero-container">
        <div class="hero-logo">🧠</div>
        <h1 class="hero-title">Chat with your Documents</h1>
        <p class="hero-subtitle">Upload your documents in the sidebar, click Process Documents, and start asking context-grounded questions.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown("### 📄 Summarize Document")
            st.markdown("Extract the key insights and main takeaways from all your uploaded files.")
            if st.button("Use Quick Prompt", key="btn_summarize", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": "Summarize the key points of the uploaded document."})
                st.rerun()
                
        with st.container(border=True):
            st.markdown("### 📈 Extract Data")
            st.markdown("Retrieve specific statistics, metrics, and numerical data from the documents.")
            if st.button("Use Quick Prompt", key="btn_data", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": "Extract all key statistics and numbers from the documents."})
                st.rerun()

    with col2:
        with st.container(border=True):
            st.markdown("### 🔎 Quick Analysis")
            st.markdown("Find the primary topics and underlying themes discussed in the uploaded files.")
            if st.button("Use Quick Prompt", key="btn_analysis", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": "What are the main topics covered in the uploaded files?"})
                st.rerun()
                
        with st.container(border=True):
            st.markdown("### 💡 General Insights")
            st.markdown("Generate summaries and high-level structural breakdowns of the content.")
            if st.button("Use Quick Prompt", key="btn_insights", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": "What insights can you provide from the uploaded documents?"})
                st.rerun()
else:
    # Render main title in compact style when active chat is running
    st.markdown("<h3 style='margin-bottom:1.5rem; font-weight:700;'>🧠 Chat with your Documents</h3>", unsafe_allow_html=True)
    
    # Display Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Display source chunks if debugging is enabled and role is assistant
            if message["role"] == "assistant" and "sources" in message and st.session_state.show_debug:
                with st.expander("View Source Chunks"):
                    for idx, chunk in enumerate(message["sources"], 1):
                        source = chunk["metadata"].get("source", "Unknown")
                        score = chunk.get("distance", "N/A")
                        st.markdown(f"""
                        <div class="source-box">
                            <div class="source-header">Source {idx}: {source} (Relevance Distance: {score:.4f})</div>
                            {chunk['text']}
                        </div>
                        """, unsafe_allow_html=True)

# Generate AI Response block (executes immediately when a new user message is detected)
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    prompt_text = st.session_state.messages[-1]["content"]
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Retrieve chunks
                retrieved_chunks = st.session_state.rag_pipeline.retrieve(prompt_text, top_k=5)
                
                # Generate Answer
                answer = st.session_state.rag_pipeline.generate_answer(
                    query=prompt_text, 
                    retrieved_chunks=retrieved_chunks
                )
                
                st.markdown(answer)
                
                # Show citations/chunks live if debugging enabled
                if st.session_state.show_debug and retrieved_chunks:
                    with st.expander("View Source Chunks"):
                        for idx, chunk in enumerate(retrieved_chunks, 1):
                            source = chunk["metadata"].get("source", "Unknown")
                            score = chunk.get("distance", 0.0)
                            st.markdown(f"""
                            <div class="source-box">
                                <div class="source-header">Source {idx}: {source} (Relevance Distance: {score:.4f})</div>
                                {chunk['text']}
                            </div>
                            """, unsafe_allow_html=True)
                
                # Save to history and rerun to render correctly
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": answer,
                    "sources": retrieved_chunks
                })
                st.rerun()
                
            except Exception as e:
                error_msg = f"An error occurred: {e}"
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })
                st.error(error_msg)
                st.rerun()

# User Input
if prompt := st.chat_input("Ask a question about the uploaded documents..."):
    # Add user message to chat history and rerun
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.rerun()


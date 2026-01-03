import streamlit as st
import os
from pathlib import Path
from document_processor import DocumentProcessor
from vector_store import VectorStore
from qa_engine import QAEngine
from utils import setup_directories, load_config

st.set_page_config(page_title="RAG Document Q&A", page_icon="📚", layout="wide")

if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'qa_engine' not in st.session_state:
    st.session_state.qa_engine = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'documents_loaded' not in st.session_state:
    st.session_state.documents_loaded = False

setup_directories()
config = load_config()

st.title("📚 RAG-Powered Document Q&A System")
st.markdown("Upload documents and ask questions about their content using AI-powered retrieval and generation.")

with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("OpenAI API Key", type="password", help="Enter your OpenAI API key")
    
    if api_key:
        os.environ['OPENAI_API_KEY'] = api_key
    
    st.divider()
    st.header("📄 Document Upload")
    uploaded_files = st.file_uploader("Upload documents", type=['pdf', 'txt', 'md'], accept_multiple_files=True)
    
    chunk_size = st.slider("Chunk Size", 200, 2000, config['chunk_size'], 100)
    chunk_overlap = st.slider("Chunk Overlap", 0, 500, config['chunk_overlap'], 50)
    
    if st.button("Process Documents", type="primary"):
        if not api_key:
            st.error("Please enter your OpenAI API key first!")
        elif not uploaded_files:
            st.error("Please upload at least one document!")
        else:
            with st.spinner("Processing documents..."):
                try:
                    doc_processor = DocumentProcessor(chunk_size, chunk_overlap)
                    all_chunks = []
                    
                    for uploaded_file in uploaded_files:
                        file_path = Path("data/uploaded") / uploaded_file.name
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        chunks = doc_processor.process_document(str(file_path))
                        all_chunks.extend(chunks)
                    
                    st.session_state.vector_store = VectorStore()
                    st.session_state.vector_store.add_documents(all_chunks)
                    st.session_state.qa_engine = QAEngine(st.session_state.vector_store, config)
                    st.session_state.documents_loaded = True
                    st.session_state.chat_history = []
                    st.success(f"✅ Processed {len(uploaded_files)} documents into {len(all_chunks)} chunks!")
                except Exception as e:
                    st.error(f"Error processing documents: {str(e)}")
    
    if st.session_state.documents_loaded:
        st.divider()
        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()

if not st.session_state.documents_loaded:
    st.info("👈 Upload documents from the sidebar to get started!")
else:
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("📎 View Sources"):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(f"**Source {i}:** {source['source']}")
                        st.markdown(f"*{source['content'][:300]}...*")
                        st.divider()
    
    if question := st.chat_input("Ask a question about your documents..."):
        st.session_state.chat_history.append({"role": "user", "content": question})
        
        with st.chat_message("user"):
            st.markdown(question)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.qa_engine.answer_question(question, st.session_state.chat_history[:-1])
                    st.markdown(response['answer'])
                    
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response['answer'],
                        "sources": response['sources']
                    })
                    
                    with st.expander("📎 View Sources"):
                        for i, source in enumerate(response['sources'], 1):
                            st.markdown(f"**Source {i}:** {source['source']}")
                            st.markdown(f"*{source['content'][:300]}...*")
                            st.divider()
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")

st.divider()
st.markdown('<div style="text-align: center; color: gray; font-size: 0.8em;">Built with Streamlit, OpenAI, and FAISS</div>', unsafe_allow_html=True)
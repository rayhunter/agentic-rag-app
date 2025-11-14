"""Streamlit RAG Application."""
import streamlit as st
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.config import Config
from src.document_processor import DocumentProcessor
from src.vector_store import OpenSearchVectorStore
from src.rag_agent import RAGAgent


# Page configuration
st.set_page_config(
    page_title="Agentic RAG Assistant",
    page_icon="🤖",
    layout="wide",
)


@st.cache_resource
def initialize_components():
    """Initialize all components."""
    if not Config.validate():
        st.error("⚠️ Please configure your OPENAI_API_KEY in .env file")
        st.stop()
    
    # Initialize document processor
    doc_processor = DocumentProcessor()
    
    # Initialize vector store
    vector_store = OpenSearchVectorStore(
        host=Config.OPENSEARCH_HOST,
        port=Config.OPENSEARCH_PORT,
        user=Config.OPENSEARCH_USER,
        password=Config.OPENSEARCH_PASSWORD,
        index_name=Config.INDEX_NAME,
        embedding_model=Config.EMBEDDING_MODEL,
        use_ssl=Config.OPENSEARCH_USE_SSL,
    )
    
    # Initialize RAG agent
    rag_agent = RAGAgent(
        vector_store=vector_store,
        openai_api_key=Config.OPENAI_API_KEY,
        model_name="gpt-4",
        top_k=5,
    )
    
    return doc_processor, vector_store, rag_agent


def main():
    """Main application."""
    st.title("🤖 Agentic RAG Assistant")
    st.markdown("Ask questions about your documents using AI-powered retrieval")
    
    # Initialize components
    try:
        doc_processor, vector_store, rag_agent = initialize_components()
    except Exception as e:
        st.error(f"Failed to initialize components: {str(e)}")
        st.info("Make sure OpenSearch is running and .env is configured correctly")
        st.stop()
    
    # Sidebar
    with st.sidebar:
        st.header("📚 Document Management")
        
        # File upload
        uploaded_files = st.file_uploader(
            "Upload Documents",
            type=["pdf", "docx", "pptx", "txt", "md"],
            accept_multiple_files=True,
        )
        
        if uploaded_files and st.button("Process Documents"):
            with st.spinner("Processing documents..."):
                total_chunks = 0
                
                for uploaded_file in uploaded_files:
                    # Save uploaded file temporarily
                    temp_path = Path("data") / uploaded_file.name
                    temp_path.write_bytes(uploaded_file.read())
                    
                    # Process and chunk document
                    chunks = doc_processor.process_and_chunk(
                        str(temp_path),
                        chunk_size=Config.CHUNK_SIZE,
                        overlap=Config.CHUNK_OVERLAP,
                    )
                    
                    # Add to vector store
                    if chunks:
                        vector_store.add_documents(chunks)
                        total_chunks += len(chunks)
                        st.success(f"✅ {uploaded_file.name}: {len(chunks)} chunks")
                    else:
                        st.error(f"❌ Failed to process {uploaded_file.name}")
                
                st.success(f"🎉 Processed {total_chunks} total chunks")
        
        st.divider()
        
        # Index statistics
        st.header("📊 Index Statistics")
        try:
            stats = vector_store.get_stats()
            if stats:
                st.metric("Documents", stats.get("document_count", 0))
                st.metric("Index Size", f"{stats.get('index_size', 0) / 1024:.2f} KB")
        except Exception as e:
            st.warning("Could not fetch statistics")
        
        st.divider()
        
        # Settings
        st.header("⚙️ Settings")
        
        # Initialize confirm state
        if "confirm_clear" not in st.session_state:
            st.session_state.confirm_clear = False
        
        if not st.session_state.confirm_clear:
            if st.button("🗑️ Clear Index", type="secondary"):
                st.session_state.confirm_clear = True
                st.rerun()
        else:
            st.warning("⚠️ Are you sure? This will delete all documents.")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("✅ Yes, Clear", type="primary"):
                    vector_store.delete_index()
                    st.session_state.confirm_clear = False
                    st.success("Index cleared!")
                    st.rerun()
            with col2:
                if st.button("❌ Cancel"):
                    st.session_state.confirm_clear = False
                    st.rerun()
    
    # Main chat interface
    st.header("💬 Chat")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message and message["sources"]:
                with st.expander("📄 Sources"):
                    for idx, source in enumerate(message["sources"], 1):
                        st.markdown(f"**Source {idx}:** {source}")
            if "confidence" in message:
                st.caption(f"Confidence: {message['confidence']}")
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = rag_agent.query_sync(prompt)
                    
                    st.markdown(response.answer)
                    
                    if response.sources:
                        with st.expander("📄 Sources"):
                            for idx, source in enumerate(response.sources, 1):
                                st.markdown(f"**Source {idx}:** {source}")
                    
                    st.caption(f"Confidence: {response.confidence}")
                    
                    # Add to chat history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response.answer,
                        "sources": response.sources,
                        "confidence": response.confidence,
                    })
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    main()

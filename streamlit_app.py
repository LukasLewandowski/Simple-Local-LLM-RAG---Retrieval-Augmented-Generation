import streamlit as st
import os
from rag_system import RAGSystem
import tempfile

# Page configuration
st.set_page_config(
    page_title="Local RAG PDF Assistant",
    page_icon="📚",
    layout="wide"
)

# Initialize RAG system
@st.cache_resource
def initialize_rag_system():
    return RAGSystem()

def main():
    st.title("📚 Local RAG PDF Assistant")
    st.markdown("Upload PDFs and ask questions using your local LM Studio model")
    
    # Initialize RAG system
    rag_system = initialize_rag_system()
    
    # Sidebar for system status and PDF management
    with st.sidebar:
        st.header("System Status")
        
        # Test system button
        if st.button("Test System"):
            with st.spinner("Testing system components..."):
                test_results = rag_system.test_system()
                
                for component, status in test_results.items():
                    if component == "llm_connection":
                        if status:
                            st.success("✅ LM Studio Connected")
                        else:
                            st.error("❌ LM Studio Connection Failed")
                    elif component == "embedding_model":
                        if status:
                            st.success("✅ Embedding Model Available")
                        else:
                            st.error("❌ Embedding Model Unavailable")
                    elif component == "vector_store":
                        st.info(f"📊 Vector Store: {status}")
        
        st.header("PDF Management")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=['pdf'],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            if st.button("Process Uploaded PDFs"):
                progress_bar = st.progress(0)
                total_chunks = 0
                processed = 0
                
                for i, uploaded_file in enumerate(uploaded_files):
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name
                    
                    try:
                        # Process the PDF
                        chunks = rag_system.add_pdf(tmp_path, source=uploaded_file.name)
                        total_chunks += chunks
                        processed += 1
                        if chunks:
                            st.success(f"✅ {uploaded_file.name}: {chunks} chunks")
                        else:
                            st.warning(f"⚠️ {uploaded_file.name}: no text found (scanned PDF?)")
                    except Exception as e:
                        st.error(f"❌ Error processing {uploaded_file.name}: {e}")
                    finally:
                        # Clean up temporary file
                        os.unlink(tmp_path)
                    
                    # Update progress
                    progress_bar.progress((i + 1) / len(uploaded_files))
                
                st.success(f"🎉 Processed {processed} of {len(uploaded_files)} files, created {total_chunks} chunks")
        
        # Directory processing
        st.subheader("Process Directory")
        directory_path = st.text_input("Enter directory path with PDFs:")
        
        if directory_path and st.button("Process Directory"):
            try:
                with st.spinner("Processing directory..."):
                    total_chunks, num_files, errors = rag_system.add_pdfs_from_directory(directory_path)
                    st.success(f"✅ Processed {num_files} files, created {total_chunks} chunks")
                    for file_name, error in errors.items():
                        st.error(f"❌ Error processing {file_name}: {error}")
            except Exception as e:
                st.error(f"❌ Error: {e}")
    
    # Main chat interface
    st.header("Ask Questions")
    
    # Query input
    query = st.text_input("Enter your question:", placeholder="What would you like to know about your documents?")
    
    # Number of documents to retrieve
    k = st.slider("Number of relevant chunks to retrieve:", min_value=1, max_value=10, value=4)
    
    if query and st.button("Ask Question"):
        with st.spinner("Searching and generating response..."):
            try:
                result = rag_system.query(query, k=k)
                
                # Display answer
                st.subheader("Answer")
                st.write(result["answer"])
                
                # Display sources
                if result["context_used"] and result["sources"]:
                    st.subheader("Sources")
                    for i, source in enumerate(result["sources"], 1):
                        st.write(f"{i}. **{source['file']}** - Page {source['page']}")
                
                # Display metadata
                with st.expander("Query Details"):
                    st.write(f"Documents retrieved: {result.get('num_docs_retrieved', 0)}")
                    st.write(f"Context used: {result['context_used']}")
                
            except Exception as e:
                st.error(f"❌ Error processing query: {e}")
    
    # Instructions
    with st.expander("How to use"):
        st.markdown("""
        1. **Start LM Studio**: Make sure your LM Studio is running on `http://localhost:1234`
        2. **Test System**: Click "Test System" to verify connections
        3. **Upload PDFs**: Use the sidebar to upload PDF files or specify a directory
        4. **Ask Questions**: Enter your questions in the main interface
        
        **Note**: Pages with less than 20 characters are automatically filtered out during processing.
        """)

if __name__ == "__main__":
    main()

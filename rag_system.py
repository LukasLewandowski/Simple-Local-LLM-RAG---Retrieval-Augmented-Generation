import os
from typing import Optional

from pdf_processor import PDFProcessor
from vector_store import VectorStore
from llm_client import LLMClient

class RAGSystem:
    def __init__(self):
        self.pdf_processor = PDFProcessor()
        self.vector_store = VectorStore()
        self.llm_client = LLMClient()
    
    def add_pdf(self, pdf_path: str, source: Optional[str] = None):
        """Add a PDF; source overrides the file name shown in answers (e.g. for uploads)"""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        # Process PDF
        documents = self.pdf_processor.process_pdf(pdf_path, source)
        
        # Add to vector store
        self.vector_store.add_documents(documents)
        
        return len(documents)
    
    def add_pdfs_from_directory(self, directory_path: str):
        """Add all PDFs from a directory; returns (chunks, files added, errors by file name)"""
        if not os.path.isdir(directory_path):
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        pdf_files = sorted(f for f in os.listdir(directory_path) if f.lower().endswith('.pdf'))
        total_chunks = 0
        errors = {}
        
        for pdf_file in pdf_files:
            pdf_path = os.path.join(directory_path, pdf_file)
            try:
                chunks = self.add_pdf(pdf_path)
            except Exception as e:
                # One unreadable file should not stop the rest
                errors[pdf_file] = str(e)
                continue
            total_chunks += chunks
            print(f"Added {pdf_file}: {chunks} chunks")
        
        return total_chunks, len(pdf_files) - len(errors), errors
    
    def query(self, question: str, k: int = 4) -> dict:
        """Query the RAG system"""
        # Retrieve relevant documents
        relevant_docs = self.vector_store.similarity_search(question, k=k)
        
        if not relevant_docs:
            return {
                "answer": "No relevant documents found in the database.",
                "sources": [],
                "context_used": False
            }
        
        # Generate response
        answer = self.llm_client.generate_response(question, relevant_docs)
        
        # Extract source information
        sources = []
        for doc in relevant_docs:
            source_info = {
                "file": os.path.basename(doc.metadata.get('source', 'Unknown')),
                "page": doc.metadata.get('page_number', 'N/A'),
                "chunk": doc.metadata.get('chunk_id', 'N/A')
            }
            if source_info not in sources:
                sources.append(source_info)
        
        return {
            "answer": answer,
            "sources": sources,
            "context_used": True,
            "num_docs_retrieved": len(relevant_docs)
        }
    
    def test_system(self) -> dict:
        """Test all components of the RAG system"""
        results = {}
        
        # Test LLM connection
        results["llm_connection"] = self.llm_client.test_connection()
        
        # Test embedding model
        try:
            self.vector_store.embeddings.embed_query("Hello")
            results["embedding_model"] = True
        except Exception as e:
            print(f"Embedding test failed: {e}")
            results["embedding_model"] = False
        
        # Test vector store
        try:
            results["vector_store"] = f"Connected - {self.vector_store.count()} chunks"
        except Exception as e:
            results["vector_store"] = f"Error: {e}"
        
        return results

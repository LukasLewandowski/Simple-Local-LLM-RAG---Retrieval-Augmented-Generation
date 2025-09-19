import os
from typing import List
from pdf_processor import PDFProcessor
from vector_store import VectorStore
from llm_client import LLMClient

class RAGSystem:
    def __init__(self):
        self.pdf_processor = PDFProcessor()
        self.vector_store = VectorStore()
        self.llm_client = LLMClient()
    
    def add_pdf(self, pdf_path: str):
        """Add a PDF to the RAG system"""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        # Process PDF
        documents = self.pdf_processor.process_pdf(pdf_path)
        
        # Add to vector store
        self.vector_store.add_documents(documents)
        
        return len(documents)
    
    def add_pdfs_from_directory(self, directory_path: str):
        """Add all PDFs from a directory"""
        if not os.path.exists(directory_path):
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        pdf_files = [f for f in os.listdir(directory_path) if f.lower().endswith('.pdf')]
        total_chunks = 0
        
        for pdf_file in pdf_files:
            pdf_path = os.path.join(directory_path, pdf_file)
            chunks = self.add_pdf(pdf_path)
            total_chunks += chunks
            print(f"Added {pdf_file}: {chunks} chunks")
        
        return total_chunks, len(pdf_files)
    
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
        
        # Test vector store
        try:
            if self.vector_store.vectorstore:
                doc_count = self.vector_store.vectorstore._collection.count()
                results["vector_store"] = f"Connected - {doc_count} documents"
            else:
                results["vector_store"] = "No documents loaded"
        except Exception as e:
            results["vector_store"] = f"Error: {e}"
        
        return results
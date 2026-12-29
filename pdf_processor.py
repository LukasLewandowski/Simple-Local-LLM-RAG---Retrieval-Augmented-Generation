from typing import Dict, List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

class PDFProcessor:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
    
    def extract_text_from_pdf(self, pdf_path: str, source: Optional[str] = None) -> List[Dict]:
        """Extract text from PDF and filter pages with less than 20 characters"""
        pages_data = []
        
        with open(pdf_path, 'rb') as file:
            pdf_reader = PdfReader(file)
            
            for page_num, page in enumerate(pdf_reader.pages):
                text = page.extract_text()
                
                # Filter pages with less than 20 characters
                if len(text.strip()) >= 20:
                    pages_data.append({
                        'page_number': page_num + 1,
                        'text': text.strip(),
                        'source': source or pdf_path
                    })
        
        return pages_data
    
    def chunk_documents(self, pages_data: List[Dict]) -> List[Document]:
        """Split pages into chunks and create Document objects"""
        documents = []
        
        for page_data in pages_data:
            # Create chunks from page text
            chunks = self.text_splitter.split_text(page_data['text'])
            
            for i, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        'source': page_data['source'],
                        'page_number': page_data['page_number'],
                        'chunk_id': i
                    }
                )
                documents.append(doc)
        
        return documents
    
    def process_pdf(self, pdf_path: str, source: Optional[str] = None) -> List[Document]:
        """Complete PDF processing pipeline; source overrides the name stored for the file"""
        print(f"Processing PDF: {pdf_path}")
        
        # Extract text from PDF
        pages_data = self.extract_text_from_pdf(pdf_path, source)
        print(f"Extracted {len(pages_data)} valid pages")
        
        # Chunk the documents
        documents = self.chunk_documents(pages_data)
        print(f"Created {len(documents)} chunks")
        
        return documents

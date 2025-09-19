import chromadb
from chromadb.config import Settings
from langchain.vectorstores import Chroma
from langchain.embeddings.base import Embeddings
from langchain.schema import Document
from typing import List
import os
import requests
from dotenv import load_dotenv

load_dotenv()

class LMStudioEmbeddings(Embeddings):
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents"""
        embeddings = []
        for text in texts:
            embedding = self._get_embedding(text)
            embeddings.append(embedding)
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        return self._get_embedding(text)
    
    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for a single text"""
        url = f"{self.base_url}/embeddings"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        data = {
            "model": self.model,
            "input": text
        }
        
        response = requests.post(url, headers=headers, json=data)
        if response.status_code == 200:
            result = response.json()
            return result["data"][0]["embedding"]
        else:
            raise Exception(f"Embedding API error: {response.status_code} - {response.text}")

class VectorStore:
    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = "./chroma_db"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        
        # Initialize custom LM Studio embeddings
        self.embeddings = LMStudioEmbeddings(
            base_url=os.getenv("OPENAI_API_BASE"),
            api_key=os.getenv("OPENAI_API_KEY"),
            model="text-embedding-nomic-embed-text-v1.5"
        )
        
        # Initialize ChromaDB
        self.vectorstore = None
        self._initialize_vectorstore()
    
    def _initialize_vectorstore(self):
        """Initialize or load existing ChromaDB vectorstore"""
        try:
            # Try to load existing vectorstore
            self.vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory
            )
            print(f"Loaded existing vectorstore with {self.vectorstore._collection.count()} documents")
        except Exception as e:
            print(f"Creating new vectorstore: {e}")
            self.vectorstore = None
    
    def add_documents(self, documents: List[Document]):
        """Add documents to the vector store"""
        if not documents:
            print("No documents to add")
            return
        
        if self.vectorstore is None:
            # Create new vectorstore
            self.vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                collection_name=self.collection_name,
                persist_directory=self.persist_directory
            )
        else:
            # Add to existing vectorstore
            self.vectorstore.add_documents(documents)
        
        # Persist the changes
        self.vectorstore.persist()
        print(f"Added {len(documents)} documents to vectorstore")
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Search for similar documents"""
        if self.vectorstore is None:
            print("No vectorstore available")
            return []
        
        results = self.vectorstore.similarity_search(query, k=k)
        return results
    
    def get_retriever(self, k: int = 4):
        """Get a retriever for the vectorstore"""
        if self.vectorstore is None:
            return None
        return self.vectorstore.as_retriever(search_kwargs={"k": k})
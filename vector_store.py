import os
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from openai import OpenAI

import config

EMBEDDING_BATCH_SIZE = 64


class LMStudioEmbeddings(Embeddings):
    def __init__(self, base_url: str, api_key: str, model: str):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents"""
        embeddings = []
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            response = self.client.embeddings.create(
                model=self.model,
                input=texts[start:start + EMBEDDING_BATCH_SIZE],
                encoding_format="float"
            )
            embeddings.extend(
                item.embedding for item in sorted(response.data, key=lambda item: item.index)
            )
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        return self.embed_documents([text])[0]


class VectorStore:
    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = "./chroma_db"):
        self.embeddings = LMStudioEmbeddings(
            base_url=config.API_BASE,
            api_key=config.API_KEY,
            model=config.EMBEDDING_MODEL
        )

        # Opens the existing collection or creates an empty one; Chroma persists automatically
        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            # Absolute, because Chroma caches open databases by the path it is given
            persist_directory=os.path.abspath(persist_directory)
        )
        print(f"Opened vectorstore with {self.count()} chunks")

    def count(self) -> int:
        """Number of stored chunks"""
        return self.vectorstore._collection.count()

    def add_documents(self, documents: List[Document]):
        """Add documents, replacing chunks stored earlier for the same sources"""
        if not documents:
            print("No documents to add")
            return

        sources = {doc.metadata["source"] for doc in documents}
        old_ids = {
            chunk_id
            for source in sources
            for chunk_id in self.vectorstore.get(where={"source": source}, include=[])["ids"]
        }
        new_ids = [
            f"{doc.metadata['source']}#{doc.metadata['page_number']}#{doc.metadata['chunk_id']}"
            for doc in documents
        ]

        # Write in batches because Chroma limits the size of a single write
        for start in range(0, len(documents), 1000):
            self.vectorstore.add_documents(
                documents[start:start + 1000], ids=new_ids[start:start + 1000]
            )

        # Drop stale chunks only once the new ones are safely stored
        stale_ids = list(old_ids - set(new_ids))
        for start in range(0, len(stale_ids), 1000):
            self.vectorstore.delete(ids=stale_ids[start:start + 1000])

        print(f"Added {len(documents)} chunks to vectorstore")

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Search for similar documents"""
        if self.count() == 0:
            return []
        return self.vectorstore.similarity_search(query, k=k)

    def get_retriever(self, k: int = 4):
        """Get a retriever for the vectorstore"""
        return self.vectorstore.as_retriever(search_kwargs={"k": k})

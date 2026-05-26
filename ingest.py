import os
import uuid
import chromadb
from typing import List, Dict, Any
from utils.chunker import chunk_text
from utils.embedder import Embedder

class IngestionPipeline:
    def __init__(self, persist_directory: str = "chroma_store", collection_name: str = "rag_chatbot"):
        # Ensure directory exists
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize ChromaDB persistent client
        self.chroma_client = chromadb.PersistentClient(path=persist_directory)
        
        # We will use our own embedder to get embeddings and store them directly
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"} # Use cosine similarity
        )
        self.embedder = Embedder()

    def process_and_store(self, extracted_text: str, source_name: str, progress_callback=None):
        """
        Processes text into chunks, generates embeddings, and stores them in ChromaDB.
        """
        if not extracted_text.strip():
            return
            
        # 1. Chunking
        chunks = chunk_text(extracted_text, source=source_name, chunk_size=600, overlap=100)
        if not chunks:
            return

        texts = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]
        ids = [f"{source_name}_{uuid.uuid4()}" for _ in chunks]

        # 2. Embedding
        # Call progress_callback to inform UI if provided
        if progress_callback:
            progress_callback(f"Generating embeddings for {len(chunks)} chunks from {source_name}...")
        
        embeddings = self.embedder.generate_embeddings(texts)

        # 3. Store in Vector Database
        if progress_callback:
            progress_callback("Saving embeddings to database...")

        # Batch insert into ChromaDB to handle many chunks efficiently
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            self.collection.add(
                documents=texts[i:i+batch_size],
                embeddings=embeddings[i:i+batch_size],
                metadatas=metadatas[i:i+batch_size],
                ids=ids[i:i+batch_size]
            )

    def clear_database(self):
        """Deletes all entries in the collection."""
        count = self.collection.count()
        if count > 0:
            results = self.collection.get()
            self.collection.delete(ids=results["ids"])

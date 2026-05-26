import os
import chromadb
import google.generativeai as genai
from typing import List, Dict, Any, Tuple
from utils.embedder import Embedder
from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)

class RAGPipeline:
    def __init__(self, persist_directory: str = "chroma_store", collection_name: str = "rag_chatbot"):
        # Configure Gemini API
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is not set. Please add it to the .env file.")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-2.5-flash", generation_config={"temperature": 0.0})

        # Initialize ChromaDB and Embedder
        self.chroma_client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self.embedder = Embedder()

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieves the top_k most relevant chunks from ChromaDB for a given query.
        """
        if self.collection.count() == 0:
            return []

        # Generate embedding for the query
        query_embedding = self.embedder.generate_embeddings([query])[0]

        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        retrieved_chunks = []
        if results["documents"] and results["documents"][0]:
            for i in range(len(results["documents"][0])):
                retrieved_chunks.append({
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i]  # Cosine distance (lower is more similar)
                })
        return retrieved_chunks

    def format_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Formats retrieved chunks into a single context string."""
        context_parts = []
        for idx, chunk in enumerate(chunks, 1):
            source = chunk['metadata'].get('source', 'Unknown source')
            context_parts.append(f"--- Chunk {idx} (Source: {source}) ---\n{chunk['text']}\n")
        return "\n".join(context_parts)

    def generate_answer(self, query: str, retrieved_chunks: List[Dict[str, Any]], chat_history: List[Dict[str, str]] = None) -> str:
        """
        Generates an answer using the Gemini API based on the exact prompt template.
        """
        if not retrieved_chunks:
            return "I do not have information in the uploaded documents."

        # Dynamically reload environment variables and configure in case the key changed
        load_dotenv(override=True)
        api_key = os.environ.get("GEMINI_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)

        context = self.format_context(retrieved_chunks)

        # Exact prompt logic requested
        prompt = f"""You are a strict AI assistant. Your sole purpose is to answer questions based EXACTLY on the provided context.

CRITICAL INSTRUCTIONS:
1. Answer ONLY using the provided context.
2. If the provided context does not contain the answer, you MUST reply exactly with: 'I do not have information in the uploaded documents.'
3. Do not attempt to guess, assume, or use your own training data under any circumstances.
4. Do not hallucinate.

CONTEXT:
{context}

USER QUESTION:
{query}
"""
        
        try:
            # We use generate_content for a single call
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error communicating with Gemini API: {e}"

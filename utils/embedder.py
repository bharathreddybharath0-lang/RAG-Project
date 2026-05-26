from sentence_transformers import SentenceTransformer
from typing import List

class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initializes the sentence-transformer model.
        It downloads the model on the first run.
        """
        self.model = SentenceTransformer(model_name)

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generates embeddings for a list of strings.
        """
        if not texts:
            return []
        embeddings = self.model.encode(texts, show_progress_bar=False)
        # Convert numpy arrays to lists of floats
        return embeddings.tolist()

import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


class Portfolio:
    def __init__(self, file_path="app/resource/my_portfolio.csv"):
        self.data = pd.read_csv(file_path)

        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

        self.texts = self.data["Techstack"].tolist()
        self.links = self.data["Links"].tolist()

        # Build embeddings
        self.embeddings = self.embedder.encode(self.texts)
        self.embeddings = np.array(self.embeddings).astype("float32")

        # FAISS index
        self.index = faiss.IndexFlatL2(self.embeddings.shape[1])
        self.index.add(self.embeddings)

    def load_portfolio(self):
        # FAISS is in-memory, nothing to persist
        pass

    def query_links(self, skills_text):
        if not skills_text.strip():
            return []

        query_embedding = self.embedder.encode([skills_text])
        query_embedding = np.array(query_embedding).astype("float32")

        _, indices = self.index.search(query_embedding, k=2)

        return [{"url": self.links[i]} for i in indices[0]]

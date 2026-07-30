from typing import Sequence

import ollama
from ollama import EmbeddingsResponse
from ollama._client import Client


class Embeddings:
    def __init__(self, host: str, model_name: str = None):
        self.client: Client = ollama.Client(host=host)
        self.embedding_model: str|None = model_name

    def embed_text(self, texts: list[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for text in texts:
            embeddings_response: EmbeddingsResponse = self.client.embeddings(model=self.embedding_model, prompt=text)
            embeddings.append(embeddings_response.embedding)
        return embeddings
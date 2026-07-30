import os
import pickle
import re
from typing import List

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from models.chunk import Chunk

_TOKEN_RE = re.compile(r"\b\w+\b")


class SparseIndexer:
    def __init__(
            self, index_path: str
    ):
        self.index_path = index_path

    def _tokenize(self, text: str) -> list[str]:
        """Lowercase, punctuation-stripped word tokenizer. BM25Retriever's default
        is `str.split()`, which treats "results." and "results" as different
        tokens — this fixes that."""
        return _TOKEN_RE.findall(text.lower())

    def _load_all_chunks(self) -> List[Chunk]:
        if not os.path.exists(self.index_path):
            return []
        with open(self.index_path, 'rb') as f:
            data = pickle.load(f)
        return data['chunks']

    def _save_chunks(self, chunks: List[Chunk]) -> None:
        tokenized: List[Document] = [Document(page_content=c.text, metadata={
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "source": c.source,
            "page": c.page,
        }) for c in chunks]
        retriever: BM25Retriever = BM25Retriever.from_documents(tokenized)
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        with open(self.index_path, 'wb') as f:
            pickle.dump(retriever, f)

    def upsert_chunks(self, new_chunks: List[Chunk]) -> None:
        all_chunks = self._load_all_chunks() + new_chunks
        self._save_chunks(all_chunks)

    def remove_document(self, doc_id: str) -> None:
        all_chunks = [chunk_data for chunk_data in self._load_all_chunks() if chunk_data.doc_id != doc_id]
        self._save_chunks(all_chunks)

    def search(self, query: str, top_k_searches: int = 20) -> List[dict]:
        resultant_chunks: List[dict] = []
        if not os.path.exists(self.index_path):
            raise Exception("Path not found")
        with open(self.index_path, 'rb') as f:
            data = pickle.load(f)
        if data is None:
            return resultant_chunks
        score = data.vectorizer.get_scores(query)
        ranked = sorted(zip(data.docs, score), key=lambda x: x[1], reverse=True)[:top_k_searches]
        for chunk_data, score in ranked:
            resultant_chunks.append({
                "chunk_id": chunk_data.metadata["chunk_id"],
                "text": chunk_data.page_content,
                "source": chunk_data.metadata["source"],
                "page": chunk_data.metadata["page"],
                "score": float(score),
            })

        return resultant_chunks

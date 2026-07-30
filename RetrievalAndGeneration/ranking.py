from typing import List
from sentence_transformers import CrossEncoder

class Ranking:
    def __init__(self, encoder: CrossEncoder) -> None:
        self.encoder = encoder

    def rerank(self, question: str, chunks: List[dict], top_k: int = 5) -> List[dict]:
        if not chunks:
            return []
        pairs = [(question, chunk["text"]) for chunk in chunks]
        scores = self.encoder.predict(pairs)
        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = float(score)
        return sorted(chunks, key=lambda k: k["rerank_score"], reverse=True)[:top_k]

    def reciprocal_rank_fusion(
            self,
            result_lists: List[List[dict]],
            top_k: int = 60
    ) -> List[dict]:
        fusion_scores = {}
        chunk_lookup = {}

        for results in result_lists:
            for rank, chunk in enumerate(results):
                chunk_id = chunk["chunk_id"]
                if chunk_id not in chunk_lookup:
                    chunk_lookup[chunk_id] = chunk
                fusion_scores[chunk_id] = fusion_scores.get(chunk_id, 0) + 1 / (top_k + rank + 1)

        ranked_ids = sorted(fusion_scores, key=lambda k: fusion_scores[k], reverse=True)
        results = []
        for chunk_id in ranked_ids:
            chunk = dict(chunk_lookup[chunk_id])
            chunk["fusion_score"] = fusion_scores[chunk_id]
            results.append(chunk)
        return results
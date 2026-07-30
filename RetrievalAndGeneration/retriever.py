from typing import List

from Ingestion.embeddings.dense_store import DenseStore
from Ingestion.embeddings.embeddings import Embeddings
from Ingestion.embeddings.sparse_indexer import SparseIndexer
from RetrievalAndGeneration.ranking import Ranking


class Retriever:

    def __init__(
            self,
            candidate_pool_size: int,
            embeddings: Embeddings,
            dense_store: DenseStore,
            sparse_indexer: SparseIndexer,
            ranking: Ranking,
            min_similarity_score: float,
    ):
        self.candidate_pool_size: int = candidate_pool_size
        self.embeddings: Embeddings = embeddings
        self.dense_store: DenseStore = dense_store
        self.sparse_indexer: SparseIndexer = sparse_indexer
        self.ranking: Ranking = ranking
        self.min_similarity_score: float = min_similarity_score

    def retrieve(self, question: str, top_k: int) -> List[dict]:
        query_embeddings: list[float] = self.embeddings.embed_text([question])[0]
        dense_result: List[dict] = self.dense_store.query_similar(query_embeddings, top_k=top_k)
        sparse_result: List[dict] = self.sparse_indexer.search(query=question, top_k_searches=top_k)
        fused: List[dict] = self.ranking.reciprocal_rank_fusion([dense_result, sparse_result])
        reranked: List[dict] = self.ranking.rerank(question, fused, top_k)

        return [chunk for chunk in reranked if chunk.get("rerank_score", 1.0) > self.min_similarity_score]

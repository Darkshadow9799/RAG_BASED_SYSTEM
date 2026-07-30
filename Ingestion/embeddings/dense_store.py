import uuid
from typing import List

from qdrant_client import QdrantClient
from qdrant_client.conversions import common_types
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

from models.chunk import Chunk


class DenseStore:
    def __init__(
            self,
            collection_name: str,
            embedding_dim: int,
            qdrant_url: str,
    ):
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self.qdrant_client = QdrantClient(url=qdrant_url)

        if not self.qdrant_client.collection_exists(self.collection_name):
            self.qdrant_client.create_collection(
                collection_name=self.collection_name,
                embedding_dim=self.embedding_dim,
            )

    def upsert_chunks(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None:
        points: List[PointStruct] = []
        for idx, chunk in enumerate(chunks):
            points.append(
                PointStruct(
                    id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id)),
                    vector=embeddings[idx],
                    payload=chunk.__dict__
                )
            )
        response = self.qdrant_client.upsert(collection_name=self.collection_name, points=points)
        print(response)

    def query_similar(self, embedding: list[float], top_k: int) -> List[dict]:
        response: common_types.QueryResponse = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=embedding,
            limit=top_k,
        )
        results: List[dict] = []

        for re in response.points:
            results.append({
                "chunk_id": re.payload["chunk_id"],
                "text": re.payload["text"],
                "source": re.payload["source"],
                "page": re.payload["page"],
                "score": re.score,
            })

        return results

    def delete_document(self, document_id: str) -> None:
        self.qdrant_client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=document_id))])
        )

    def list_document(self) -> List[dict]:
        seen = {}
        offset = None
        while True:
            points, offset = self.qdrant_client.scroll(
                collection_name=self.collection_name,
                with_payload=True,
                with_vectors=False,
                limit=256,
                offset=offset,
            )
            for point in points:
                doc_id = point.payload["doc_id"]
                if doc_id not in seen:
                    seen[doc_id] = {
                        "doc_id": doc_id,
                        "filename": point.payload["source"],
                        "chunk_count": 0
                    }
                    seen[doc_id]["chunk_count"] += 1
            if offset is None:
                break
        return list(seen.values())
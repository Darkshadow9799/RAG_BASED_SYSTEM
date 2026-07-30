from pydantic import BaseModel

class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    source: str
    page: str
    chunk_index: int
    token_count: int

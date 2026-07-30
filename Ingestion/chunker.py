import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from models.chunk import Chunk

class Chunker:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=200)

    def chunk_text(
            self, pages: list[Document],
            doc_id: str,  file_name: str,
            max_tokens: int = 600, overlap_tokens: int = 200
    ) -> list [Chunk]:
        chunks: list[Chunk] = []
        chunk_index = 0

        for idx, page in enumerate(pages):
            raw_chunks: list[str] = self.text_splitter.split_text(page.page_content)
            for chunk in raw_chunks:
                chunks.append(Chunk(
                    chunk_id=str(uuid.uuid4()),
                    doc_id=doc_id,
                    text=chunk.strip(),
                    source=file_name,
                    page=file_name+str(idx),
                    chunk_index=chunk_index,
                    token_count=len(chunk)
                ))
            chunk_index += 1

        return chunks
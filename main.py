import os
import uuid

import ollama
from sentence_transformers import CrossEncoder

from Ingestion.documentLoader import DocumentLoader
from Ingestion.chunker import Chunker
from Ingestion.embeddings import embeddings
from Ingestion.embeddings.dense_store import DenseStore
from Ingestion.embeddings.sparse_indexer import SparseIndexer
from Ingestion.embeddings.embeddings import Embeddings
from RetrievalAndGeneration.generator import Generator
from RetrievalAndGeneration.ranking import Ranking
from RetrievalAndGeneration.retriever import Retriever


# This is a sample Python script.

# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.


def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press Ctrl+F8 to toggle the breakpoint.

# See PyCharm help at https://www.jetbrains.com/help/pycharm/


def ingester(path: str):
    # file_name, ext = os.path.basename(path).split(".")
    # document_loader = DocumentLoader()
    # pages = document_loader.load_data(path, ext)
    # chunker = Chunker()
    # chunks = chunker.chunk_text(pages=pages, doc_id=str(uuid.uuid4()), file_name=file_name)
    embeddings = Embeddings(host="http://localhost:11434", model_name="nomic-embed-text")
    sparse_indexer = SparseIndexer(index_path="./data/bm25_index.pkl")
    # embeddings_data = embeddings.embed_text([chunk.text for chunk in chunks])
    dense_store = DenseStore(collection_name="./documents", embedding_dim=768, qdrant_url="http://localhost:6333")
    # dense_store.upsert_chunks(chunks, embeddings_data)
    # sparse_indexer.upsert_chunks(chunks)
    # response = {
    #     "doc_id": str(uuid.uuid4()),
    #     "chunk_created": len(chunks),
    #     "status": "ready"
    # }
    # print(response)
    ranking = Ranking(CrossEncoder("BAAI/bge-reranker-base"))
    retriever = Retriever(
        candidate_pool_size=20,
        embeddings=embeddings,
        dense_store=dense_store,
        sparse_indexer=sparse_indexer,
        ranking=ranking,
        min_similarity_score=-1.0,
    )
    generator = Generator(ollama_client=ollama.Client("http://localhost:11434"), system_prompt_filepath='', generator_model_name='llama3.1:8b')
    chunks = retriever.retrieve("What's the experience of the candidate?", 5)
    answer = generator.generate_answer(question="What's the experience of Aayush?",chunks=chunks)
    print(answer)



# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    path = "C:\\Users\jaina\Arjun\Projects\\RAG\Aayush Jain Resume.pdf"
    ingester(path)
    # print(os.path.basename(path))

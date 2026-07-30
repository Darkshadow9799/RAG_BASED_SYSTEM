from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredFileLoader
from langchain_community.document_loaders.base import BaseLoader
from langchain_core.documents import Document

class DocumentLoader:
    def __init__(self):
        self.loaders = {
            "pdf": self.load_pdf,
            "docx": self.load_docx,
            "txt": self.load_text,
            "md": self.load_text
        }
        self.base_loader = BaseLoader()

    def load_pdf(self, path: str) -> BaseLoader:
        return PyPDFLoader(path)

    def load_docx(self, path: str) -> BaseLoader:
        return UnstructuredFileLoader(path)

    def load_text(self, path: str) -> BaseLoader:
        return TextLoader(path)

    def load_data(self, path: str, ext: str) -> list[Document]:
        self.base_loader = self.loaders[ext](path)
        return self.base_loader.load()

# document_loaders = DocumentLoader()
# path = "C:\\Users\jaina\Arjun\Projects\RAG\Aayush Jain Resume.pdf"
# print(path)
# page = document_loaders.load_data("C:\\Users\jaina\Arjun\Projects\RAG\Aayush Jain Resume.pdf", ".pdf")
# print(page[0].metadata)
# document_loaders.loaders[".pdf"]("C:\Users\jaina\Arjun\Projects\RAG\Aayush Jain Resume.pdf")

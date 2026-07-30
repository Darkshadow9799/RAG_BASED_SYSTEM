from typing import List

from ollama import Client, ChatResponse

class Generator:
    def __init__(
            self,
            ollama_client: Client,
            system_prompt_filepath: str,
            generator_model_name: str
    ):
        self.ollama_client = ollama_client
        self.SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the
provided context below. Follow these rules strictly:
- You MAY synthesize, infer, and summarize across multiple context blocks — the
  answer does not need to appear verbatim in any single block. For example, if
  asked what a document is about, describe its overall subject based on the
  topics covered across all the context blocks, even if no single block states
  it explicitly.
- Only refuse (say "I don't have enough information in the documents to answer
  that.") if the context blocks are genuinely unrelated to the question — not
  merely because the exact answer isn't spelled out in one sentence.
- Do not use outside knowledge beyond what's in the context.
- Cite sources inline using the [n] markers matching the context blocks.
- Be concise and direct."""
            # self._get_system_prompt(system_prompt_filepath)
        self.generator_model_name = generator_model_name

    def _get_system_prompt(self, system_prompt_filepath: str) -> str:
        system_prompt: str = ''
        with open(system_prompt_filepath, "r", encoding="utf-8") as f:
            system_prompt = f.read()
        return system_prompt

    def _build_context(self, chunks: List[dict]) -> str:
        blocks: List[str] = []
        for idx, chunk in enumerate(chunks):
            page_info = f",p.{chunk['page'] if chunk.get('page') else ''}"
            blocks.append(f"[{idx + 1}] (source: {chunk['source']}{page_info})\n{chunk['text']}")
        return "\n\n".join(blocks)

    def generate_answer(self, question: str, chunks: List[dict]) -> str:
        if not chunks:
            return "I don't have enough information in the documents to answer that."
        context: str = self._build_context(chunks)
        messages: List[dict] = [
            { 'role': 'system', 'content': self.SYSTEM_PROMPT },
            { 'role': 'user', 'content': f"Context:\n{context}\n\nQuestion: {question}" },
        ]
        response: ChatResponse = self.ollama_client.chat(model=self.generator_model_name, messages=messages)
        return response.message.content or ''
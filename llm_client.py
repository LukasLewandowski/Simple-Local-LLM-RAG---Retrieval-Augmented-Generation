import re
from typing import List

from langchain_core.documents import Document
from openai import OpenAI

import config


class LLMClient:
    def __init__(self):
        self.client = OpenAI(base_url=config.API_BASE, api_key=config.API_KEY)
        self.model_name = config.MODEL_NAME

    def generate_response(self, query: str, context_docs: List[Document]) -> str:
        """Generate response using retrieved context"""

        # Prepare context from retrieved documents
        context = "\n\n".join([
            f"Source: {doc.metadata.get('source', 'Unknown')} (Page {doc.metadata.get('page_number', 'N/A')})\n{doc.page_content}"
            for doc in context_docs
        ])

        # Create the prompt
        prompt = f"""Based on the following context, please answer the question. If the answer cannot be found in the context, please say so.

Context:
{context}

Question: {query}

Answer:"""

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context. Be accurate and cite sources when possible."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            max_tokens=config.MAX_TOKENS
        )

        answer = self._strip_reasoning(response.choices[0].message.content or "")
        if not answer:
            raise RuntimeError(
                "The model returned no answer. A reasoning model may have used up "
                f"its token limit ({config.MAX_TOKENS}); try raising MAX_TOKENS in .env."
            )
        return answer

    @staticmethod
    def _strip_reasoning(text: str) -> str:
        """Remove the leading <think> block that reasoning models emit"""
        # An unclosed block means the output was cut off before the answer
        return re.sub(r"^\s*<think>.*?(</think>|\Z)", "", text, flags=re.DOTALL).strip()

    def test_connection(self) -> bool:
        """Test connection to LM Studio"""
        try:
            self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=10
            )
            return True
        except Exception as e:
            print(f"Connection test failed: {e}")
            return False

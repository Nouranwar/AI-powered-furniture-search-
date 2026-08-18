from typing import Optional
from venv import logger

import cohere

from src.LLM.base_class import BaseLLMProvider, LLMResponse, EmbeddingResponse


class CohereProvider(BaseLLMProvider):
    def __init__(
        self,
        model_name: str = "command-r7b-12-2024",
        embedding_model: str = "embed-v4.0",
        api_key: Optional[str] = None,
        timeout: int = 120,
        **kwargs
    ):
        super().__init__(
            model_name=model_name,
            api_key=api_key,
            timeout=timeout,
            **kwargs
        )

        if not self.api_key:
            raise ValueError("Cohere API key is required")

        self.embedding_model = embedding_model
        self.client = cohere.ClientV2(api_key=self.api_key, timeout=self.timeout)

    def is_available(self) -> bool:
        try:
            # lightweight call to confirm the key/connection works
            self.client.models.list(endpoint="chat")
            return True
        except Exception:  # noqa: BLE001
            return False

    def generateText(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 512
    ) -> LLMResponse:

        messages = []

        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })

        messages.append({
            "role": "user",
            "content": prompt
        })

        response = self.client.chat(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )

        # Cohere's chat response can contain multiple blocks, but we only want the text blocks
        content = "".join(
            block.text for block in response.message.content
            if getattr(block, "type", None) == "text"
        )

        return LLMResponse(
            content=content,
            model=self.model_name,
            provider="cohere",
            raw=response.dict() if hasattr(response, "dict") else None
        )

    def embed(self, text: str) -> EmbeddingResponse:
        response = self.client.embed(
            texts=[text],
            model=self.embedding_model,
            input_type="search_document",
            embedding_types=["float"]
        )

        vector = response.embeddings.float_[0]

        return EmbeddingResponse(
            embedding=vector,
            model=self.embedding_model,
            provider="cohere",
            raw=response.dict() if hasattr(response, "dict") else None
        )
    def generate_safe(self, prompt: str, **kwargs) -> LLMResponse | None:
        try:
            self._validate_prompt(prompt)
            return self.generateText(prompt, **kwargs)
        except Exception: # noqa: BLE001
            logger.exception("[%s] generateText() failed", self.__class__.__name__)
            return None
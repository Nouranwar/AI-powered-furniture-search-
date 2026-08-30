from typing import Optional

import cohere

from src.LLM.base_class import (
    BaseLLMProvider,
    LLMResponse,
    EmbeddingResponse
)


class CohereProvider(BaseLLMProvider):

    def __init__(
        self,
        model_name: str = "command-r7b-12-2024",
        embed_model_name: str = "embed-v4.0",
        api_key: Optional[str] = None,
        timeout: int = 120,
        **kwargs
    ):
        super().__init__(
            embed_model_name=embed_model_name,
            model_name=model_name,
            api_key=api_key,
            timeout=timeout,
            **kwargs
        )

        if not self.api_key:
            raise ValueError("Cohere API key is required")

        self.client = cohere.ClientV2(
            api_key=self.api_key,
            timeout=self.timeout
        )

    def is_available(self) -> bool:
        try:
            self.client.models.list(endpoint="chat")
            return True
        except Exception:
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

        content = "".join(
            block.text
            for block in response.message.content
            if getattr(block, "type", None) == "text"
        )

        return LLMResponse(
            content=content,
            model=self.model_name,
            provider="cohere",
            raw=response.dict()
            if hasattr(response, "dict")
            else None
        )

    def embed(self, text: str) -> EmbeddingResponse:

        response = self.client.embed(
            texts=[text],
            model=self.embed_model_name,
            input_type="search_document",
            embedding_types=["float"]
        )

        vector = response.embeddings.float_[0]

        return EmbeddingResponse(
            embedding=vector,
            model=self.embed_model_name,
            provider="cohere",
            raw=response.dict()
            if hasattr(response, "dict")
            else None
        )

    def embed_batch(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        response = self.client.embed(
            texts=texts,
            model=self.embed_model_name,
            input_type="search_document",
            embedding_types=["float"]
        )

        return response.embeddings.float_

    def get_langchain_model(self, tools: Optional[list] = None):
        """Returns a LangChain compatible Cohere model, optionally bound with tools."""
        from langchain_cohere import ChatCohere
        llm = ChatCohere(
            cohere_api_key=self.api_key,
            model=self.model_name
        )
        if tools:
            return llm.bind_tools(tools)
        return llm
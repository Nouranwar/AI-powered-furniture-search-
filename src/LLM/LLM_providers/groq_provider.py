from typing import Optional

from groq import Groq

from src.LLM.base_class import BaseLLMProvider, LLMResponse


class GroqProvider(BaseLLMProvider):
    def __init__(
        self,
        model_name: str = "llama-3.1-8b-instant",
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
            raise ValueError("Groq API key is required")

        self.client = Groq(api_key=self.api_key,timeout=self.timeout)

    def is_available(self) -> bool:
        try:
            self.client.models.list()
            return True
        except Exception: # noqa: BLE001
            return False

    def generate(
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

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )

        content = response.choices[0].message.content or ""

        return LLMResponse(
            content=content,
            model=self.model_name,
            provider="groq",
            raw=response.model_dump()
        )
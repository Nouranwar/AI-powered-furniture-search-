from typing import Optional
from src.LLM.base_class import BaseLLMProvider
from src.LLM.LLM_providers.ollama_provider import OllamaProvider

class LLMFactory:
    # decides which provider class to initiate, only  import LLMFactory + BaseLLMProvider
    _provider_names = {"ollama", "gemini", "groq"}  # noqa: RUF012

    @classmethod
    def create(cls, provider_name: str, **kwargs) -> BaseLLMProvider:
        provider_name = provider_name.lower().strip()

        if provider_name not in cls._provider_names:
            raise ValueError(
                f"Unknown LLM provider '{provider_name}'. "
                f"Available: {sorted(cls._provider_names)}"
            )

        if provider_name == "ollama":
            return OllamaProvider(**kwargs)

        if provider_name == "gemini":
            from src.LLM.LLM_providers.gemini_provider import GeminiProvider
            return GeminiProvider(**kwargs)

        if provider_name == "groq":
            from src.LLM.LLM_providers.groq_provider import GroqProvider
            return GroqProvider(**kwargs)

        raise AssertionError("unreachable")
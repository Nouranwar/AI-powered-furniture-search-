from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..config.logs import logger

MAX_PROMPT_LENGTH = 500 


# normalizing the response from different LLM providers
@dataclass
class LLMResponse:
    content: str
    model: str
    provider: str
    raw: dict | None = None

@dataclass
class EmbeddingResponse:
    embedding: list[float]
    model: str
    provider: str
    raw: dict | None = None


# interface for LLM providers
class BaseLLMProvider(ABC):
    def __init__(self, model_name: str, api_key: str | None = None,
                 timeout: int = 120, **kwargs):
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout
        self.extra_config = kwargs

    # health check 
    @abstractmethod
    def is_available(self) -> bool:
        raise NotImplementedError

    # send the prompt, return a normalized LLMResponse
    @abstractmethod
    def generateText(self, prompt: str, system_prompt: str | None = None,
                 temperature: float = 0.2, max_tokens: int = 512) -> LLMResponse:
        raise NotImplementedError
    
    @abstractmethod
    def embed(self, text: str) -> EmbeddingResponse:
        raise NotImplementedError


    # shared validation & error handling
    def generate_safe(self, prompt: str, **kwargs) -> LLMResponse | None:
        try:
            self._validate_prompt(prompt)
            return self.generateText(prompt, **kwargs)
        except Exception:
            logger.exception("[%s] generateText() failed", self.__class__.__name__)
            return None
    def embed_safe(self, text: str, **kwargs) -> EmbeddingResponse | None:
        try:
            self._validate_prompt(text)
            return self.embed(text, **kwargs)
        except Exception:
            logger.exception("[%s] embed() failed", self.__class__.__name__)
            return None

    # prompt validation
    @staticmethod
    def _validate_prompt(prompt: str) -> None:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        if len(prompt) > MAX_PROMPT_LENGTH:
            raise ValueError(f"Prompt exceeds {MAX_PROMPT_LENGTH} characters")
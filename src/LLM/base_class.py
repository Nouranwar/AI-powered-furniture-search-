from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.config.logs import logger

MAX_PROMPT_LENGTH = 500 


@dataclass
class LLMResponse:
    # normalizing the response from different LLM providers into a consistent format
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


class BaseLLMProvider(ABC):
    # interface for LLM providers, all providers must implement the methods defined in this class
    def __init__(self, embed_model_name: str,model_name: str, api_key: str | None = None,
                 timeout: int = 120, **kwargs):
        self.embed_model_name = embed_model_name
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout
        self.extra_config = kwargs

    @abstractmethod
    def is_available(self) -> bool:
        # health check 
        raise NotImplementedError

    @abstractmethod
    def generateText(self, prompt: str, system_prompt: str | None = None,
                 temperature: float = 0.2, max_tokens: int = 512) -> LLMResponse:
        # send the prompt, return a normalized LLMResponse
        raise NotImplementedError
    @abstractmethod
    def embed(self, text: str) -> EmbeddingResponse:
        raise NotImplementedError


    def generate_safe(self, prompt: str, **kwargs) -> LLMResponse | None:
        # shared validation + error handling, so every provider gets the same failure behavior
        try:
            self._validate_prompt(prompt)
            return self.generate(prompt, **kwargs)
        except Exception:
            logger.exception("[%s] generate() failed", self.__class__.__name__)
            return None

    @staticmethod
    def _validate_prompt(prompt: str) -> None:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        if len(prompt) > MAX_PROMPT_LENGTH:
            raise ValueError(f"Prompt exceeds {MAX_PROMPT_LENGTH} characters")
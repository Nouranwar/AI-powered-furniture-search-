from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from src.config.logs import logger

MAX_PROMPT_LENGTH = 500 


@dataclass
class LLMResponse:
    # normalizing the response from different LLM providers into a consistent format
    content: str
    model: str
    provider: str
    raw: Optional[dict] = None


class BaseLLMProvider(ABC):
    # interface for LLM providers, all providers must implement the methods defined in this class
<<<<<<< Updated upstream
    def __init__(self, embed_model_name: str,model_name: str, api_key: str | None = None,timeout: int = 120, **kwargs):
        self.embed_model_name = embed_model_name
=======
    def __init__(self, model_name: str, api_key: Optional[str] = None,
                 timeout: int = 120, **kwargs):
>>>>>>> Stashed changes
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout
        self.extra_config = kwargs

    @abstractmethod
    def is_available(self) -> bool:
        # health check 
        raise NotImplementedError

    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None,
                 temperature: float = 0.2, max_tokens: int = 512) -> LLMResponse:
        # send the prompt, return a normalized LLMResponse
        raise NotImplementedError

    def get_langchain_model(self, tools: Optional[list] = None):
        """Returns a LangChain compatible model, optionally bound with tools."""
        raise NotImplementedError



    def generate_safe(self, prompt: str, **kwargs) -> Optional[LLMResponse]:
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
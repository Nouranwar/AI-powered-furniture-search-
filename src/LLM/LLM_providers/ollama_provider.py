import requests
from langchain_ollama import ChatOllama
from src.config.logs import logger
from src.LLM.base_class import BaseLLMProvider, LLMResponse


class OllamaProvider(BaseLLMProvider):
    def __init__(self, model_name: str = "qwen2.5-coder:7b ", host: str = "http://localhost:11434", **kwargs):
        super().__init__(model_name=model_name, **kwargs)
        self.host = host.rstrip("/")

    def generate(self, prompt: str, system_prompt=None, temperature: float = 0.2, max_tokens: int = 512) -> LLMResponse:
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "system": system_prompt or "",
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        try:
            response = requests.post(f"{self.host}/api/generate",json=payload, timeout=self.timeout)
            response.raise_for_status()
        except requests.RequestException:
            logger.exception("Ollama request failed (host=%s, model=%s)", self.host, self.model_name)
            raise

        data = response.json()
        return LLMResponse(
            content=data.get("response", "").strip(),
            model=self.model_name,
            provider="ollama",
            raw=data,
        )

    def is_available(self) -> bool:
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=5)
            return response.status_code == 200
        except requests.RequestException:
            return False

    def get_langchain_model(self, tools=None):
        llm = ChatOllama(model=self.model_name, base_url=self.host)
        if tools:
            llm = llm.bind_tools(tools)
        return llm
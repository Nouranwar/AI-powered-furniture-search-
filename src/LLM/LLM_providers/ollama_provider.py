import os
import requests
from src.config.logs import logger
from src.LLM.base_class import BaseLLMProvider, LLMResponse

LOCAL_URL = "http://localhost:11434"
CLOUD_URL = "https://ollama.com"

class OllamaProvider(BaseLLMProvider):
    def __init__(self, model_name: str = "llama3.1", use_cloud: bool = False, api_key: str = None, **kwargs):
        super().__init__(model_name=model_name, api_key=api_key, **kwargs)

        self.use_cloud = use_cloud

        if use_cloud:
            self.host = CLOUD_URL
            self.api_key = api_key or os.getenv("OLLAMA_API_KEY")

            if not self.api_key:
                raise ValueError("OLLAMA_API_KEY is required when using Ollama Cloud")

        else:
            self.host = LOCAL_URL
            self.api_key = None

    def _headers(self):
        if self.use_cloud:
            return {"Authorization": f"Bearer {self.api_key}"}

        return {}

    def generate(self, prompt: str, system_prompt: str = "", temperature: float = 0.2, max_tokens: int = 512) -> LLMResponse:

<<<<<<< HEAD
=======
    def generateText(self, prompt: str, system_prompt=None, temperature: float = 0.2, max_tokens: int = 512) -> LLMResponse:
>>>>>>> b00bcf87c10b2e9b050cec7b3288be5de314c797
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens}
        }

        try:
            response = requests.post(f"{self.host}/api/generate", json=payload, headers=self._headers(), timeout=self.timeout)

            response.raise_for_status()

        except requests.RequestException:
            logger.exception("Ollama request failed: %s", self.host)
            raise

        data = response.json()

        return LLMResponse(
            content=data["response"].strip(),
            model=self.model_name,
            provider="ollama-cloud" if self.use_cloud else "ollama",
            raw=data
        )

    def is_available(self):
        try:
            response = requests.get(f"{self.host}/api/tags", headers=self._headers(), timeout=5)
            return response.status_code == 200
        except requests.RequestException:
            return False
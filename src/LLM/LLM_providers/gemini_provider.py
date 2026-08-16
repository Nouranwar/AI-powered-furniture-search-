from google import genai
from src.config.logs import logger
from src.LLM.base_class import BaseLLMProvider, LLMResponse

class GeminiProvider(BaseLLMProvider):
    def __init__(self, model_name: str = "gemini-embedding-2", api_key: str | None = None, **kwargs):
        super().__init__(model_name=model_name, **kwargs)
        self.api_key = api_key
        self.client = genai.Client(api_key=self.api_key)

    def generate(self, prompt: str) -> LLMResponse:
        try:

            embedding_vector = self._embed_content(prompt)
            return LLMResponse(
                content="",
                model=self.model_name,
                provider="gemini",
                raw={
                    "embedding_vector": embedding_vector,
                }
            )
        except Exception as e:
            logger.error("Gemini request failed (model=%s)", self.model_name, exc_info=e)

    def is_available(self) -> bool:
        try:
            # Check if the API key is valid by making a simple request
            embedding_vector = self._embed_content("test")
            return bool(embedding_vector)
        except Exception as e:
            logger.error("Failed to check Gemini availability (model=%s)", self.model_name, exc_info=e)
            return False

    def _embed_content(self, prompt: str):
        response = self.client.models.embed_content(
            model=self.model_name,
            contents=prompt,
            config=genai.types.EmbedContentConfig(output_dimensionality=768)
        )
        return response.embeddings[0].vector
    

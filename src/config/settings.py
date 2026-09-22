from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ollama_api_key: str
    
    QDRANT_HOST:str="localhost"

    QDRANT_PORT:int=6333

    COHERE_API_KEY: str
    OLLAMA_API_KEY: str = ""
    LOCAL_URL: str = "http://localhost:11434"
    CLOUD_URL: str = "https://ollama.com"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
from pydantic_settings import BaseSettings


class Settings(BaseSettings):

    QDRANT_HOST:str="localhost"

    QDRANT_PORT:int=6333

    #COHERE_API_KEY: str

    class Config:
        env_file = ".env"


settings = Settings()
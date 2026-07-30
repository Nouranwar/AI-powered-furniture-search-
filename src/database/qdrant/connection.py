from qdrant_client import AsyncQdrantClient
import logging

logger = logging.getLogger(__name__)

class QdrantConnection:
     def __init__(self, url: str, api_key: str):
        self.url = url
        self.api_key = api_key

        logger.info(f"Connecting to Qdrant at {self.url}")
        try:
            self.client = AsyncQdrantClient(url=self.url, api_key=self.api_key)
        except Exception as e:
            logger.error(f"Failed to connect to Qdrant at {self.url}: {e}")
            raise
        logger.debug(f"Successfully connected to Qdrant at {self.url}")


     def get_client(self):
        return self.client
import logging

from qdrant_client import AsyncQdrantClient

logger = logging.getLogger(__name__)

class QdrantConnection:
     def __init__(self, host: str, port: int):
        self.host = host
        self.port = port

        logger.info(f"Connecting to Qdrant at {self.host}:{self.port}")
        try:
            self.client = AsyncQdrantClient(host=self.host, port=self.port)
        except Exception as e:
            logger.error(f"Failed to connect to Qdrant at {self.host}:{self.port}: {e}")
            raise
        logger.debug(f"Successfully connected to Qdrant at {self.host}:{self.port}")


     def get_client(self):
        return self.client

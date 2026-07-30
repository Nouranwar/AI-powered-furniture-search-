from qdrant_client import AsyncQdrantClient

class QdrantConnection:
     def __init__(self, url: str, api_key: str):
        self.url = url
        self.api_key = api_key
        self.client = AsyncQdrantClient(url=self.url, api_key=self.api_key)


     def get_client(self):
        return self.client
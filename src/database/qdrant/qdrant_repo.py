from qdrant_client.models import PointStruct

from src.database.repositories.vector_repo import VectorRepo, VectorRepository

class QdrantRepo(VectorRepo):
    def __init__(self, client, collection_name):
        self.client = client
        self.collection_name = collection_name

    async def add_vector(self, vector_id: str, vector_data: list, payload: dict):
        await self.client.upsert(
            collection_name=self.collection_name,
            points=[
                {
                    "id": vector_id,
                    "vector": vector_data,
                    "payload": payload,
                }
            ],
        )
    async def search_vectors(self, query_vector: list, top_k: int):
        search_result = await self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k,
        )
        return search_result

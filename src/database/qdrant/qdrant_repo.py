from qdrant_client.models import PointStruct

from src.database.repositories.vector_repo import VectorRepo
from qdrant_client.models import PointIdsList

class QdrantRepo(VectorRepo):
    def __init__(self, client, collection_name):
        self.client = client
        self.collection_name = collection_name

    async def add_vector(self, vector_id: str, vector_data: list, payload: dict):
        point = PointStruct(
                id=vector_id,
                vector=vector_data,
                payload=payload
            )

        await self.client.upsert(
        collection_name=self.collection_name,
        points=[point]
    )
        
    async def search_vectors(self, query_vector: list, top_k: int):
        search_result = await self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
        )
        return search_result.points

    async def delete_vector(self, vector_id: str):
        await self.client.delete(
            collection_name=self.collection_name,
            points_selector=PointIdsList(
            points=[vector_id]
        )
        )


    async def retrieve_vector(self, vector_id: str):
        point = await self.client.retrieve(
            collection_name=self.collection_name,
            ids=[vector_id]
        )
        if not point:
            return None

        return point[0]

    async def update_vector(self, vector_id: str, vector_data: list, payload: dict):
        point = PointStruct(
            id=vector_id,
            vector=vector_data,
            payload=payload
        )

        await self.client.upsert(
            collection_name=self.collection_name,
            points=[point]
        )

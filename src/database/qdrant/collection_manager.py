from qdrant_client.models import CollectionInfo, Distance, VectorParams 

class CollectionManager:
    def __init__(self, client):
        self.client = client

    async def create_collection(self, collection_name: str, vector_size: int):
         exists = await self.client.collection_exists(
            name=collection_name
        )

         if exists:
            return
    
         await self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    async def delete_collection(self, collection_name: str):
        await self.client.delete_collection(collection_name=collection_name)
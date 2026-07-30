from qdrant_client.models import CollectionInfo, Distance, VectorParams 

class CollectionManager:
    def __init__(self, client):
        self.client = client

    async def create_collection(self, collection_name: str, vector_size: int):
         exists = await self.client.collection_exists(
            collection_name=collection_name
        )

         if exists:
            return
    
         await self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    async def delete_collection(self, collection_name: str):
        await self.client.delete_collection(collection_name=collection_name)

    async def get_collection_info(self, collection_name: str) -> CollectionInfo:
        collection_info = await self.client.get_collection(collection_name=collection_name)
        return collection_info

    async def list_collections(self) -> list:   
        collections = await self.client.get_collections()
        return collections.collections

    async def collection_exists(self, collection_name: str) -> bool:    
        exists = await self.client.collection_exists(collection_name=collection_name)
        return exists

    
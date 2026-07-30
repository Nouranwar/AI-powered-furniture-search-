from qdrant_client.models import CollectionInfo, Distance, VectorParams 
import logging

logger = logging.getLogger(__name__)


class CollectionManager:
    def __init__(self, client):
        self.client = client

    async def create_collection(self, collection_name: str, vector_size: int):
        logger.info("Checking if collection '%s' exists", collection_name)
        try:
            exists = await self.client.collection_exists(
                collection_name=collection_name
            )
        except Exception:
            logger.exception("Failed to check existence of collection '%s'", collection_name)
            raise

        if exists:
            logger.info("Collection '%s' already exists", collection_name)
            return
    
        logger.info("Creating collection '%s' with vector size %d", collection_name, vector_size)
        try:
            await self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
        except Exception:
            logger.exception("Failed to create collection '%s'", collection_name)
            raise
        logger.info("Collection '%s' created successfully", collection_name)    

         

    async def delete_collection(self, collection_name: str):
        logger.info("Deleting collection '%s'", collection_name)
        try:
            await self.client.delete_collection(collection_name=collection_name)
        except Exception:
            logger.exception("Failed to delete collection '%s'", collection_name)
            raise
        logger.info("Collection '%s' deleted successfully", collection_name)



    async def get_collection_info(self, collection_name: str) -> CollectionInfo:
        logger.info("Retrieving info for collection '%s'", collection_name)
        try:
             collection_info = await self.client.get_collection(collection_name=collection_name)
        except Exception:
            logger.exception("Failed to retrieve info for collection '%s'", collection_name)
            raise
        logger.info("Retrieved info for collection '%s': %s", collection_name, collection_info)
        return collection_info

    

    async def list_collections(self) -> list:  
        logger.info("Listing all collections")
        try:
            collections = await self.client.get_collections()
        except Exception:
            logger.exception("Failed to list collections")
            raise
        logger.info("Retrieved collections: %s", collections.collections)
        return collections.collections

    

    async def collection_exists(self, collection_name: str) -> bool:
        logger.info("Checking if collection '%s' exists", collection_name)
        try:
            exists = await self.client.collection_exists(collection_name=collection_name)
        except Exception:
            logger.exception("Failed to check existence of collection '%s'", collection_name)
            raise
        logger.info("Collection '%s' exists: %s", collection_name, exists)
        return exists

    
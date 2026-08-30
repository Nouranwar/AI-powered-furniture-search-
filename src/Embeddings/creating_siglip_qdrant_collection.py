import asyncio

from src.database.qdrant.collection_manager import CollectionManager
from src.database.qdrant.connection import QdrantConnection



connection = QdrantConnection(
    host="localhost",
    port=6333
)

client = connection.get_client()

collection_manager = CollectionManager(client)

async def main():
    await collection_manager.create_collection(
        collection_name="SIGLIP embeddings",
        vector_size=768
    )


if __name__ == "__main__":
    asyncio.run(main())
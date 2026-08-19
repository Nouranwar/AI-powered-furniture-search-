from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
from src.database.qdrant.connection import QdrantConnection
from src.models.siglip import SigLIPEmbedder
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
import asyncio
from src.database.qdrant.qdrant_repo import QdrantRepo

COLLECTION_NAME = "SIGLIP embeddings"
crud = furnitureCRUD()

# Connect to SQLite 
crud = furnitureCRUD()
furniture_items = crud.get_all_furniture()

#Connect to Qdrant 
connection = QdrantConnection(host="localhost", port=6333)
repo = QdrantRepo(client=connection.get_client(), collection_name=COLLECTION_NAME)
#the embedder
embedder = SigLIPEmbedder()

async def add_siglip_text_embeddings():
    

    for item in furniture_items:
        text_to_embed = f"{item.name} {item.category} {item.style} {item.material}"
        vector = embedder.get_text_embedding(text_to_embed)

        await repo.add_vector(
            vector_id=str(item.id),
            vector_data=vector,
            payload={
                "name": item.name,
                "category": item.category,
                "style": item.style,
                "material": item.material,
                "price": item.price,
            },
        )

    print(f"Inserted {len(furniture_items)} items into '{COLLECTION_NAME}'.")

asyncio.run(add_siglip_text_embeddings())
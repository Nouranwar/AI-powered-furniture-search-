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
    skipped =0
    inserted =0
    

    for item in furniture_items:
        vector_id = str(item.id)
        existing_vector = await repo.retrieve_vector(vector_id)

        if existing_vector is not None:
            skipped+=1
            continue
        else:
            text_to_embed = f"{item.name} {item.category} {item.style} {item.material}"
            vector = embedder.get_text_embedding(text_to_embed)
            inserted+=1


            await repo.add_vector(
                vector_id=str(item.id),
                vector_data=vector,
                payload={
                    "id":item.id,
                    "name": item.name,
                    "category": item.category,
                    "style": item.style,
                    "material": item.material,
                    "price": item.price,
                    "width":item.width,
                    "height":item.height,
                    "depth":item.depth
                },
            )

    print(f"Inserted {inserted} items into '{COLLECTION_NAME}'. Skipped items is {skipped}")

asyncio.run(add_siglip_text_embeddings())
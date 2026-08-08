from email.mime import image
import sys
import asyncio
import logging
from pathlib import Path
import traceback
from typing import Optional
import torch
 
from PIL import Image
 
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
 
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
from src.models.siglip import SigLIPEmbedder
from src.database.qdrant.connection import QdrantConnection
from src.database.qdrant.collection_manager import CollectionManager
from src.database.qdrant.qdrant_repo import QdrantRepo
from src.config.settings import settings
 
logger = logging.getLogger(__name__)
  
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
 
IMAGES_BASE_DIR = PROJECT_ROOT / "data" / "raw" / "furniture data" / "database_images"
COLLECTION_NAME = "furniture-test"
SIGLIP_VECTOR_SIZE = 768  
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
 
 
def resolve_image_path(product_image: str) -> Optional[Path]:

    candidates = [
        IMAGES_BASE_DIR / product_image,
        PROJECT_ROOT / product_image,
        IMAGES_BASE_DIR / Path(product_image).name,
    ]

    print("\nSearching image:", product_image)

    for path in candidates:
        print("Checking:", path)

        if path.exists():
            print("FOUND:", path)
            return path

    print("NOT FOUND")
    return None
 
 
async def run():
    crud = furnitureCRUD()
    rows = crud.get_unprocessed_furniture()
    print(f"Loaded {len(rows)} furniture rows from SQLite")
 
    if not rows:
        print("No rows found in furniture.db — nothing to index.")
        return
 
    siglip = SigLIPEmbedder(device=DEVICE)
    siglip.load_model()
 
    conn = QdrantConnection(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
    client = conn.get_client()
 
    collection_manager = CollectionManager(client)
    await collection_manager.create_collection(COLLECTION_NAME, SIGLIP_VECTOR_SIZE)
 
    repo = QdrantRepo(client, COLLECTION_NAME)
 
    indexed, skipped = 0, 0
 
    for item in rows:
        image_path = resolve_image_path(item.product_image)
        if image_path is None:
            logger.warning(f"Image not found for id={item.id}: {item.product_image}")
            skipped += 1
            continue
 
        try:
            image = Image.open(image_path).convert("RGB")
            print("Generating embedding...")
            embedding = siglip.get_image_embedding(image)
            print("Embedding generated:", embedding.shape)
        except Exception as e:
            import traceback

            print("\n========== EMBEDDING ERROR ==========")
            print(f"ID: {item.id}")
            print(f"IMAGE: {image_path}")
            print(e)
            traceback.print_exc()
            print("=====================================\n")

            skipped += 1
            continue
 
        payload = {
            "furniture_id": item.id,
            "name": item.name,
            "category": item.category,
            "width": item.width,
            "height": item.height,
            "depth": item.depth,
            "material": item.material,
            "price": item.price,
            "style": item.style,
            "product_image": item.product_image,
        }
 
        await repo.add_vector(
            vector_id=str(item.id),
            vector_data=embedding.tolist(),
            payload=payload,
        )
        crud.update_processed_status(item.id, True)
        indexed += 1
        print(f"[{indexed}/{len(rows)}] indexed '{item.name}' (id={item.id})")
 
    print(f"\nDone. Indexed: {indexed}, skipped: {skipped}")
    info = await collection_manager.get_collection_info(COLLECTION_NAME)
    print(f"Qdrant collection '{COLLECTION_NAME}' now has {info.points_count} points.")

    return {
        "total_rows": len(rows),
        "indexed": indexed,
        "skipped": skipped,
        "collection_points": info.points_count,
    }

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run())
 
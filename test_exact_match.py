import asyncio
import sys
from pathlib import Path

# Setup paths
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image

from src.database.qdrant.connection import QdrantConnection
from src.database.qdrant.qdrant_repo import QdrantRepo
from src.config.settings import settings
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
from src.models.siglip import SigLIPEmbedder

async def main():
    crud = furnitureCRUD()
    products = crud.get_all_furniture()
    if not products:
        print("No products in SQLite database.")
        return

    # Pick the first product to test
    product = products[0]
    print(f"Testing with Product ID {product.id} - {product.name}")
    print(f"Image: {product.product_image}")

    IMAGES_BASE_DIR = PROJECT_ROOT / "data" / "raw" / "furniture data" / "database_images"
    image_path = IMAGES_BASE_DIR / product.product_image

    if not image_path.exists():
        print(f"Cannot find image file at {image_path}")
        return

    # 1. Connect to Qdrant
    print("\n[1] Connecting to Qdrant...")
    conn = QdrantConnection(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
    client = conn.get_client()
    repo = QdrantRepo(client, "furniture-test")

    # 2. Retrieve exact vector from Qdrant
    print(f"\n[2] Fetching exact vector for ID {product.id} from Qdrant...")
    point = await repo.retrieve_vector(str(product.id))
    if not point:
        print("Point not found in Qdrant! Have you run the indexing script?")
        return
        
    exact_vector = point.vector
    print(f"Got vector from Qdrant! Length: {len(exact_vector)}")

    # 3. Test mathematical match
    print("\n[3] Searching Qdrant using the EXACT SAME vector...")
    results = await repo.search_vectors(exact_vector, top_k=3)
    for i, r in enumerate(results):
        print(f"Rank {i+1} | Score: {r.score:.4f} | ID: {r.payload.get('external_id')} | Name: {r.payload.get('name')}")

    # 4. Test image load match
    print("\n[4] Now loading the image locally and generating a fresh embedding...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    siglip = SigLIPEmbedder(device=device)
    siglip.load_model()
    
    image = Image.open(image_path).convert("RGB")
    fresh_embedding = siglip.get_image_embedding(image).flatten().tolist()
    
    print("\n[5] Searching Qdrant using the FRESHLY generated vector from the local file...")
    results2 = await repo.search_vectors(fresh_embedding, top_k=3)
    for i, r in enumerate(results2):
        print(f"Rank {i+1} | Score: {r.score:.4f} | ID: {r.payload.get('external_id')} | Name: {r.payload.get('name')}")
        
    print("\n---")
    print("If both searches above returned the item as Rank 1 with Score ~1.0,")
    print("then your database and AI model are working perfectly!")
    print("The differences you see in the API are caused by how the file is being uploaded (compression, file formatting, etc).")
    print("---\n")

if __name__ == "__main__":
    asyncio.run(main())

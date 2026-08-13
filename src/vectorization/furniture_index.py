import logging
from pathlib import Path

import torch
from PIL import Image

from ..config.api_config import BASE_DIR
from ..config.api_config import IMAGES_DIR as IMAGES_BASE_DIR
from ..config.settings import settings
from ..database.qdrant.collection_manager import CollectionManager
from ..database.qdrant.connection import QdrantConnection
from ..database.qdrant.qdrant_repo import QdrantRepo
from ..models.siglip import SigLIPEmbedder
from ..SqliteDatabase.sqliteDatabase import furnitureCRUD

logger = logging.getLogger(__name__)

COLLECTION_NAME = "furniture-vector-db"
SIGLIP_VECTOR_SIZE = 768
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def resolve_image_path(product_image: str) -> Path | None:

    candidates = [
        IMAGES_BASE_DIR / product_image,
        BASE_DIR / product_image,
        IMAGES_BASE_DIR / Path(product_image).name,
    ]

    logger.info("Searching image: %s", product_image)

    for path in candidates:
        logger.info("Checking: %s", path)

        if path.exists():
            logger.info("FOUND: %s", path)
            return path

    logger.warning("Image NOT FOUND: %s", product_image)
    return None


async def run():
    crud = furnitureCRUD()
    rows = crud.get_unprocessed_furniture()
    logger.info("Loaded %d furniture rows from SQLite", len(rows))

    if not rows:
        logger.info("No rows found in furniture.db — nothing to index.")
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
            logger.info("Generating embedding...")
            embedding = siglip.get_image_embedding(image)
            logger.info("Embedding generated: %s", embedding.shape)
        except Exception:
            logger.exception("Embedding generation failed")

            skipped += 1
            continue

        payload = {"furniture_id": item.id,}

        await repo.add_vector(
            vector_id=str(item.id),
            vector_data=embedding.tolist(),
            payload=payload,
        )
        crud.update_processed_status(item.id, True)
        indexed += 1
        logger.info(
            "[%d/%d] indexed '%s' (id=%s)",
            indexed,
            len(rows),
            item.name,
            item.id,
        )

    logger.info("Done. Indexed: %d, skipped: %d", indexed, skipped)
    info = await collection_manager.get_collection_info(COLLECTION_NAME)
    logger.info(
        "Qdrant collection '%s' now has %d points.",
        COLLECTION_NAME,
        info.points_count,
    )

    return {
        "total_rows": len(rows),
        "indexed": indexed,
        "skipped": skipped,
        "collection_points": info.points_count,
    }


# if __name__ == "__main__":
#     logging.basicConfig(level=logging.INFO)
#     asyncio.run(run())
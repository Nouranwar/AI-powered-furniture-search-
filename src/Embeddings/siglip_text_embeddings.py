import argparse
import asyncio

from src.SqliteDatabase.sqliteDatabase import furnitureCRUD
from src.database.qdrant.connection import QdrantConnection
from src.database.qdrant.qdrant_repo import QdrantRepo
from src.models.siglip import SigLIPEmbedder

COLLECTION_NAME = "SIGLIP embeddings"


def build_caption(item) -> str:
    """
    Build a natural-language caption instead of a raw field concatenation.

    SigLIP's text tower is trained on real image captions ("a photo of a
    ... "), not keyword soup. A string like "Nova Sofa Living-Room Modern
    Wood" sits in a region of embedding space the model never learned to
    align well with images, which is the main reason retrieval quality
    was poor. A templated sentence closes most of that gap.

    Tune this template against your eval set -- try a couple of phrasings
    and keep whichever scores best on Precision@K / Recall@K.
    """
    style = item.style.lower() if item.style else ""
    material = item.normalized_material.lower() if item.normalized_material else ""
    category = item.category.lower() if item.category else "furniture piece"

    parts = ["a photo of a"]
    if style:
        parts.append(style)
    if material:
        parts.append(material)
    parts.append(category)

    caption = " ".join(parts)

    if item.name:
        caption += f", {item.name}"

    return caption


async def add_siglip_text_embeddings(force: bool = False):
    crud = furnitureCRUD()
    furniture_items = crud.get_all_furniture()

    connection = QdrantConnection(host="localhost", port=6333)
    repo = QdrantRepo(client=connection.get_client(), collection_name=COLLECTION_NAME)
    embedder = SigLIPEmbedder()

    skipped = 0
    inserted = 0
    updated = 0

    for item in furniture_items:
        vector_id = str(item.id)
        existing_vector = await repo.retrieve_vector(vector_id)

        if existing_vector is not None and not force:
            skipped += 1
            continue

        text_to_embed = build_caption(item)
        vector = embedder.get_text_embedding(text_to_embed)

        await repo.add_vector(
            vector_id=vector_id,
            vector_data=vector,
            payload={
                "id": item.id,
                "name": item.name,
                "category": item.category,
                "style": item.style,
                "material": item.material,
                "normalized_material" : item.normalized_material,
                "normalized_category" : item.normalized_category,
                "price": item.price,
                "width": item.width,
                "height": item.height,
                "depth": item.depth,
            },
        )

        if existing_vector is not None:
            updated += 1
        else:
            inserted += 1

    print(
        f"Inserted {inserted}, updated {updated}, skipped {skipped} items "
        f"in '{COLLECTION_NAME}'."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embed and overwrite items that already have a vector "
             "(needed once when changing the caption template, since old "
             "vectors were built from the previous field-concatenation text).",
    )
    args = parser.parse_args()

    asyncio.run(add_siglip_text_embeddings(force=args.force))
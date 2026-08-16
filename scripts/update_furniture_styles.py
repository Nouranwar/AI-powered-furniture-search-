import sys
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from transformers import pipeline

# Add project root to path so we can import from src
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.config.logs import logger
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD

# Image paths
IMAGE_DIR = BASE_DIR / "data" / "raw" / "furniture data" / "database_images"

# Standard furniture style labels for zero-shot classification
STYLES = [
    "Modern",
    "Classic",
    "Industrial",
    "Scandinavian",
    "Bohemian",
    "Minimalist",
    "Rustic",
    "Vintage",
]


def main():
    logger.info("Loading ViT image classifier model...")
    classifier = pipeline(
        "zero-shot-image-classification",
        model="google/siglip-so400m-patch14-384",
        device=0,  # 0 indicates the first CUDA GPU
    )
    logger.info("Model loaded.\n")

    logger.info("Connecting to database using furnitureCRUD...")
    crud = furnitureCRUD()

    rows = crud.get_all_furniture()
    logger.info(f"Found {len(rows)} furniture records in SQLite database.\n")

    # Filter out missing images first
    valid_rows = []
    missing_images = 0
    for item in rows:
        if (IMAGE_DIR / item.product_image).exists():
            valid_rows.append(item)
        else:
            missing_images += 1
            
    if missing_images > 0:
        logger.warning(f"Found {missing_images} missing image files. They will be skipped.")

    # Standard PyTorch Dataset for loading images
    # This is the canonical way to feed data to models in PyTorch/HuggingFace!
    class FurnitureImageDataset(Dataset):
        def __init__(self, rows, image_dir):
            self.rows = rows
            self.image_dir = image_dir

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx):
            item = self.rows[idx]
            image_path = self.image_dir / item.product_image
            # The pipeline automatically handles the rest (resizing, converting to tensors)
            return Image.open(image_path).convert("RGB")

    # Instantiate our PyTorch dataset
    dataset = FurnitureImageDataset(valid_rows, IMAGE_DIR)

    candidate_labels = [f"a photo of a room featuring {style} furniture" for style in STYLES]


    logger.info("Processing images in batches to maximize GPU efficiency...")
    updated_count = 0

    # The pipeline handles batching automatically when passed a PyTorch Dataset
    for idx, (item, results) in enumerate(zip(valid_rows, classifier(dataset, candidate_labels=candidate_labels, batch_size=64)), 1):
        try:
            best = results[0]
            # Find the exact style name by matching the prompt index to the STYLES array
            idx = candidate_labels.index(best["label"])
            new_style = STYLES[idx]
            confidence = best["score"]

            crud.update_furniture(item.id, style=new_style)
            updated_count += 1

            if idx <= 10 or idx % 50 == 0 or idx == len(valid_rows):
                logger.info(
                    f"[{idx}/{len(valid_rows)}] ID {item.id:4d} | "
                    f"Old: '{item.style}' -> New: '{new_style}' ({confidence:.1%})"
                )
        except Exception as e:
            logger.error(f"Error processing ID {item.id}: {e}")

    logger.info("\n" + "=" * 50)
    logger.info("Pipeline Completed!")
    logger.info(f"Successfully Updated Rows: {updated_count}")
    logger.info(f"Missing Image Files:      {missing_images}")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()

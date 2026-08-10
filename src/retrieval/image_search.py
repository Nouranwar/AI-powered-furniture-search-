import logging
from pathlib import Path

import PIL
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

logger = logging.getLogger()

def get_image_paths_from_dataframe(df, image_col="image_path"):
    return df[image_col].tolist()


def embed_image_paths(model, image_paths):
    embeddings_list = []
    valid_image_paths = []

    logger.info("Extracting database embeddings for search...")
    for img_path in tqdm(image_paths):
        try:
            img = Image.open(img_path).convert("RGB")
            vector = model.get_image_embedding(img)
            if not isinstance(vector, torch.Tensor):
                vector = torch.tensor(vector)

            vector = vector.view(-1).to(model.device).float()
            embeddings_list.append(vector)
            valid_image_paths.append(img_path)
        except (OSError, PIL.UnidentifiedImageError, RuntimeError) as exc:
            logger.error("Error processing image %s: %s", img_path, exc)

    if not embeddings_list:
        raise ValueError("No valid image embeddings were generated from the input dataframe.")

    database_embeddings = torch.stack(embeddings_list)
    database_embeddings = F.normalize(database_embeddings, p=2, dim=1)
    return database_embeddings, valid_image_paths


def build_database_embeddings(model, df, image_col="image_path"):
    image_paths = get_image_paths_from_dataframe(df, image_col=image_col)
    return embed_image_paths(model, image_paths)


def search_and_display(query_image_names, model, db_embeddings, db_paths, images_dir, top_k=5):
    """
    Takes a list of query image names, searches the database, and plots the results simply.
    Creates exactly 1 window containing all queries for this model.
    """
    num_queries = len(query_image_names)
    
    # Create a simple grid: num_queries rows, top_k + 1 columns
    fig, axes = plt.subplots(num_queries, top_k + 1, figsize=(18, 4 * num_queries))
    
    # Ensure axes is always treated as a 2D list/array, even if there's only 1 query
    if num_queries == 1:
        axes = [axes]

    model_name = getattr(model, "model_name", model.__class__.__name__)
    fig.suptitle(f"Image Similarity Search (using {model_name})", fontweight='bold', fontsize=20)

    for row, query_name in enumerate(query_image_names):
        try:
            query_path = Path(images_dir) / query_name

            if not query_path.exists():
                logger.info("Skipping query image  not found")
                continue

            query_img = Image.open(query_path).convert("RGB")

            # 1. Embed the query image
            with torch.no_grad():
                logging.info("Extracting embedding for query image")
                query_emb = model.get_image_embedding(query_img)
                
            if isinstance(query_emb, torch.Tensor):
                query_emb = query_emb.view(-1).to(model.device).float()
            else:
                query_emb = torch.tensor(query_emb).view(-1).to(model.device).float()
                
            query_emb = F.normalize(query_emb, p=2, dim=0)
        except (OSError, PIL.UnidentifiedImageError, RuntimeError):
            logger.error("error processing query image ")
        
            # 2. Compare it to the database
            logging.info("Calculating similarities between query and database embeddings")
            try:
                similarities = torch.matmul(db_embeddings, query_emb)

                # 3. Get the top matches
                top_indices = torch.argsort(similarities, descending=True)[:top_k]

                # 4. Show the Query Image in the first slot of this row
                ax_query = axes[row][0]
                ax_query.imshow(query_img)
                ax_query.set_title("QUERY IMAGE", color='blue', fontweight='bold')
                ax_query.axis('off')
            except (RuntimeError, ValueError):
                logger.error("Error during similarity search")
        # 5. Show the Retrieved Images in the remaining slots of this row
        for i, idx in enumerate(top_indices):
            result_img = Image.open(db_paths[idx])
            score = similarities[idx].item()

            ax_res = axes[row][i+1]
            ax_res.imshow(result_img)
            ax_res.set_title(f"Rank {i+1}\nSimilarity: {score:.3f}")
            ax_res.axis('off')

    plt.tight_layout()
    plt.show()

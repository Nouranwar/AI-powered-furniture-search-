import os

import torch
import torch.nn.functional as F  # For cosine similarity
from embedding_extractor import BaseEmbeddingExtractor

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def list_image_paths(folder: str) -> list[str]:
    """Return all image file paths inside a folder."""
    return [
        os.path.join(folder, name)
        for name in sorted(os.listdir(folder))
        if name.lower().endswith(IMAGE_EXTENSIONS) # Filters only image files.
    ]


def build_index(
    extractor: BaseEmbeddingExtractor, folder: str
) -> dict[str, torch.Tensor]:
    """
    Compute an embedding for every image in `folder`.

    Returns:
        A dict mapping image_path -> embedding tensor.
    """
    index: dict[str, torch.Tensor] = {}
    for path in list_image_paths(folder):
        index[path] = extractor.get_embedding(path) # Compute embedding for each image and store in index.
    return index


def find_similar(
    extractor: BaseEmbeddingExtractor,
    query_image_path: str,
    index: dict[str, torch.Tensor],
    top_k: int,
) -> list[tuple[str, float]]:
    """
    Find the top_k most similar images to the query image using cosine similarity.

    Returns:
        A list of (image_path, similarity_score) tuples, sorted from most
        to least similar. Similarity is in [-1, 1], where 1 means identical
        direction (most similar).
    """
    query_embedding = extractor.get_embedding(query_image_path)

    scores: list[tuple[str, float]] = []
    for path, embedding in index.items():
        similarity = F.cosine_similarity(
            query_embedding.unsqueeze(0), embedding.unsqueeze(0) # unsqueeze for batch dimension
       
        ).item()
        scores.append((path, similarity))

    scores.sort(key=lambda item: item[1], reverse=True)# Sort by similarity score in descending order.
    return scores[:top_k]
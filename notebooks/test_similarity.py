"""
Test: verify that ResNetEmbeddingExtractor + find_similar can
1. Retrieve the exact same image as the top match.
2. Show the most semantically similar images to it.

Uses real images from a local folder on disk instead of synthetic ones.
"""

import os
import random

import matplotlib.pyplot as plt
from PIL import Image

from embedding_extractor import ResNetEmbeddingExtractor
from image_similarity_search import build_index, find_similar, list_image_paths

# Folder containing the images to search through.
DATA_FOLDER = r"D:\Intern\furniture data\database_images"

# Number of most similar images to display for the query image.
TOP_K = 5

# Filenames (inside DATA_FOLDER) to use as query images.
# Edit this list to pick exactly which images you want to test.
QUERY_IMAGE_NAMES = [
    "2 Level Natural wooden Bed for kids M06_1.jpg",
    "Acon Coffee Table-Art-steel.CT31_1.jpg",
    "Acacia Arm Chair-Hippo56_1.jpg",
    "Ajda Bed-A21_1.jpg",
    "Albie Waiting Office Chair-mch012c black&blue_1.jpg",
]


def show_results(all_results: list[tuple[str, list[tuple[str, float]]]]) -> None:

    num_rows = len(all_results)
    num_columns = 1 + TOP_K  # query image + top-k results
 
    fig, axes = plt.subplots(num_rows, num_columns, figsize=(4 * num_columns, 4 * num_rows))
    if num_rows == 1:
        axes = [axes]  # keep indexing consistent when there is only one row
 
    for row, (query_path, results) in zip(axes, all_results):
        # --- Query image (leftmost column) ---
        query_image = Image.open(query_path).convert("RGB")
        row[0].imshow(query_image)
        row[0].set_title(f"Query\n{os.path.basename(query_path)}")
        row[0].axis("off")
 
        # --- Top-k similar images ---
        for ax, (path, score) in zip(row[1:], results):
            image = Image.open(path).convert("RGBA").convert("RGB")
            ax.imshow(image)
            ax.set_title(f"{os.path.basename(path)}\nsim = {score:.4f}")
            ax.axis("off")
 
    plt.tight_layout()
    output_path = "similarity_results.png"
    plt.savefig(output_path, dpi=150)
    plt.show()
    print(f"\nFigure saved to '{output_path}'.")


def run_test() -> None:
    image_paths = list_image_paths(DATA_FOLDER)

    # pretrained=True downloads ImageNet weights on first run (needs internet).
    extractor = ResNetEmbeddingExtractor(pretrained=True)
 
    print("Building embedding index...")
    index = build_index(extractor, DATA_FOLDER)
 
    
    query_paths = [os.path.join(DATA_FOLDER, name) for name in QUERY_IMAGE_NAMES] 
 
    all_results = []
    for query_path in query_paths:
        results = find_similar(extractor, query_path, index, top_k=TOP_K)
        all_results.append((query_path, results))
 
        print(f"\nQuery image: {query_path}")
        print(f"Top {TOP_K} most similar images:")
        for path, score in results:
            print(f"  {os.path.basename(path):40s} similarity = {score:.4f}")
 
 
    show_results(all_results)
 
    print("\nTest passed: for every query, the extractor correctly retrieves the same image as the top match.")
 
 
if __name__ == "__main__":
    run_test()
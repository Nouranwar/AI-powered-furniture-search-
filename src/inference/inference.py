"""
inference.py
------------
Entry point for running the full AI-powered furniture search pipeline.
Rewritten to use extremely simple, beginner-friendly comments.
"""

import sys
from pathlib import Path

# Make sure we can import from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# ── 1. Data ──────────────────────────────────────────────────────────────────
from src.preprocessing.data_loader import df_with_images, IMAGES_DIR, device

# ── 2. Models ────────────────────────────────────────────────────────────────
from src.models.embedders import CLIPEmbedder, SigLIPEmbedder, ResNetEmbedder

# ── 3. Retrieval utilities ───────────────────────────────────────────────────
from src.retrieval.evaluation import evaluate_recall_at_k
from src.retrieval.image_search import build_database_embeddings, search_and_display


# =============================================================================
# Load models 
# =============================================================================

clip_model = CLIPEmbedder(device=device)
clip_model.load_model()

siglip_model = SigLIPEmbedder(device=device)
siglip_model.load_model()

resnet_model = ResNetEmbedder(device=device)
resnet_model.load_model()


# =============================================================================
# Recall@K Evaluation
# =============================================================================

print("\n" + "="*55)
print("         Recall@K Evaluation")
print("="*55)

print("\n--- ResNet ---")
resnet_recalls = evaluate_recall_at_k(
    model=resnet_model, 
    df=df_with_images
)

print("\n--- SigLIP ---")
siglip_recalls = evaluate_recall_at_k(
    model=siglip_model, 
    df=df_with_images
)

print("\n--- CLIP ---")
clip_recalls = evaluate_recall_at_k(
    model=clip_model, 
    df=df_with_images
)

print("\n" + "="*55)
print(f"{'K':<10} {'ResNet':>12} {'SigLIP':>12} {'CLIP':>12}")
print("-"*55)
for k in [1, 5, 10]:
    print(f"Recall@{k:<3} {resnet_recalls[k]:>11.2f}% {siglip_recalls[k]:>11.2f}% {clip_recalls[k]:>11.2f}%")
print("="*55)


# =============================================================================
# Image Search
# =============================================================================
# Edit this list to your query images
QUERY_IMAGE_NAMES = [
    "2 Level Natural wooden Bed for kids M06_1.jpg",
    "Acon Coffee Table-Art-steel.CT31_1.jpg",
    "Acacia Arm Chair-Hippo56_1.jpg",
]

# --- 1. ResNet ---
print("\n" + "="*45)
print("         Image Similarity Search (using ResNet)")
print("="*45)
resnet_db_embs, resnet_db_paths = build_database_embeddings(model=resnet_model, df=df_with_images)
search_and_display(
    query_image_names=QUERY_IMAGE_NAMES,
    model=resnet_model,
    db_embeddings=resnet_db_embs,
    db_paths=resnet_db_paths,
    images_dir=IMAGES_DIR,
    top_k=5,
)

# --- 2. SigLIP ---
print("\n" + "="*45)
print("         Image Similarity Search (using SigLIP)")
print("="*45)
siglip_db_embs, siglip_db_paths = build_database_embeddings(model=siglip_model, df=df_with_images)
search_and_display(
    query_image_names=QUERY_IMAGE_NAMES,
    model=siglip_model,
    db_embeddings=siglip_db_embs,
    db_paths=siglip_db_paths,
    images_dir=IMAGES_DIR,
    top_k=5,
)

# --- 3. CLIP ---
print("\n" + "="*45)
print("         Image Similarity Search (using CLIP)")
print("="*45)
clip_db_embs, clip_db_paths = build_database_embeddings(model=clip_model, df=df_with_images)
search_and_display(
    query_image_names=QUERY_IMAGE_NAMES,
    model=clip_model,
    db_embeddings=clip_db_embs,
    db_paths=clip_db_paths,
    images_dir=IMAGES_DIR,
    top_k=5,
)

import logging
import os

import PIL
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

logger = logging.getLogger()

curr_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(curr_dir)
main_dir = os.path.dirname(src_dir)


log_file = os.path.join(main_dir, "logs", "log.log")
logging.basicConfig(level=logging.INFO , format='%(asctime)s - %(levelname)s - %(message)s')
handler = logging.FileHandler(log_file)
logger.addHandler(handler)

def evaluate_recall_at_k(model, df, image_col="image_path", label_col="category", k_vals=[1, 5, 10]):
    """
    Evaluates how good the AI model is at finding similar images by calculating Recall@K.
    """
    logger.info("Extracting embeddings for  images")
    embeddings_list = []
    labels = df[label_col].tolist()

    # 1. Convert every image in our database into a vector
    for img_path in tqdm(df[image_col]):
        try:
            img = Image.open(img_path).convert("RGB")
            
            with torch.no_grad():
                vector = model.get_image_embedding(img)
                
            # Ensure it is a 1D PyTorch tensor on the GPU
            if isinstance(vector, torch.Tensor):
                vector = vector.view(-1).to(model.device).float()
            else:
                vector = torch.tensor(vector).view(-1).to(model.device).float()
        except (OSError, PIL.UnidentifiedImageError, RuntimeError) as e:
            logger.error(f"Error processing image {img_path}: {e}")
            continue
        embeddings_list.append(vector)
    
    # Convert our list of vectors into a single PyTorch matrix (Tensor)
    all_embeddings = torch.stack(embeddings_list)

    # 2. Compute Similarities
    # We normalize the vectors first so that a simple dot-product gives us the cosine similarity
    logging.info("Normalizing embeddings and calculating similarity matrix")
    all_embeddings = F.normalize(all_embeddings, p=2, dim=1)
    
    # Multiply the matrix by itself to get the similarity between EVERY image and EVERY other image
    sim_matrix = torch.matmul(all_embeddings, all_embeddings.T)

    # 3. Calculate Recall@K
    n_samples = len(labels)
    recalls = {k: 0 for k in k_vals}

    for i in range(n_samples):
        # Sort the similarities for the i-th image to find the closest matches.
        # We start at index 1 (instead of 0) to skip the image itself.
        try:
            top_indices = torch.argsort(sim_matrix[i], descending=True)[1:max(k_vals)+1]

            true_label = labels[i]
            retrieved_labels = [labels[idx.item()] for idx in top_indices]

            # Check if the correct category was found in the top K results
            for k in k_vals:
                if true_label in retrieved_labels[:k]:
                    recalls[k] += 1
        except (RuntimeError, IndexError):
            logger.error(f"Error calculating recall for {i} image")
            continue
    # Print the final results
    print("\n--- Final Results ---")
    for k in k_vals:
        recalls[k] = (recalls[k] / n_samples) * 100
        print(f"Recall@{k}: {recalls[k]:.2f}%")

    return recalls

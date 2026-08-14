import logging
import os

import numpy as np
import torch
from PIL import Image
from transformers import (
    CLIPModel,
    CLIPProcessor,
)

from .embedders import ImageEmbeddingModel

logger = logging.getLogger()

curr_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(curr_dir)
main_dir = os.path.dirname(src_dir)


log_file = os.path.join(main_dir, "logs", "log.log")
logger.basicConfig(level=logging.INFO , format='%(asctime)s - %(levelname)s - %(message)s')
handler = logging.FileHandler(log_file)
logger.addHandler(handler)


class CLIPEmbedder(ImageEmbeddingModel):
    def __init__(self, device: str = "cpu"):
        super().__init__("openai/clip-vit-base-patch32", device)

    def load_model(self):
        try:
            self.processor = CLIPProcessor.from_pretrained(self.model_name)  # nosec B615
            self.model = CLIPModel.from_pretrained(self.model_name).to(self.device)  # nosec B615
            self.model.eval()
            logger.info("CLIP loaded successfully!")
        except OSError as e:
            logger.error(f"Error loading CLIP model: {e}")
   
    def get_image_embedding(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        logging.info("Processing image for embedding extraction.") 
        with torch.no_grad():
            vision_outputs = self.model.vision_model(pixel_values=inputs["pixel_values"])
            pooled = vision_outputs.pooler_output
            image_features = self.model.visual_projection(pooled)

        return image_features.cpu().numpy().flatten()


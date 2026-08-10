import logging
import os

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

logger = logging.getLogger()
from .embedders import ImageEmbeddingModel

curr_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(curr_dir)
main_dir = os.path.dirname(src_dir)


log_file = os.path.join(main_dir, "logs", "log.log")
logging.basicConfig(level=logging.INFO , format='%(asctime)s - %(levelname)s - %(message)s')
handler = logging.FileHandler(log_file)
logger.addHandler(handler)

class SigLIPEmbedder(ImageEmbeddingModel):
    def __init__(self, device: str = "cpu"):
        super().__init__("google/siglip-base-patch16-224", device)

    def load_model(self):
        try:
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
            logging.info("SigLIP loaded!")
        except Exception as e:  # noqa: BLE001 – logs then re-raises
            logging.exception(f"Error loading SigLIP model: {e}")
            raise

    def get_image_embedding(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        try:
            with torch.no_grad():
                vision_outputs = self.model.vision_model(pixel_values=inputs["pixel_values"])
                image_features = vision_outputs.pooler_output
                image_features = torch.nn.functional.normalize(image_features, p=2, dim=-1)
        except Exception as e:  # noqa: BLE001 – logs then re-raises
            logging.exception(f"Error during embedding extraction: {e}")
            raise
        return image_features.squeeze(0).detach().cpu().numpy().astype(np.float32)



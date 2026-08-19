from src.config.logs import logger
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from .embedders import EmbeddingModel

class SigLIPEmbedder(EmbeddingModel):
    def __init__(self, device: str = "cpu"):
        super().__init__("google/siglip-base-patch16-224", device)
        self.load_model()

    def load_model(self):
        try:
            self.processor = AutoProcessor.from_pretrained(self.model_name)  # nosec B615
            self.model = AutoModel.from_pretrained(self.model_name).to(self.device)  # nosec B615
            self.model.eval()
            logger.info("SigLIP loaded!")
        except Exception:
            logger.exception("Error loading SigLIP model")
            raise

    def get_image_embedding(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        try:
            with torch.no_grad():
                vision_outputs = self.model.vision_model(pixel_values=inputs["pixel_values"])
                image_features = vision_outputs.pooler_output
                image_features = torch.nn.functional.normalize(image_features, p=2, dim=-1)
        except Exception:
            logger.exception("Error during embedding extraction")
            raise
        return image_features.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def get_text_embedding(self, text: str) -> list[float]:
        inputs = self.processor(
            text = [text],
            padding="max_length",
            truncation=True,          # avoids errors if text exceeds model's max length
            max_length=64,            # SigLIP's default text context length 
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.get_text_features(**inputs)
        # Extract the tensor from the output object
        embedding = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs[0]

        embedding = embedding / embedding.norm(p=2, dim=-1, keepdim=True)

        return embedding[0].cpu().tolist()
        



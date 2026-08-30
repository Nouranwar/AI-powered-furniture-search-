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
                # IMPORTANT: use get_image_features(), not
                # self.model.vision_model(...).pooler_output.
                # The latter returns the raw vision-encoder pooled output
                # *before* the visual projection head, which puts it in a
                # different vector space than the text embeddings from
                # get_text_features() (which does apply the text projection).
                # That mismatch silently breaks cross-modal cosine similarity
                # -- text and image vectors were never trained to compare
                # against each other unless both go through their projection
                # heads into the shared embedding space.
                image_features = self.model.get_image_features(**inputs)
                if not torch.is_tensor(image_features):
                    image_features = image_features.pooler_output
                image_features = torch.nn.functional.normalize(image_features, p=2, dim=-1)
        except Exception:
            logger.exception("Error during embedding extraction")
            raise
        return image_features.squeeze(0).detach().cpu().numpy().astype(np.float32)
 
    def get_text_embedding(self, text: str) -> list[float]:
        inputs = self.processor(
            text=[text],
            padding="max_length",
            truncation=True,          # avoids errors if text exceeds model's max length
            max_length=64,            # SigLIP's default text context length
            return_tensors="pt"
        ).to(self.device)
        try:
            with torch.no_grad():
                # Use get_text_features(), the counterpart to
                # get_image_features() above -- both apply their respective
                # projection head, which is what puts text and image
                # embeddings into the same shared space SigLIP was actually
                # trained to align. Calling text_model(...).pooler_output
                # directly (like vision_model(...).pooler_output) skips that
                # projection and returns two embeddings that were never
                # trained to be comparable to each other.
                text_features = self.model.get_text_features(**inputs)
                if not torch.is_tensor(text_features):
                    text_features = text_features.pooler_output
                text_features = torch.nn.functional.normalize(text_features, p=2, dim=-1)
        except Exception:
            logger.exception("Error during embedding extraction")
            raise
        return text_features.squeeze(0).detach().cpu().tolist()
 
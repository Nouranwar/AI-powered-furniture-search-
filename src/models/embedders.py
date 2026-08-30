from abc import ABC, abstractmethod
from src.config.logs import logger
import numpy as np
from PIL import Image


# Abstract Base Class for Embedding Models

class EmbeddingModel(ABC):
    """
    Project Requirement: Abstract Base Class for AI Models.
    - load_model(): load the model and processor
    - get_image_embedding(): take an image and return a vector
    """

    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.processor = None

    @abstractmethod
    def load_model(self):
        """Load the model from HuggingFace/TorchVision"""

    @abstractmethod
    def get_image_embedding(self, image: Image.Image) -> np.ndarray:
        """
        Takes a PIL Image and returns a vector (the embedding).
        """
    def get_text_embedding(self, text:str) -> list[float]:
        pass



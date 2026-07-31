import numpy as np
import logging
from PIL import Image
import os
from abc import ABC, abstractmethod
logger = logging.getLogger()

curr_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(curr_dir)
main_dir = os.path.dirname(src_dir)


log_file = os.path.join(main_dir, "logs", "log.log")
logging.basicConfig(level=logging.INFO , format='%(asctime)s - %(levelname)s - %(message)s')
handler = logging.FileHandler(log_file)
logger.addHandler(handler)

# Abstract Base Class for Embedding Models

class ImageEmbeddingModel(ABC):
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
        pass

    @abstractmethod
    def get_image_embedding(self, image: Image.Image) -> np.ndarray:
        """
        Takes a PIL Image and returns a vector (the embedding).
        """
        pass


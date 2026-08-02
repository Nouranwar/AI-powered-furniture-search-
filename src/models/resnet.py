import numpy as np
import torch
import torch.nn as nn
import logging
from PIL import Image
from torchvision import models, transforms
import os
from .embedders import ImageEmbeddingModel

logger = logging.getLogger()

curr_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(curr_dir)
main_dir = os.path.dirname(src_dir)

log_file = os.path.join(main_dir, "logs", "log.log")
logging.basicConfig(level=logging.INFO , format='%(asctime)s - %(levelname)s - %(message)s')
handler = logging.FileHandler(log_file)
logger.addHandler(handler)


class ResNetEmbedder(ImageEmbeddingModel):
    def __init__(self, device: str = "cpu", pretrained: bool = True):
        super().__init__("torchvision/resnet50-imagenet1k-v2", device)
        self.pretrained = pretrained

    def load_model(self):
        logging.info("loading ResNet")
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if self.pretrained else None
        resnet = models.resnet50(weights=weights).to(self.device)
        self.model = nn.Sequential(*list(resnet.children())[:-1])
        self.model.eval()
        self.processor = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(

                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        logging.info("ResNet loaded!")

    def get_image_embedding(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(image).unsqueeze(0).to(self.device)
        logging.info(f"Processing image for embedding extraction.")
        with torch.no_grad():
            image_features = self.model(inputs)

        return image_features.cpu().numpy().flatten()

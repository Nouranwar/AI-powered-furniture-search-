from src.config.logs import logger
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

from .embedders import ImageEmbeddingModel



class ResNetEmbedder(ImageEmbeddingModel):
    def __init__(self, device: str = "cpu", pretrained: bool = True):
        super().__init__("torchvision/resnet50-imagenet1k-v2", device)
        self.pretrained = pretrained

    def load_model(self):
        logger.info("loading ResNet")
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
        logger.info("ResNet loaded!")

    def get_image_embedding(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(image).unsqueeze(0).to(self.device)
        logger.info("Processing image for embedding extraction.")
        with torch.no_grad():
            image_features = self.model(inputs)

        return image_features.cpu().numpy().flatten()

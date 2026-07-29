import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from transformers import (
    CLIPProcessor, CLIPModel,
    AutoProcessor, AutoModel
)
from abc import ABC, abstractmethod


# -----------------------------------------------
# Abstract Base Class for Embedding Models
# -----------------------------------------------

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

    def embed_from_path(self, image_path: str) -> np.ndarray:
        """helper method — takes a file path and returns the embedding"""
        img = Image.open(image_path).convert("RGB")
        return self.get_image_embedding(img)

    def __repr__(self):
        status = "loaded" if self.model is not None else "not loaded"
        return f"{self.__class__.__name__}(model={self.model_name}, status={status})"


# -----------------------------------------------
# CLIP Model
# -----------------------------------------------

class CLIPEmbedder(ImageEmbeddingModel):
    def __init__(self, device: str = "cpu"):
        super().__init__("openai/clip-vit-base-patch32", device)

    def load_model(self):
        print("loading CLIP... (this might take a minute)")
        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        self.model = CLIPModel.from_pretrained(self.model_name).to(self.device)
        self.model.eval()
        print("CLIP loaded!")

    def get_image_embedding(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            vision_outputs = self.model.vision_model(pixel_values=inputs["pixel_values"])
            pooled = vision_outputs.pooler_output
            image_features = self.model.visual_projection(pooled)

        return image_features.cpu().numpy().flatten()


# -----------------------------------------------
# SigLIP Model
# -----------------------------------------------

class SigLIPEmbedder(ImageEmbeddingModel):
    def __init__(self, device: str = "cpu"):
        super().__init__("google/siglip-base-patch16-224", device)

    def load_model(self):
        print("loading SigLIP... (this might take a minute)")
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self.model.eval()
        print("SigLIP loaded!")

    def get_image_embedding(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            vision_outputs = self.model.vision_model(pixel_values=inputs["pixel_values"])
            image_features = vision_outputs.pooler_output

        return image_features.cpu().numpy().flatten()


# -----------------------------------------------
# ResNet Model
# -----------------------------------------------

class ResNetEmbedder(ImageEmbeddingModel):
    def __init__(self, device: str = "cpu", pretrained: bool = True):
        super().__init__("torchvision/resnet50-imagenet1k-v2", device)
        self.pretrained = pretrained

    def load_model(self):
        print("loading ResNet... (this might take a minute)")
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
        print("ResNet loaded!")

    def get_image_embedding(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            image_features = self.model(inputs)

        return image_features.cpu().numpy().flatten()

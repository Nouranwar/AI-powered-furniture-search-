from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from PIL import Image 
from torchvision import models, transforms 
 
 
class BaseEmbeddingExtractor(ABC):
 
    def __init__(self, device: str | None = None): 
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._build_model().to(self.device)
        self.model.eval()
        self.transform = self._build_transform()
 
    @abstractmethod
    def _build_model(self) -> nn.Module:
        raise NotImplementedError
 
    @abstractmethod
    def _build_transform(self) -> transforms.Compose:
        raise NotImplementedError
 
    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        tensor = self.transform(image)
        return tensor.unsqueeze(0).to(self.device)
 
    @torch.no_grad()
    def get_embedding(self, image_path: str) -> torch.Tensor:
        """Extract the embedding for a given image."""
        image = Image.open(image_path).convert("RGB")
        input_tensor = self._preprocess(image)
        embedding = self.model(input_tensor)
        return embedding.reshape(-1).cpu()
 
 

class ResNetEmbeddingExtractor(BaseEmbeddingExtractor):
 
    def __init__(self, device: str | None = None, pretrained: bool = True):
        self._pretrained = pretrained
        super().__init__(device=device)
 
    def _build_model(self) -> nn.Module:
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if self._pretrained else None
        resnet = models.resnet50(weights=weights)
        # Drop the final fully-connected (classification) layer.
        backbone = nn.Sequential(*list(resnet.children())[:-1])
        return backbone
 
    def _build_transform(self) -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
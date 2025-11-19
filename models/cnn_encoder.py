import torch
import torch.nn as nn
from torchvision import models


class CNNFeatureExtractor(nn.Module):
    """
    Wraps a pretrained ResNet50 and returns a feature vector for each image.
    """

    def __init__(self, pretrained: bool = True, output_layer: str = "avgpool"):
        super().__init__()
        resnet = models.resnet50(pretrained=pretrained)

        # Keep everything except the final classification layer
        self.features = nn.Sequential(*list(resnet.children())[:-1])  # up to avgpool
        self.out_dim = resnet.fc.in_features  # 2048 for ResNet50

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 3, H, W)
        returns: (B, out_dim)
        """
        feats = self.features(x)          # (B, 2048, 1, 1)
        feats = feats.view(feats.size(0), -1)  # (B, 2048)
        return feats


class EncodingModel(nn.Module):
    """
    Simple encoding model:
    image -> CNN features -> linear map -> voxel responses
    """

    def __init__(self, num_voxels: int, pretrained: bool = True):
        super().__init__()
        self.encoder = CNNFeatureExtractor(pretrained=pretrained)
        self.readout = nn.Linear(self.encoder.out_dim, num_voxels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)
        voxels = self.readout(feats)  # (B, num_voxels)
        return voxels

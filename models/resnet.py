"""ResNet descriptor scaffold with GeM or average pooling."""

import torch
import torch.nn.functional as F
#from torchvision import models
from .salad import SALAD 


class ResNetDescriptor(torch.nn.Module):
    def __init__(
        self,
        aggregation="gem",
        pretrained=False,
        backbone_training="full",
        backbone_name="resnet18",
    ):
        super().__init__()
        if backbone_training not in {"frozen", "full"}:
            raise ValueError(f"Unsupported backbone training mode: {backbone_training}")
        #if aggregation not in {"gem", "avg"}:
        if aggregation not in {"gem", "avg", "salad"}:
            raise ValueError(f"Unsupported aggregation: {aggregation}")

        if backbone_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            resnet = models.resnet50(weights=weights)
            #self.output_dim = 1024
            backbone_channels = 1024
        elif backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            resnet = models.resnet18(weights=weights)
            #self.output_dim = 256
            backbone_channels = 256
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.backbone_training = backbone_training
        self.backbone_name = backbone_name
        self.backbone = resnet
        self.aggregation = aggregation
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(backbone_training == "full")
        #self.p = torch.nn.Parameter(torch.ones(1) * 3.0)

        if self.aggregation == "salad":
            self.salad = SALAD(num_channels=backbone_channels)
            self.output_dim = self.salad.output_dim
        else:
            self.output_dim = backbone_channels
            self.p = torch.nn.Parameter(torch.ones(1) * 3.0)


    def forward(self, images):
        features = self.extract_features(images)
        descriptors = self.pool_features(features)
        return F.normalize(descriptors.flatten(1), p=2, dim=1)

    def extract_features(self, images):
        """Return the required spatial feature map from the ResNet backbone (cropped at conv4 / layer3).
        This is the FIRST TODO written on the README file (Student implementation tasks). The objective is to cut the backbone
        and use only 3 layers"""
        x = self.backbone.conv1(images)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        return x
        """EXPLANATION: In the classic ResNet there will be 4 layers; but that will reduce too much the output dimensions (7X7);
        Instead we stop at the layer 3 so the final dimension will be 14X14."""
        raise NotImplementedError(
            "Implement the required ResNet truncation and return its feature map."
        )

    def pool_features(self, features):
        """Aggregate a spatial feature map into one vector per image."""
        if self.aggregation == "avg":
            return F.adaptive_avg_pool2d(features, 1)
        #Here I add another if cycle
        if self.aggregation== 'salad':
            return self.salad(features)
            
        return self.gem_pool(features)

    def gem_pool(self, features):
        """Implement GeM pooling and return shape [batch, channels, 1, 1].
        This is the SECOND TODO written on the README file (Student implementation tasks). The gem_pool compress the original
        feature map (dimensions: [batch, channels, H,W], in case of ResNet18 H=W=14 channels=256) into a single vector 
        of dimensions [batch,channels, 1,1]"""
        p = self.p.clamp(min=1.0) # ensures that the value of 'p' is always higher than 1
        x = features.clamp(min=1e-6).pow(p) 
        x = F.avg_pool2d(x, kernel_size=x.shape[-2:]) # It reduces the dimensions from [B, C, H, W] to [B, C, 1, 1]
        return x.pow(1.0 / p)
        """EXPLANATION: In VPR this is done to reassume the whole image in a lower dimension, in this way
        the COMPARISON TO FIND THE QUERY is faster. The GeM (Generalized Mean Pooling) is a method that introduces
        a parameters p which allows the model to focuses on more significant objects (like the buildings) 
        and ignores noises (like the sky and the peoples)"""
        raise NotImplementedError("Students should implement GeM pooling.")

    def train(self, mode=True):
        super().train(mode)
        for module in self.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self

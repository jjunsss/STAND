"""The released networks: a backbone, a small MLP and a classifier with one prototype per class."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# name of the ImageNet classifier inside each torchvision network
CLASSIFIER = {"resnet18": "fc", "resnet50": "fc", "mobilenet_v2": "classifier", "vit_b_16": "heads"}


class StandModel(nn.Module):
    """model(images) returns one feature per image, [B, feature_dim], not normalized.

    The feature is 0.5 * z + 0.5 * MLP(z), where z is the pooled output of the backbone (the class token for ViT-B/16)
    and the MLP is batch normalization, one linear layer and ELU. Images are ImageNet-normalized.

    model.head is the PrototypeHead. It is loaded with the base classes of the benchmark.
    """

    def __init__(self, config):
        super().__init__()
        architecture, dim = config["backbone"]["architecture"], config["backbone"]["feature_dim"]
        self.config = config
        self.feature_dim = dim
        if architecture == "resnet12":
            self.encoder = ResNet12()
        else:
            self.encoder = TorchvisionEncoder(architecture, config["input"]["renormalize_to_half"])
        self.both_mlp = nn.Sequential(nn.BatchNorm1d(dim), nn.Linear(dim, dim), nn.ELU())
        self.head = PrototypeHead(dim, config["head"]["classes"])

    def forward(self, images):
        z = self.encoder(images)
        return 0.5 * z + 0.5 * self.both_mlp(z)

    def predict(self, images):
        """The label of every image, chosen among the classes in model.head."""
        return self.head(self(images)).argmax(1)

    def feature_map(self, images):
        """The last backbone map before pooling, [B, C, H, W]. The MLP is not applied. CNNs only."""
        return self.encoder.feature_map(images)


class PrototypeHead(nn.Module):
    """Cosine similarities to the base prototypes, [B, classes]."""

    def __init__(self, dim, classes, *, whitened=False):
        super().__init__()
        self.register_buffer("prototypes", torch.zeros(classes, dim))
        self.register_buffer("whitening", torch.eye(dim) if whitened else None)

    def __len__(self):
        return len(self.prototypes)

    def forward(self, features):
        return self.normalize(features) @ self.prototypes.T

    def normalize(self, features):
        features = F.normalize(features.to(self.prototypes), dim=-1)
        if self.whitening is not None:
            features = F.normalize(features @ self.whitening, dim=-1)
        return features

    @torch.no_grad()
    def fit_whitening(self, features, labels):
        """Fit a classifier using the base training images in benchmark order."""
        labels = torch.as_tensor(labels, device="cpu")
        if labels.shape != (len(features),) or not torch.equal(labels.unique(), torch.arange(len(self), device="cpu")):
            raise ValueError("Expected one label per image and every base class in label order 0 to len(head) - 1")
        x = F.normalize(features.cpu().double(), dim=-1)
        self.whitening = _whitening_matrix(x, labels).to(self.prototypes)
        features = self.normalize(features)
        labels = labels.to(features.device)
        means = torch.stack([features[labels == label].mean(0) for label in range(len(self))])
        self.prototypes = F.normalize(means, dim=-1)


def _whitening_matrix(x, labels):
    classes, position = labels.unique(return_inverse=True)
    residuals = x - torch.stack([x[labels == label].mean(0) for label in classes])[position]
    n, dim = residuals.shape
    covariance = residuals.T @ residuals / n
    target = covariance.trace() / dim * torch.eye(dim).to(x)

    drawn = residuals[torch.from_numpy(np.random.default_rng(0).choice(n, min(n, 2000), replace=False))]
    error = (drawn**2).sum(1)**2 - 2 * (drawn @ covariance * drawn).sum(1) + (covariance**2).sum()
    shrinkage = (error.mean() / n / ((covariance - target)**2).sum()).clamp(max=1)

    values, vectors = torch.linalg.eigh((1 - shrinkage) * covariance + shrinkage * target)
    return vectors / values.sqrt() @ vectors.T


class ResNet12Block(nn.Module):
    """Three 3x3 convolutions with a 1x1 shortcut, followed by 2x2 max pooling."""

    def __init__(self, in_channels, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.downsample = nn.Sequential(nn.Conv2d(in_channels, channels, 1, bias=False), nn.BatchNorm2d(channels))
        self.relu = nn.LeakyReLU(0.1)
        self.maxpool = nn.MaxPool2d(2)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out)) + self.downsample(x)
        return self.maxpool(self.relu(out))


class ResNet12(nn.Module):
    """ResNet-12 with 64, 160, 320 and 640 channels, following the definition in MEL."""

    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(ResNet12Block(3, 64))
        self.layer2 = nn.Sequential(ResNet12Block(64, 160))
        self.layer3 = nn.Sequential(ResNet12Block(160, 320))
        self.layer4 = nn.Sequential(ResNet12Block(320, 640))

    def feature_map(self, images):
        return self.layer4(self.layer3(self.layer2(self.layer1(images))))

    def forward(self, images):
        return self.feature_map(images).mean((-2, -1))


class TorchvisionEncoder(nn.Module):
    """A torchvision network without its ImageNet classifier.

    renormalize_to_half: the network expects images normalized with mean 0.5 and std 0.5. The input stays
    ImageNet-normalized and is converted here.
    """

    def __init__(self, architecture, renormalize_to_half):
        super().__init__()
        self.architecture = architecture
        self.renormalize_to_half = renormalize_to_half
        self.backbone = getattr(models, architecture)(weights=None)
        setattr(self.backbone, CLASSIFIER[architecture], nn.Identity())

    def feature_map(self, images):
        if self.architecture == "vit_b_16":
            raise NotImplementedError("ViT-B/16 has no feature map; feature_map is for the CNNs")
        net = self.backbone
        if self.architecture == "mobilenet_v2":
            return net.features(images)
        x = net.maxpool(net.relu(net.bn1(net.conv1(images))))
        return net.layer4(net.layer3(net.layer2(net.layer1(x))))

    def forward(self, images):
        if self.renormalize_to_half:
            mean = images.new_tensor(IMAGENET_MEAN)[:, None, None]
            std = images.new_tensor(IMAGENET_STD)[:, None, None]
            images = (images * std + mean - 0.5) / 0.5
        return self.backbone(images)

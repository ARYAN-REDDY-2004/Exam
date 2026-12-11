"""
Model definitions.

* ``PlaneCNN``  - the custom CNN required by Q4, trained from scratch.
* ``convnext``  - an ImageNet-pretrained ConvNeXt-Tiny, fine-tuned; used as a
                  transfer-learning comparison.

``build_model(arch, num_classes)`` is the single entry point, so training, evaluation
and inference always construct exactly the same network from the name in the checkpoint.
"""
import torch
import torch.nn as nn
from torchvision import models


class ConvBlock(nn.Module):
    """Two 3x3 convolutions (each followed by BatchNorm + ReLU), then 2x2 max-pooling.

    The two stacked 3x3 convs see a 5x5 region with fewer weights than one 5x5 conv,
    and max-pooling halves the height/width so the next block sees a larger area.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        return self.block(x)


class PlaneCNN(nn.Module):
    """Custom CNN for 3-class aircraft classification (input 3 x 224 x 224).

    Feature extractor (5 conv blocks)            output shape
        input                                    3   x 224 x 224
        ConvBlock(3   -> 32)                     32  x 112 x 112
        ConvBlock(32  -> 64)                     64  x  56 x  56
        ConvBlock(64  -> 128)                    128 x  28 x  28
        ConvBlock(128 -> 256)                    256 x  14 x  14
        ConvBlock(256 -> 256)                    256 x   7 x   7
        AdaptiveAvgPool (global average pooling) 256 x   1 x   1
    Classifier (fully connected)
        Flatten                                  256
        Dropout(0.5) -> Linear(256, 128) -> ReLU 128
        Dropout(0.3) -> Linear(128, 3)           3 logits (one per class)

    The network outputs raw logits; softmax is applied inside CrossEntropyLoss during
    training and explicitly at inference time to obtain class probabilities.
    """

    def __init__(self, num_classes: int = 3, channels=(32, 64, 128, 256, 256),
                 hidden: int = 128, dropout: float = 0.5):
        super().__init__()
        blocks, in_ch = [], 3
        for out_ch in channels:
            blocks.append(ConvBlock(in_ch, out_ch))
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_ch, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.6),
            nn.Linear(hidden, num_classes),      # output layer: 3 neurons
        )
        self._init_weights()

    def _init_weights(self):
        # He (Kaiming) initialisation suits ReLU networks
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "cnn":
        return PlaneCNN(num_classes)
    if arch == "convnext":
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.convnext_tiny(weights=weights)
        in_f = m.classifier[2].in_features
        m.classifier[2] = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_f, num_classes))
        return m
    raise ValueError(f"Unknown architecture '{arch}' (use 'cnn' or 'convnext')")


def load_trained_model(checkpoint_path, device):
    """Rebuild the network from a checkpoint and load its weights.
    Returns (model in eval mode, checkpoint dict with classes / preprocessing settings)."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], len(ckpt["classes"]), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def param_groups(model: nn.Module, arch: str, lr: float):
    """Optimiser parameter groups. The pretrained backbone gets a 10x smaller learning
    rate than the new head so its ImageNet features are adjusted gently."""
    if arch == "convnext":
        head = list(model.classifier.parameters())
        head_ids = {id(p) for p in head}
        body = [p for p in model.parameters() if id(p) not in head_ids]
        return [{"params": body, "lr": lr}, {"params": head, "lr": lr * 10}]
    return [{"params": model.parameters(), "lr": lr}]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def describe_layers(model: nn.Module, img_size: int = 224) -> list[dict]:
    """Layer-by-layer output shapes and parameter counts (used for the report)."""
    rows, hooks = [], []

    def hook(name):
        def fn(mod, _inp, out):
            rows.append({"layer": name, "type": mod.__class__.__name__,
                         "output_shape": list(out.shape[1:]),
                         "params": sum(p.numel() for p in mod.parameters())})
        return fn

    if isinstance(model, PlaneCNN):
        for i, blk in enumerate(model.features):
            hooks.append(blk.register_forward_hook(hook(f"ConvBlock {i + 1}")))
        hooks.append(model.pool.register_forward_hook(hook("Global average pool")))
        for i, layer in enumerate(model.classifier):
            hooks.append(layer.register_forward_hook(hook(f"Classifier[{i}]")))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, img_size, img_size, device=next(model.parameters()).device))
    for h in hooks:
        h.remove()
    return rows

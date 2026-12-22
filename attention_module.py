import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import timm


# ──────────────────────────────────────────────
# Attention modules
# ──────────────────────────────────────────────

class SEBlock(nn.Module):
    """
        Squeeze-and-Excitation block — channel attention only.
        Learns to re-weight each channel by its global importance.
        Lightweight: only two FC layers.
        """

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        scale = self.pool(x).view(b, c)  # (B, C)
        scale = self.fc(scale).view(b, c, 1, 1)
        return x * scale


class ChannelAttention(nn.Module):
    """Channel attention component of CBAM."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        avg = self.fc(self.avg_pool(x).view(b, c))
        mx = self.fc(self.max_pool(x).view(b, c))
        scale = torch.sigmoid(avg + mx).view(b, c, 1, 1)
        return x * scale


class SpatialAttention(nn.Module):
    """Spatial attention component of CBAM."""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        mx, _ = x.max(dim=1, keepdim=True)  # (B, 1, H, W)
        scale = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * scale


class CBAMBlock(nn.Module):
    """
    Convolutional Block Attention Module (CBAM).
    Applies channel attention then spatial attention sequentially.
    Better than SE alone for spatially localised features like moles.
    """

    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel(x)
        x = self.spatial(x)
        return x


# ──────────────────────────────────────────────
# Modules
# ──────────────────────────────────────────────

class EfficientNetWithAttention(nn.Module):
    """
    EfficientNet backbone with an optional attention block inserted
    between the feature extractor and the classifier head.

    Architecture:
        EfficientNet features  →  [Attention]  →  GAP  →  Dropout  →  Linear(num_classes)
    """

    def __init__(self, model_name, num_classes,image_size, attention_type="cbam", pretrained=True):
        super().__init__()

        # Load backbone, strip the original classifier
        backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool="")
        self.features = backbone

        # Infer the number of feature channels by doing a dummy forward pass
        with torch.no_grad():
            dummy = torch.zeros(1, 3, image_size, image_size)
            feature_channels = backbone(dummy).shape[1]

        # Attention block (optional)
        self.attention_type = attention_type
        if attention_type == "cbam":
            self.attention = CBAMBlock(feature_channels)
        elif attention_type == "se":
            self.attention = SEBlock(feature_channels)
        else:
            self.attention = nn.Identity()

        # Classifier head
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(feature_channels, num_classes)

    def forward(self, x):
        x = self.features(x)  # (B, C, H, W)
        x = self.attention(x)  # (B, C, H, W)  — no-op if attention_type="none"
        x = self.pool(x)  # (B, C, 1, 1)
        x = x.flatten(1)  # (B, C)
        x = self.dropout(x)
        x = self.classifier(x)  # (B, num_classes)
        return x
def build_attention_model(model_name, num_classes, image_size,attention_type="cbam", pretrained=True):
    """
    Factory function — returns EfficientNetWithAttention.

    Args:
        model_name:     timm model string e.g. 'efficientnet_b3'
        num_classes:    number of output classes
        attention_type: 'cbam' | 'se' | 'none'
        pretrained:     load ImageNet weights
    """
    return EfficientNetWithAttention(model_name, num_classes, image_size,attention_type, pretrained)

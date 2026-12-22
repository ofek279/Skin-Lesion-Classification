import torch
import torch.nn as nn
import torch.nn.functional as F

# ──────────────────────────────────────────────
# Loss functions
# ──────────────────────────────────────────────
class FocalLoss(nn.Module):
    """
    Focal Loss — down-weights easy examples so the model focuses on hard ones.
    Particularly useful for imbalanced datasets like HAM10000.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    gamma=0  →  equivalent to standard cross-entropy
    gamma=2  →  standard focal loss setting (default)
    """

    def __init__(self, gamma=2.0, weight=None, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.weight = weight  # per-class weights (same as CrossEntropyLoss)
        self.reduction = reduction

    def forward(self, logits, targets):
        # Standard CE gives log(p_t) per sample
        log_pt = F.log_softmax(logits, dim=1)
        log_pt = log_pt.gather(1, targets.unsqueeze(1)).squeeze(1)  # (B,)
        pt = log_pt.exp()

        # Apply class weights if provided
        if self.weight is not None:
            at = self.weight.gather(0, targets)
        else:
            at = torch.ones_like(pt)

        loss = -at * (1 - pt) ** self.gamma * log_pt

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class ClassBalancedLoss(nn.Module):
    """
    Class-Balanced Loss.
    Re-weights each class by the inverse of its effective number of samples:
        effective_num = (1 - beta^n) / (1 - beta)

    More principled than simple inverse-frequency weighting.
    beta close to 1 (e.g. 0.9999) works well for large, imbalanced datasets.
    """

    def __init__(self, samples_per_class, beta=0.9999, gamma=0.0):
        """
        Args:
            samples_per_class: list/array of sample counts per class (in CLASS_NAMES order)
            beta:  hyperparameter in [0, 1)
            gamma: focal loss gamma (0 = standard CE, 2 = focal)
        """
        super().__init__()
        effective_num = 1.0 - beta ** torch.tensor(samples_per_class, dtype=torch.float)
        weights = (1.0 - beta) / effective_num
        weights = weights / weights.sum() * len(samples_per_class)  # normalise
        self.register_buffer("weights", weights)
        self.gamma = gamma

    def forward(self, logits, targets):
        cb_weights = self.weights.to(logits.device)
        if self.gamma > 0:
            return FocalLoss(gamma=self.gamma, weight=cb_weights)(logits, targets)
        return F.cross_entropy(logits, targets, weight=cb_weights)


def get_loss_fn(config, class_weights_tensor, samples_per_class=None):
    """
    Returns the configured loss function.

    Args:
        config:               CONFIG dict
        class_weights_tensor: per-class weight tensor (from compute_class_weight)
        samples_per_class:    list of per-class counts — required for 'class_balanced'

    Loss options:
        'cross_entropy'    — weighted CE, good baseline
        'focal'            — focuses on hard/misclassified examples
        'label_smoothing'  — prevents overconfidence, improves calibration
        'class_balanced'   — theoretically grounded reweighting
    """
    loss_fn = config.get("loss_fn", "cross_entropy")

    if loss_fn == "cross_entropy":
        return nn.CrossEntropyLoss(weight=class_weights_tensor)

    elif loss_fn == "focal":
        gamma = config.get("focal_gamma", 2.0) #if no key focal_gamma in config, it will be 2.0
        return FocalLoss(gamma=gamma, weight=class_weights_tensor)

    elif loss_fn == "label_smoothing":
        smoothing = config.get("label_smoothing", 0.1)
        # nn.CrossEntropyLoss supports label_smoothing natively in PyTorch >= 1.10
        return nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=smoothing)

    elif loss_fn == "class_balanced":
        assert samples_per_class is not None, \
            "samples_per_class must be provided for class_balanced loss"
        beta = config.get("cb_beta", 0.9999)
        gamma = config.get("focal_gamma", 0.0)
        return ClassBalancedLoss(samples_per_class, beta=beta, gamma=gamma)

    else:
        raise ValueError(f"Unknown loss_fn: '{loss_fn}'. "
                         f"Choose from: cross_entropy, focal, label_smoothing, class_balanced")

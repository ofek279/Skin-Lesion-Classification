import timm
from tqdm import tqdm  # for training tracking
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from PIL import Image
from get_data_ready import *
from sklearn.metrics import f1_score
# ──────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────
def build_model(model_name, num_classes, pretrained=True):
    """Load EfficientNet from timm and replace the classifier head."""
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    return model


# ──────────────────────────────────────────────
# Training / Evaluation
# ──────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total, macro_f1 = 0.0, 0, 0, 0.0
    all_preds, all_labels = [], []

    for images, labels in tqdm(loader, desc="Eval", leave=False):
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return running_loss / total, correct / total, all_preds, all_labels, macro_f1


# ──────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────
def plot_history(history, save_path="training_history.png"):
    has_f1 = "val_f1" in history and len(history["val_f1"]) > 0
    ncols = 3 if has_f1 else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 5))

    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"], label="Val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history["train_acc"], label="Train")
    axes[1].plot(history["val_acc"], label="Val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    if has_f1:
        axes[2].plot(history["val_f1"], label="Val Macro F1", color="green")
        axes[2].set_title("Val Macro F1")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("F1")
        axes[2].legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[INFO] Saved training history → {save_path}")

def plot_confusion_matrix(labels, preds, class_names, save_path="confusion_matrix.png"):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[INFO] Saved confusion matrix → {save_path}")


# ──────────────────────────────────────────────
# Inference helper (use after training)
# ──────────────────────────────────────────────
def predict_image(model, image_path, device, image_size=224):
    """
    Classify a single skin lesion image.

    Returns:
        predicted class name (str), probabilities dict
    """
    transform = get_transforms(image_size, split="val")

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    pred_class = CLASS_NAMES[probs.argmax()]
    prob_dict = {name: float(p) for name, p in zip(CLASS_NAMES, probs)}

    return pred_class, prob_dict



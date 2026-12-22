from get_data_ready import *
from loss_function import *
from training_eval import *
from attention_module import *
from torch.utils.data import DataLoader, WeightedRandomSampler


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    cfg = CONFIG
    device = torch.device(cfg["device"])
    print(f"[INFO] Using device: {device}")

    # ── Load metadata ──────────────────────────
    csv_path = Path(cfg["data_dir"]) / cfg["csv_file"]
    df = pd.read_csv(csv_path)

    # Keep only one image per lesion (avoid data leakage across splits)
    df = df.drop_duplicates(subset="lesion_id", keep="first")
    df = df[df["dx"].isin(CLASS_NAMES)].reset_index(drop=True)
    print(f"[INFO] Dataset size after dedup: {len(df)} samples")
    print(df["dx"].value_counts())

    # ── Build image path map ───────────────────
    image_path_map = build_image_path_map(cfg["data_dir"], cfg["image_dirs"])
    # Filter df to only rows where we actually have the image
    df = df[df["image_id"].isin(image_path_map)].reset_index(drop=True)
    print(f"[INFO] Samples with found images: {len(df)}")

    # ── Train / Val / Test split ───────────────
    train_df, temp_df = train_test_split(
        df, test_size=0.2, random_state=cfg["seed"], stratify=df["dx"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=cfg["seed"], stratify=temp_df["dx"]
    )
    print(f"[INFO] Split → Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # ── Datasets & Loaders ────────────────────
    train_ds = HAM10000Dataset(train_df, image_path_map, get_transforms(cfg["image_size"], "train"))
    val_ds = HAM10000Dataset(val_df, image_path_map, get_transforms(cfg["image_size"], "val"))
    test_ds = HAM10000Dataset(test_df, image_path_map, get_transforms(cfg["image_size"], "val"))
    class_counts = train_df["dx"].value_counts()
    sample_weights = train_df["dx"].map(lambda x: 1.0 / (class_counts[x] ** 0.75)).values
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float),
        num_samples=len(sample_weights),
        replacement=True

    )
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler,
                              num_workers=cfg["num_workers"], pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False,
                             num_workers=cfg["num_workers"], pin_memory=True)

    # ── Class weights (handle imbalance) ──────
    class_weights = compute_class_weight(
        "balanced",
        classes=np.array(CLASS_NAMES),
        y=train_df["dx"].values
    )
    weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)

    # ── Model ─────────────────────────────────
    model = build_attention_model(cfg["model_name"], cfg["num_classes"],
                                  attention_type=cfg.get("attention_type", "cbam"), image_size=cfg["image_size"]).to(
        device)

    samples_per_class = [(train_df["dx"] == cls).sum() for cls in CLASS_NAMES]
    criterion = get_loss_fn(cfg, weights_tensor, samples_per_class)
    # ── Optimizer & Scheduler ─────────────────
    optimizer = optim.AdamW(model.parameters(),
                            lr=cfg["learning_rate"],
                            weight_decay=cfg["weight_decay"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=cfg["scheduler_patience"], factor=0.5, verbose=True
    )

    # ── Training loop ─────────────────────────
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_val_f1 = -float("inf")
    no_improve_count = 0
    # Before training loop — freeze backbone once
    for param in model.features.parameters():
        param.requires_grad = False

    for epoch in range(1, cfg["num_epochs"] + 1):
        print(f"\nEpoch {epoch}/{cfg['num_epochs']}")

        # Unfreeze at epoch 5
        if epoch == cfg.get("unfreeze_epoch", 5):
            for param in model.features.parameters():
                param.requires_grad = True
            print("[INFO] Backbone unfrozen")
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vl_loss, vl_acc, _, _, vl_f1 = evaluate(model, val_loader, criterion, device)

        scheduler.step(vl_f1)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(vl_loss)
        history["val_acc"].append(vl_acc)
        history["val_f1"].append(vl_f1)
        print(f"  Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc:.4f}")
        print(f"  Val   Loss: {vl_loss:.4f} | Val   Acc: {vl_acc:.4f} | Val F1: {vl_f1:.4f}")


        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            no_improve_count = 0
            torch.save(model.state_dict(), cfg["checkpoint_path"])
            print(f"  ✓ Saved best model → {cfg['checkpoint_path']}")
        else:
            no_improve_count += 1
            if no_improve_count >= cfg["early_stopping_patience"]:
                print("[INFO] Early stopping triggered.")
                break
    # ── Load best model & evaluate on test set ─
    model.load_state_dict(torch.load(cfg["checkpoint_path"], map_location=device))
    test_loss, test_acc, test_preds, test_labels, test_f1 = evaluate(model, test_loader, criterion, device)

    print(f"\n{'=' * 50}")
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} | Test F1: {test_f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(test_labels, test_preds, target_names=CLASS_NAMES))

    # ── Plots ──────────────────────────────────
    plot_history(history)
    plot_confusion_matrix(test_labels, test_preds, CLASS_NAMES)

    # ── Quick inference demo ───────────────────
    print("\n[DEMO] How to classify a new image after training:")
    print("  pred_class, probs = predict_image(model, 'path/to/image.jpg', device)")
    print("  print(pred_class, probs)")


if __name__ == "__main__":
    main()

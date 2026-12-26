

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, classification_report
from tqdm.auto import tqdm


# ------------------------- Cau hinh ------------------------- #
SEED = 42

BATCH_SIZE = 64
HIDDEN_SIZE = 256
DROPOUT = 0.3
LEARNING_RATE = 1e-3
EPOCHS = 10
VAL_RATIO = 0.1  # 10% tap train goc dung lam validation

EXPERIMENT_EPOCHS = 5
HYPERPARAM_CONFIGS = [
    {"name": "1. Baseline",               "batch_size": 64,  "hidden_size": 256, "dropout": 0.3, "lr": 1e-3},
    {"name": "2. Batch size lon hon",      "batch_size": 128, "hidden_size": 256, "dropout": 0.3, "lr": 1e-3},
    {"name": "3. Model lon + dropout cao", "batch_size": 64,  "hidden_size": 512, "dropout": 0.5, "lr": 1e-3},
    {"name": "4. Learning rate thap hon",  "batch_size": 64,  "hidden_size": 256, "dropout": 0.3, "lr": 1e-4},
]

DATA_DIR = "./data"
MODEL_DIR = "./models"
MODEL_NAME = "fashionmnist_model.pth"
OUTPUT_DIR = "./outputs"  # noi luu ket qua 

device = "cuda" if torch.cuda.is_available() else "cpu"

# Log text tich luy: build_report.py se doc file nay va hien lai dung
LOG_LINES = []


def log(msg: str = ""):
    """Vua print ra man hinh, vua luu lai de nhung nguyen van vao notebook."""
    print(msg)
    LOG_LINES.append(msg)


def save_log(path: Path):
    path.write_text("\n".join(LOG_LINES), encoding="utf-8")


# ------------------------- Model ------------------------- #
class FashionMNISTModel(nn.Module):
    def __init__(self, input_size=784, hidden_size=256, num_classes=10, dropout=0.3):
        super().__init__()
        self.flatten = nn.Flatten()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_size, hidden_size // 2),
            nn.BatchNorm1d(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_size // 2, num_classes),
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.net(x)


# ------------------------- Train / Eval steps ------------------------- #
def train_step(model, dataloader, loss_fn, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in dataloader:
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad()
        outputs = model(X)
        loss = loss_fn(outputs, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X.size(0)
        correct += (outputs.argmax(dim=1) == y).sum().item()
        total += X.size(0)
    return total_loss / total, correct / total


def test_step(model, dataloader, loss_fn, device):
    """Ham dung chung de danh gia tren BAT KY dataloader nao (val hoac test)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            loss = loss_fn(outputs, y)

            total_loss += loss.item() * X.size(0)
            correct += (outputs.argmax(dim=1) == y).sum().item()
            total += X.size(0)
    return total_loss / total, correct / total


# ------------------------- 1. Data ------------------------- #
def get_dataloaders():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])

    full_train_dataset = datasets.FashionMNIST(
        root=DATA_DIR, train=True, download=True, transform=transform
    )
    test_dataset = datasets.FashionMNIST(
        root=DATA_DIR, train=False, download=True, transform=transform
    )

    n_val = int(len(full_train_dataset) * VAL_RATIO)
    n_train = len(full_train_dataset) - n_val
    generator = torch.Generator().manual_seed(SEED)
    train_subset, val_subset = random_split(
        full_train_dataset, [n_train, n_val], generator=generator
    )

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    class_names = full_train_dataset.classes
    return (full_train_dataset, test_dataset, train_subset, val_subset,
            train_loader, val_loader, test_loader, class_names)


# ------------------------- 1c. Xem thu anh mau ------------------------- #
def plot_sample_images(train_subset, class_names, out_dir: Path):
    fig = plt.figure(figsize=(8, 8))
    for i in range(9):
        idx = torch.randint(0, len(train_subset), size=(1,)).item()
        image, label = train_subset[idx]
        ax = fig.add_subplot(3, 3, i + 1)
        ax.imshow(image.squeeze(), cmap="gray")
        ax.set_title(class_names[label])
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "sample_images.png", dpi=120)
    plt.close(fig)


# ------------------------- 1b. EDA ------------------------- #
def run_eda(full_train_dataset, train_subset, val_subset, test_dataset, class_names, out_dir: Path):
    log("\n" + "=" * 60)
    log(" 1b. EDA (Exploratory Data Analysis)")
    log("=" * 60)

    # --- Tong quan tap du lieu ---
    log("\n[TONG QUAN DU LIEU]")
    log(f"So luong anh - train: {len(train_subset)}, validation: {len(val_subset)}, test: {len(test_dataset)}")
    sample_img, _ = full_train_dataset[0]
    log(f"Kich thuoc moi anh: {tuple(sample_img.shape)} (channel, height, width)")
    log(f"Kieu du lieu pixel (sau normalize): {sample_img.dtype}")
    log(f"So luong lop: {len(class_names)}")
    log(f"Danh sach lop: {class_names}")

    # --- Phan bo nhan ---
    train_labels = [label for _, label in full_train_dataset]
    train_counts = Counter(train_labels)

    plt.figure(figsize=(10, 4))
    plt.bar([class_names[i] for i in range(10)], [train_counts[i] for i in range(10)], color="steelblue")
    plt.title("Phan bo nhan - Tap Train goc")
    plt.ylabel("So luong anh")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_dir / "eda_label_distribution.png", dpi=120)
    plt.close()

    log("\n[INFO] So luong anh moi lop (train goc):")
    for i in range(10):
        log(f"  {class_names[i]:15s}: {train_counts[i]}")

    # --- Anh mau theo tung lop ---
    n_samples_per_class = 5
    fig, axes = plt.subplots(10, n_samples_per_class,
                              figsize=(n_samples_per_class * 1.5, 10 * 1.5))
    for class_idx in range(10):
        class_indices = [i for i, lbl in enumerate(train_labels) if lbl == class_idx][:n_samples_per_class]
        for col, idx in enumerate(class_indices):
            image, _ = full_train_dataset[idx]
            ax = axes[class_idx, col]
            ax.imshow(image.squeeze(), cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(class_names[class_idx], fontsize=8)
    plt.suptitle("Vi du anh mau theo tung lop")
    plt.tight_layout()
    plt.savefig(out_dir / "eda_samples_per_class.png", dpi=120)
    plt.close(fig)

    # --- Thong ke pixel (truoc normalize) ---
    raw_transform = transforms.ToTensor()
    raw_train_dataset = datasets.FashionMNIST(root=DATA_DIR, train=True, download=True, transform=raw_transform)
    raw_loader = DataLoader(raw_train_dataset, batch_size=len(raw_train_dataset))
    all_images_raw, _ = next(iter(raw_loader))

    log("\n[THONG KE PIXEL - truoc normalize]")
    log(f"Pixel mean: {all_images_raw.mean().item():.4f}  (dang dung Normalize voi mean=0.2860)")
    log(f"Pixel std : {all_images_raw.std().item():.4f}  (dang dung Normalize voi std=0.3530)")
    log(f"Pixel min/max: {all_images_raw.min().item():.3f} / {all_images_raw.max().item():.3f}")

    plt.figure(figsize=(8, 4))
    plt.hist(all_images_raw.flatten().numpy(), bins=50, color="steelblue", edgecolor="black")
    plt.title("Phan bo gia tri pixel (truoc normalize)")
    plt.xlabel("Gia tri pixel (0-1)")
    plt.ylabel("Tan suat")
    plt.tight_layout()
    plt.savefig(out_dir / "eda_pixel_histogram.png", dpi=120)
    plt.close()

    # --- Anh trung binh theo tung lop ---
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for class_idx in range(10):
        class_mask = np.array(train_labels) == class_idx
        mean_image = all_images_raw[class_mask].mean(dim=0).squeeze()
        ax = axes[class_idx // 5, class_idx % 5]
        ax.imshow(mean_image, cmap="gray")
        ax.set_title(class_names[class_idx], fontsize=10)
        ax.axis("off")
    plt.suptitle("Anh trung binh theo tung lop")
    plt.tight_layout()
    plt.savefig(out_dir / "eda_mean_images.png", dpi=120)
    plt.close(fig)

    # --- Boxplot cuong do pixel trung binh ---
    mean_intensity_per_image = all_images_raw.mean(dim=[1, 2, 3]).numpy()
    train_labels_arr = np.array(train_labels)
    data_per_class = [mean_intensity_per_image[train_labels_arr == c] for c in range(10)]

    plt.figure(figsize=(10, 5))
    plt.boxplot(data_per_class, labels=class_names, showfliers=False)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Cuong do pixel trung binh / anh")
    plt.title("Phan bo cuong do pixel trung binh theo tung lop")
    plt.tight_layout()
    plt.savefig(out_dir / "eda_pixel_intensity_boxplot.png", dpi=120)
    plt.close()

    # --- Ma tran tuong quan giua cac lop ---
    mean_images_flat = []
    for class_idx in range(10):
        class_mask = train_labels_arr == class_idx
        mean_img = all_images_raw[class_mask].mean(dim=0).flatten().numpy()
        mean_images_flat.append(mean_img)
    mean_images_flat = np.array(mean_images_flat)

    corr_matrix = np.corrcoef(mean_images_flat)

    plt.figure(figsize=(8, 7))
    plt.imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="He so tuong quan Pearson")
    plt.xticks(range(10), class_names, rotation=45, ha="right")
    plt.yticks(range(10), class_names)
    plt.title("Ma tran tuong quan giua anh trung binh cac lop")
    for i in range(10):
        for j in range(10):
            plt.text(j, i, f"{corr_matrix[i, j]:.2f}",
                      ha="center", va="center",
                      color="white" if abs(corr_matrix[i, j]) > 0.6 else "black", fontsize=7)
    plt.tight_layout()
    plt.savefig(out_dir / "eda_correlation_matrix.png", dpi=120)
    plt.close()

    log("\n[INFO] Cac cap lop co tuong quan cao (>0.7, khong tinh duong cheo):")
    for i in range(10):
        for j in range(i + 1, 10):
            if corr_matrix[i, j] > 0.7:
                log(f"  {class_names[i]:15s} <-> {class_names[j]:15s}: {corr_matrix[i, j]:.3f}")


# ------------------------- 8. Predicted vs Actual ------------------------- #
def plot_predictions(model, test_dataset, class_names, out_dir: Path, filename="predictions.png"):
    model.eval()
    fig = plt.figure(figsize=(9, 9))
    indices = torch.randint(0, len(test_dataset), size=(9,))
    for i, idx in enumerate(indices):
        image, label = test_dataset[idx]
        with torch.no_grad():
            pred = model(image.unsqueeze(0).to(device)).argmax(dim=1).item()
        ax = fig.add_subplot(3, 3, i + 1)
        ax.imshow(image.squeeze(), cmap="gray")
        color = "green" if pred == label else "red"
        ax.set_title(f"Pred: {class_names[pred]}\nActual: {class_names[label]}", color=color, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / filename, dpi=120)
    plt.close(fig)


# ------------------------- 9. Hyperparameter search ------------------------- #
def run_hyperparameter_search(train_subset, val_subset, class_names, out_dir: Path):
    log("\n" + "=" * 60)
    log(" 9. Thu nghiem hyperparameter")
    log("=" * 60)

    experiment_results = []
    for cfg in HYPERPARAM_CONFIGS:
        log(f"\n{'=' * 60}\n Dang chay cau hinh: {cfg['name']}\n{'=' * 60}")

        exp_train_loader = DataLoader(train_subset, batch_size=cfg["batch_size"], shuffle=True)
        exp_val_loader = DataLoader(val_subset, batch_size=cfg["batch_size"], shuffle=False)

        exp_model = FashionMNISTModel(
            input_size=28 * 28, hidden_size=cfg["hidden_size"],
            num_classes=len(class_names), dropout=cfg["dropout"]
        ).to(device)

        exp_optimizer = torch.optim.Adam(exp_model.parameters(), lr=cfg["lr"])
        exp_loss_fn = nn.CrossEntropyLoss()

        exp_history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        for epoch in range(EXPERIMENT_EPOCHS):
            tr_loss, tr_acc = train_step(exp_model, exp_train_loader, exp_loss_fn, exp_optimizer, device)
            va_loss, va_acc = test_step(exp_model, exp_val_loader, exp_loss_fn, device)
            exp_history["train_loss"].append(tr_loss)
            exp_history["train_acc"].append(tr_acc)
            exp_history["val_loss"].append(va_loss)
            exp_history["val_acc"].append(va_acc)
            log(f"  Epoch {epoch + 1}/{EXPERIMENT_EPOCHS} | Train acc: {tr_acc:.4f} | Val acc: {va_acc:.4f}")

        experiment_results.append({
            **cfg,
            "final_val_loss": exp_history["val_loss"][-1],
            "final_val_acc": exp_history["val_acc"][-1],
            "history": exp_history,
            "model": exp_model,
        })

    log("\n[INFO] Da chay xong toan bo 4 cau hinh (chi dung train/validation, chua dung toi test).")

    # Bang so sanh
    log("\n[BANG SO SANH - VALIDATION SET]")
    header = f"{'Cau hinh':30s} | {'Batch':>6s} | {'Hidden':>7s} | {'Dropout':>8s} | {'LR':>8s} | {'Val Acc':>8s} | {'Val Loss':>9s}"
    log(header)
    log("-" * 95)
    for r in experiment_results:
        log(f"{r['name']:30s} | {r['batch_size']:6d} | {r['hidden_size']:7d} | "
            f"{r['dropout']:8.2f} | {r['lr']:8.0e} | {r['final_val_acc']:8.4f} | {r['final_val_loss']:9.4f}")

    # Bieu do so sanh
    plt.figure(figsize=(9, 5))
    names = [r["name"] for r in experiment_results]
    accs = [r["final_val_acc"] for r in experiment_results]
    bars = plt.bar(names, accs, color=["steelblue", "darkorange", "seagreen", "indianred"])
    plt.title(f"So sanh Val Accuracy giua cac cau hinh ({EXPERIMENT_EPOCHS} epoch/cau hinh)")
    plt.ylabel("Validation Accuracy")
    plt.xticks(rotation=15, ha="right")
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002, f"{acc:.4f}",
                  ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / "hyperparameter_comparison.png", dpi=120)
    plt.close()

    best = max(experiment_results, key=lambda r: r["final_val_acc"])
    log(f"\n[KET LUAN] Cau hinh tot nhat tren VALIDATION: {best['name']} voi Val Accuracy = {best['final_val_acc']:.4f}")

    return experiment_results, best


# ------------------------- Main pipeline ------------------------- #
def main():
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"[INFO] Su dung thiet bi: {device}")
    torch.manual_seed(SEED)

    # ---- 1. Prepare Data ----
    (full_train_dataset, test_dataset, train_subset, val_subset,
     train_loader, val_loader, test_loader, class_names) = get_dataloaders()

    log(f"[INFO] So luong anh - train: {len(train_subset)}, "
        f"validation: {len(val_subset)}, test: {len(test_dataset)}")
    log(f"[INFO] Cac lop ({len(class_names)}): {class_names}")
    log("[INFO] Luu y: tap test se CHI duoc dung 1 lan duy nhat o buoc danh gia cuoi cung.")

    plot_sample_images(train_subset, class_names, out_dir)

    # ---- 1b. EDA ----
    run_eda(full_train_dataset, train_subset, val_subset, test_dataset, class_names, out_dir)

    # ---- 2. Model ----
    model = FashionMNISTModel(
        input_size=28 * 28, hidden_size=HIDDEN_SIZE,
        num_classes=len(class_names), dropout=DROPOUT
    ).to(device)
    log("\n" + "=" * 60)
    log(" 2. Kien truc model (baseline)")
    log("=" * 60)
    log(str(model))

    # ---- 3. Loss + Optimizer ----
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # ---- 4 & 5. Training loop (baseline) ----
    log("\n" + "=" * 60)
    log(" 4 & 5. Training loop + Validation (baseline, 10 epoch)")
    log("=" * 60)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    for epoch in tqdm(range(EPOCHS), desc="Epochs"):
        train_loss, train_acc = train_step(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = test_step(model, val_loader, loss_fn, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        log(f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f}, acc: {train_acc:.4f} | "
            f"Val loss: {val_loss:.4f}, acc: {val_acc:.4f}")

    final_loss, final_acc = test_step(model, test_loader, loss_fn, device)
    log(f"\n[RESULT] Test loss: {final_loss:.4f} | Test accuracy: {final_acc:.4f}")
    log("[INFO] Day la lan DAU TIEN va DUY NHAT model baseline nay nhin thay tap test.")

    # ---- 6. Save / Load model ----
    Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
    model_path = Path(MODEL_DIR) / MODEL_NAME
    torch.save(model.state_dict(), model_path)
    log(f"\n[INFO] Model saved to: {model_path}")

    loaded_model = FashionMNISTModel(
        input_size=28 * 28, hidden_size=HIDDEN_SIZE, num_classes=len(class_names)
    ).to(device)
    loaded_model.load_state_dict(torch.load(model_path, map_location=device))
    loaded_model.eval()
    reload_loss, reload_acc = test_step(loaded_model, test_loader, loss_fn, device)
    log(f"[VERIFY] Model tai lai - Test accuracy: {reload_acc:.4f}")

    # ---- 7. Bieu do Loss/Accuracy theo epoch ----
    epochs_range = range(1, EPOCHS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(epochs_range, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs_range, history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss theo epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[1].plot(epochs_range, history["train_acc"], label="Train Accuracy")
    axes[1].plot(epochs_range, history["val_acc"], label="Val Accuracy")
    axes[1].set_title("Accuracy theo epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=120)
    plt.close(fig)

    # ---- 8. Predicted vs Actual (baseline) ----
    plot_predictions(model, test_dataset, class_names, out_dir, filename="predictions.png")

    # ---- 9. Hyperparameter search ----
    experiment_results, best = run_hyperparameter_search(train_subset, val_subset, class_names, out_dir)
    best_model = best["model"]

    best_test_loss, best_test_acc = test_step(best_model, test_loader, nn.CrossEntropyLoss(), device)
    log(f"\n[FINAL - KHONG LEAKAGE] Cau hinh '{best['name']}' tren TEST SET (chi danh gia 1 lan):")
    log(f"  Test loss    : {best_test_loss:.4f}")
    log(f"  Test accuracy: {best_test_acc:.4f}")

    # ---- 10. Demo du doan 1 anh ngau nhien (best_model) ----
    idx = random.randint(0, len(test_dataset) - 1)
    image, true_label = test_dataset[idx]
    best_model.eval()
    with torch.no_grad():
        logits = best_model(image.unsqueeze(0).to(device))
        probs = torch.softmax(logits, dim=1)
        pred_label = probs.argmax(dim=1).item()
        confidence = probs[0, pred_label].item()

    plt.figure(figsize=(4, 4))
    plt.imshow(image.squeeze(), cmap="gray")
    color = "green" if pred_label == true_label else "red"
    plt.title(f"Du doan: {class_names[pred_label]} ({confidence * 100:.1f}%)\n"
              f"Thuc te: {class_names[true_label]}", color=color, fontsize=11)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "demo_prediction.png", dpi=120)
    plt.close()

    log(f"\n[TEST NGAU NHIEN] Anh index #{idx}")
    log(f"  Du doan  : {class_names[pred_label]} (do tin cay {confidence * 100:.2f}%)")
    log(f"  Thuc te  : {class_names[true_label]}")
    log(f"  Ket qua  : {'DUNG' if pred_label == true_label else 'SAI'}")

    # ---- Confusion matrix + classification report (best_model) ----
    best_model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            preds = best_model(X).argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(y.tolist())

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(9, 7))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(range(len(class_names)), class_names)
    plt.xlabel("Du doan (Predicted)")
    plt.ylabel("Thuc te (Actual)")
    plt.title("Confusion Matrix - Best Model tren Test Set")
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                      color="white" if cm[i, j] > thresh else "black", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=120)
    plt.close()

    report_text = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    (out_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    log("\n[CLASSIFICATION REPORT]")
    log(report_text)

    # ---- Luu toan bo metrics + history ra JSON ----
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "baseline": {
                "final_test_loss": final_loss,
                "final_test_acc": final_acc,
                "reload_test_acc": reload_acc,
                "history": history,
            },
            "hyperparameter_search": {
                "epochs_per_config": EXPERIMENT_EPOCHS,
                "configs": [
                    {k: v for k, v in r.items() if k != "model"}
                    for r in experiment_results
                ],
                "best_config_name": best["name"],
                "best_test_loss": best_test_loss,
                "best_test_acc": best_test_acc,
            },
            "demo_prediction": {
                "index": idx,
                "predicted": class_names[pred_label],
                "actual": class_names[true_label],
                "confidence": confidence,
            },
        }, f, ensure_ascii=False, indent=2)

    # ---- Luu log day du (de build_report.py nhung nguyen van vao notebook) ----
    save_log(out_dir / "run_log.txt")

    log(f"\n[INFO] Da luu toan bo ket qua vao: {out_dir.resolve()}")

    return model, best_model, history


if __name__ == "__main__":
    main()

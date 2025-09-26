import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, SubsetRandomSampler
from torchvision import datasets, models, transforms
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold
import numpy as np

# ----------------------------
# Utility structures
# ----------------------------

@dataclass
class TrainConfig:
    data_dir: str
    output_dir: str
    model_name: str = "convnext"
    epochs: int = 30
    batch_size: int = 16
    base_lr: float = 3e-4
    fine_tune_lr: float = 1e-5
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    mixup_alpha: float = 0.2
    num_workers: int = 4
    seed: int = 42
    amp: bool = True
    grad_clip_norm: float = 1.0
    image_size: int = 224
    k_folds: int = 5
    max_depth: int = 15
    min_samples_split: int = 5

def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_label_names(cat_to_name_path: str) -> Dict[str, str]:
    if not os.path.exists(cat_to_name_path):
        return {}
    with open(cat_to_name_path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    eval_tfms = transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tfms, eval_tfms

def create_dataloaders(data_dir: str, batch_size: int, num_workers: int, image_size: int) -> Tuple[DataLoader, DataLoader]:
    train_tfms, eval_tfms = build_transforms(image_size)
    full_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=eval_tfms)
    valid_dataset = datasets.ImageFolder(os.path.join(data_dir, "valid"), transform=eval_tfms)

    train_loader = DataLoader(full_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, valid_loader

def build_feature_extractor(model_name: str, num_classes: int) -> nn.Module:
    if model_name.lower() == "convnext":
        model = models.convnext_base(weights=models.ConvNeXt_Base_Weights.DEFAULT)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    else:
        raise ValueError("Unsupported model_name. Use 'convnext'.")
    return model

# Trong hàm fine_tune_model
def fine_tune_model(model: nn.Module, train_loader: DataLoader, valid_loader: DataLoader, device: torch.device, cfg: TrainConfig) -> nn.Module:
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.fine_tune_lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg.amp)

    best_acc = 0.0
    for epoch in range(cfg.epochs):
        model.train()
        total_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=cfg.amp):
                logits = model(inputs)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()

        val_loss, val_acc1, val_acc5 = evaluate_model(model, valid_loader, device, criterion)
        scheduler.step()

        print(f"Epoch {epoch+1}/{cfg.epochs}, Train Loss: {total_loss/len(train_loader):.4f}, "
              f"Val Loss: {val_loss:.4f}, Val Acc@1: {val_acc1:.2f}, Val Acc@5: {val_acc5:.2f}")

        if val_acc1 > best_acc:
            best_acc = val_acc1
            torch.save(model.state_dict(), os.path.join(cfg.output_dir, "best_convnext.pth"))

    return model

@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module) -> Tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_acc1 = 0.0
    total_acc5 = 0.0
    num_samples = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        logits = model(inputs)
        loss = criterion(logits, targets)
        acc1, acc5 = accuracy(logits, targets, topk=(1, 5))
        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        total_acc1 += acc1.item() * batch_size
        total_acc5 += acc5.item() * batch_size
        num_samples += batch_size
    return total_loss / num_samples, total_acc1 / num_samples, total_acc5 / num_samples

def accuracy(output: torch.Tensor, target: torch.Tensor, topk: Tuple[int, ...] = (1,)) -> List[torch.Tensor]:
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res

@torch.no_grad()
def extract_features(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    features_list = []
    labels_list = []
    original_classifier = model.classifier
    model.classifier = nn.Identity()
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        features = model(inputs).squeeze()
        features_list.append(features.cpu().numpy())
        labels_list.append(targets.numpy())
    features = np.concatenate(features_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    model.classifier = original_classifier
    return features, labels

def train_and_evaluate_rf(train_features: np.ndarray, train_labels: np.ndarray, valid_features: np.ndarray, valid_labels: np.ndarray, cfg: TrainConfig) -> RandomForestClassifier:
    rf = RandomForestClassifier(
        n_estimators=100,  # Số cây trong rừng
        max_depth=cfg.max_depth,
        min_samples_split=cfg.min_samples_split,
        random_state=cfg.seed
    )
    rf.fit(train_features, train_labels)
    
    train_acc = accuracy_score(train_labels, rf.predict(train_features)) * 100.0
    val_acc = accuracy_score(valid_labels, rf.predict(valid_features)) * 100.0
    
    print(f"Random Forest - Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")
    return rf

def k_fold_cross_validation(model: nn.Module, train_loader: DataLoader, device: torch.device, cfg: TrainConfig) -> Tuple[np.ndarray, np.ndarray]:
    kfold = KFold(n_splits=cfg.k_folds, shuffle=True, random_state=cfg.seed)
    all_train_features = []
    all_train_labels = []
    all_valid_features = []
    all_valid_labels = []

    dataset = train_loader.dataset
    for train_idx, valid_idx in kfold.split(range(len(dataset))):
        train_sampler = SubsetRandomSampler(train_idx)
        valid_sampler = SubsetRandomSampler(valid_idx)
        train_subloader = DataLoader(dataset, batch_size=cfg.batch_size, sampler=train_sampler, num_workers=cfg.num_workers)
        valid_subloader = DataLoader(dataset, batch_size=cfg.batch_size, sampler=valid_sampler, num_workers=cfg.num_workers)

        model = fine_tune_model(model, train_subloader, valid_subloader, device, cfg)
        train_features, train_labels = extract_features(model, train_subloader, device)
        valid_features, valid_labels = extract_features(model, valid_subloader, device)
        all_train_features.append(train_features)
        all_train_labels.append(train_labels)
        all_valid_features.append(valid_features)
        all_valid_labels.append(valid_labels)

    return (np.concatenate(all_train_features), np.concatenate(all_train_labels)), (np.concatenate(all_valid_features), np.concatenate(all_valid_labels))

def train(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, valid_loader = create_dataloaders(cfg.data_dir, cfg.batch_size, cfg.num_workers, cfg.image_size)
    num_classes = len(train_loader.dataset.classes)

    model = build_feature_extractor(cfg.model_name, num_classes)
    print("Starting fine-tuning with cross-validation...")
    (train_features, train_labels), (valid_features, valid_labels) = k_fold_cross_validation(model, train_loader, device, cfg)

    print("Training Random Forest on cross-validated features...")
    rf = train_and_evaluate_rf(train_features, train_labels, valid_features, valid_labels, cfg)

    # Lưu model và classifier
    os.makedirs(cfg.output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(cfg.output_dir, "best_convnext.pth"))
    with open(os.path.join(cfg.output_dir, "random_forest.pkl"), "wb") as f:
        import pickle
        pickle.dump(rf, f)

    # Lưu mappings
    class_to_idx = train_loader.dataset.class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    names_path = os.path.join(cfg.data_dir, "cat_to_name.json")
    label_names = load_label_names(names_path)
    with open(os.path.join(cfg.output_dir, "idx_to_class.json"), "w", encoding="utf-8") as f:
        json.dump(idx_to_class, f, ensure_ascii=False, indent=2)
    if label_names:
        with open(os.path.join(cfg.output_dir, "cat_to_name.json"), "w", encoding="utf-8") as f:
            json.dump(label_names, f, ensure_ascii=False, indent=2)

    # Lưu các đặc trưng được trích xuất
    np.save(os.path.join(cfg.output_dir, "train_features.npy"), train_features)
    np.save(os.path.join(cfg.output_dir, "train_labels.npy"), train_labels)
    np.save(os.path.join(cfg.output_dir, "valid_features.npy"), valid_features)
    np.save(os.path.join(cfg.output_dir, "valid_labels.npy"), valid_labels)

def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train ConvNeXt with Random Forest on Oxford Flowers 102")
    parser.add_argument("--data_dir", type=str, default=str(Path(__file__).parent / "flower_data"))
    parser.add_argument("--output_dir", type=str, default=str(Path(__file__).parent / "outputs"))
    parser.add_argument("--model_name", type=str, default="convnext", choices=["convnext"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--base_lr", type=float, default=3e-4)
    parser.add_argument("--fine_tune_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--mixup_alpha", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_amp", action="store_true", help="Disable mixed precision")
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--k_folds", type=int, default=5)
    parser.add_argument("--max_depth", type=int, default=15)
    parser.add_argument("--min_samples_split", type=int, default=5)

    args = parser.parse_args()
    return TrainConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        base_lr=args.base_lr,
        fine_tune_lr=args.fine_tune_lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        mixup_alpha=args.mixup_alpha,
        num_workers=args.num_workers,
        seed=args.seed,
        amp=not args.no_amp,
        grad_clip_norm=args.grad_clip_norm,
        image_size=args.image_size,
        k_folds=args.k_folds,
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
    )

def main() -> None:
    cfg = parse_args()
    train(cfg)

if __name__ == "__main__":
    main()
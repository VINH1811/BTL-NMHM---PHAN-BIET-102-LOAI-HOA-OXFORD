from typing import Tuple
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import accuracy_score
import pickle

# Định nghĩa cấu hình
class TrainConfig:
    def __init__(self, data_dir, output_dir):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.model_name = "convnext"
        self.batch_size = 16
        self.image_size = 224
        self.num_workers = 4

def build_transforms(image_size: int) -> transforms.Compose:
    eval_tfms = transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return eval_tfms

def create_test_dataloader(data_dir: str, batch_size: int, num_workers: int, image_size: int) -> DataLoader:
    test_tfms = build_transforms(image_size)
    test_dataset = datasets.ImageFolder(os.path.join(data_dir, "valid"), transform=test_tfms)  # Sử dụng valid thay vì test
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return test_loader, test_dataset.classes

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

def load_model_and_evaluate(cfg: TrainConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Tải mô hình ConvNeXt đã huấn luyện
    model = models.convnext_base(weights=None)
    num_classes = len(os.listdir(os.path.join(cfg.data_dir, "train")))
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    model.load_state_dict(torch.load(os.path.join(cfg.output_dir, "best_convnext.pth"), weights_only=True))
    model.to(device)

    # Tạo DataLoader cho tập test (sử dụng valid)
    test_loader, class_names = create_test_dataloader(cfg.data_dir, cfg.batch_size, cfg.num_workers, cfg.image_size)

    # Trích xuất đặc trưng từ tập test
    test_features, test_labels = extract_features(model, test_loader, device)

    # Tải mô hình Random Forest đã huấn luyện
    with open(os.path.join(cfg.output_dir, "random_forest.pkl"), "rb") as f:
        rf = pickle.load(f)

    # Đánh giá độ chính xác trên tập test
    test_predictions = rf.predict(test_features)
    test_acc = accuracy_score(test_labels, test_predictions) * 100.0

    print(f"Test Acc: {test_acc:.2f}%")

def main():
    data_dir = "D:\\NHAP MON HOC MAY\\BTL\\archive3\\flower_data"
    output_dir = "D:\\NHAP MON HOC MAY\\BTL\\archive3\\outputs"
    cfg = TrainConfig(data_dir, output_dir)
    load_model_and_evaluate(cfg)

if __name__ == "__main__":
    main()
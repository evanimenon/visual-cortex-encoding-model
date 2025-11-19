import os
from typing import Optional

import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from torch.optim import Adam
from tqdm.auto import tqdm

from models.cnn_encoder import EncodingModel
from src.dataset import FMRIEncodingDataset, SyntheticEncodingDataset


def train_encoding_model(
    use_synthetic: bool = True,
    images_dir: Optional[str] = None,
    image_list_file: Optional[str] = None,
    voxels_path: Optional[str] = None,
    num_voxels: int = 100,
    batch_size: int = 8,
    num_epochs: int = 2,
    lr: float = 1e-4,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):

    # 1. Dataset
    if use_synthetic:
        print("Using synthetic random dataset (for debugging).")
        dataset = SyntheticEncodingDataset(num_samples=64, num_voxels=num_voxels)
    else:
        assert images_dir and image_list_file and voxels_path, \
            "Must provide images_dir, image_list_file, voxels_path when not using synthetic data."
        dataset = FMRIEncodingDataset(
            images_dir=images_dir,
            image_list_file=image_list_file,
            voxels_path=voxels_path,
        )

        # If not synthetic, infer num_voxels
        num_voxels = dataset.voxels.shape[1]

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 2. Model
    model = EncodingModel(num_voxels=num_voxels, pretrained=True)
    model.to(device)

    # 3. Loss + Optimizer
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=lr)

    # 4. Training loop
    model.train()
    for epoch in range(num_epochs):
        running_loss = 0.0

        for imgs, vox in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            imgs = imgs.to(device)
            vox = vox.to(device)

            optimizer.zero_grad()
            preds = model(imgs)         # (B, num_voxels)
            loss = criterion(preds, vox)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)

        epoch_loss = running_loss / len(dataset)
        print(f"Epoch {epoch+1} - Loss: {epoch_loss:.4f}")

    print("Training finished.")
    return model


if __name__ == "__main__":
    # For first run, just test with synthetic data.
    train_encoding_model(
        use_synthetic=True,
        num_voxels=100,
        num_epochs=1,
        batch_size=4,
    )

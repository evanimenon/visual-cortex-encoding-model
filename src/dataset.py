import os
import numpy as np
from typing import Optional

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class FMRIEncodingDataset(Dataset):
    """
    Dataset for image -> voxel response mapping.

    Assumes:
    - A directory of images
    - A numpy .npy file with shape (num_samples, num_voxels)
    - A text file listing image filenames in order matching voxels.npy
    """

    def __init__(
        self,
        images_dir: str,
        image_list_file: str,
        voxels_path: str,
        image_size: int = 224,
    ):
        super().__init__()

        self.images_dir = images_dir

        # Load list of image filenames
        with open(image_list_file, "r") as f:
            self.image_files = [line.strip() for line in f if line.strip()]

        # Load voxel responses
        self.voxels = np.load(voxels_path)  # shape: (N, num_voxels)
        assert len(self.image_files) == self.voxels.shape[0], \
            "Number of images must match number of voxel samples"

        # Basic image transforms
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet mean
                std=[0.229, 0.224, 0.225],   # ImageNet std
            ),
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx: int):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.images_dir, img_name)

        # Load image
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)

        # Load voxel response
        vox = torch.from_numpy(self.voxels[idx]).float()

        return img, vox


class SyntheticEncodingDataset(Dataset):
    """
    Synthetic dataset for debugging:

    - Random images
    - Random voxel responses

    Use this to test that your model & training loop run at all.
    """

    def __init__(self, num_samples: int = 128, num_voxels: int = 100):
        super().__init__()
        self.num_samples = num_samples
        self.num_voxels = num_voxels

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx: int):
        img = torch.randn(3, 224, 224)  # fake image
        vox = torch.randn(self.num_voxels)  # fake voxels
        return img, vox

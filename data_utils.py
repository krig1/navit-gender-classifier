"""Native-resolution patchify utilities and dataset for NaViT-style ViT."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split

PATCH_SIZE = 8
PATCH_DIM = PATCH_SIZE * PATCH_SIZE * 3  # 192
MAX_PATCHES = 256
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _num_patches(h: int, w: int) -> int:
    return _ceil_div(h, PATCH_SIZE) * _ceil_div(w, PATCH_SIZE)


def _resize_to_fit(image: Image.Image, max_patches: int) -> Image.Image:
    """Downscale until padded 8x8 grid fits max_patches."""
    w, h = image.size
    if _num_patches(h, w) <= max_patches:
        return image

    # Exact scale so ceil(h'/8)*ceil(w'/8) <= max_patches; iterate for ceil safety.
    scale = math.sqrt(max_patches / _num_patches(h, w))
    while True:
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        if _num_patches(new_h, new_w) <= max_patches:
            return image.resize((new_w, new_h), Image.BILINEAR)
        scale *= 0.95
        if new_w == 1 and new_h == 1:
            return image.resize((1, 1), Image.BILINEAR)


def patchify_image(
    image: Image.Image,
    max_patches: int = MAX_PATCHES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Convert an RGB image to a fixed-length patch sequence.

    Returns:
        patches: FloatTensor [max_patches, 192]
        mask:    BoolTensor  [max_patches]  True = real patch, False = padding
    """
    image = image.convert("RGB")
    image = _resize_to_fit(image, max_patches)

    arr = np.asarray(image, dtype=np.float32) / 255.0  # [H, W, 3]
    h, w, _ = arr.shape

    pad_h = (PATCH_SIZE - h % PATCH_SIZE) % PATCH_SIZE
    pad_w = (PATCH_SIZE - w % PATCH_SIZE) % PATCH_SIZE
    if pad_h or pad_w:
        arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")

    h, w, _ = arr.shape
    gh, gw = h // PATCH_SIZE, w // PATCH_SIZE

    # [gh, gw, 8, 8, 3] -> [N, 192]
    patches = arr.reshape(gh, PATCH_SIZE, gw, PATCH_SIZE, 3)
    patches = patches.transpose(0, 2, 1, 3, 4).reshape(-1, PATCH_DIM)

    n = patches.shape[0]
    assert n <= max_patches, f"got {n} patches, max is {max_patches}"

    out = np.zeros((max_patches, PATCH_DIM), dtype=np.float32)
    mask = np.zeros(max_patches, dtype=bool)
    out[:n] = patches
    mask[:n] = True

    return torch.from_numpy(out), torch.from_numpy(mask)


def patchify_path(path: str | Path, max_patches: int = MAX_PATCHES):
    image = Image.open(path)
    return patchify_image(image, max_patches=max_patches)


class GenderPatchDataset(Dataset):
    """Loads images from class folders: female -> 0, male -> 1."""

    LABEL_MAP = {"female": 0.0, "male": 1.0}

    def __init__(self, root: str | Path, max_patches: int = MAX_PATCHES):
        self.root = Path(root)
        self.max_patches = max_patches
        self.samples: list[tuple[Path, float]] = []

        for class_name, label in self.LABEL_MAP.items():
            class_dir = self.root / class_name
            if not class_dir.is_dir():
                continue
            for path in class_dir.iterdir():
                if path.name.startswith("."):
                    continue
                # Accept ".jpg", ".png", and double extensions like ".jpg.jpg"
                lower = path.name.lower()
                if any(lower.endswith(ext) or f"{ext}." in lower for ext in IMAGE_EXTENSIONS):
                    self.samples.append((path, label))

        if not self.samples:
            raise FileNotFoundError(f"No images found under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        patches, mask = patchify_path(path, max_patches=self.max_patches)
        return patches, mask, torch.tensor([label], dtype=torch.float32)


def make_dataloaders(
    train_root: str | Path = "./data/Training",
    test_root: str | Path = "./data/Validation",
    batch_size: int = 32,
    val_fraction: float = 0.1,
    max_patches: int = MAX_PATCHES,
    num_workers: int = 0,
    seed: int = 42,
):
    """
    Build train / held-out-val / test loaders.

    Training folder is split 90/10 into train and validation.
    Validation folder is used as the final test set.
    """
    full_train = GenderPatchDataset(train_root, max_patches=max_patches)
    n_val = max(1, int(len(full_train) * val_fraction))
    n_train = len(full_train) - n_val
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full_train, [n_train, n_val], generator=generator)

    test_ds = GenderPatchDataset(test_root, max_patches=max_patches)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, test_loader

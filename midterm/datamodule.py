import math
import os
import random
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR100
from torchvision.transforms.v2.functional import pil_to_tensor
import pytorch_lightning as pl
from datasets import load_dataset

from augmentations import (
    ContrastiveTransformations,
    build_simclr_transform,
    build_image_transforms,
    TINY_MEAN,
    TINY_STD,
    CIFAR_MEAN,
    CIFAR_STD,
)


def load_tiny_imagenet(data_dir):
    """Tiny-ImageNet as two (images, labels) pairs: the official train and valid splits.

    images is one uint8 tensor [N, 3, 64, 64] that sits in RAM. Decoding 110k image
    files takes minutes, so we do it once and save the tensors to data_dir.
    """
    cache_path = os.path.join(data_dir, "tiny_imagenet.pt")
    if not os.path.exists(cache_path):
        ds = load_dataset("zh-plus/tiny-imagenet")  # downloads once (about 160 MB)
        data = {}
        for split in ("train", "valid"):
            # a few images are grayscale, convert("RGB") gives them 3 channels
            images = [pil_to_tensor(example["image"].convert("RGB")) for example in ds[split]]
            data[split] = (torch.stack(images), torch.tensor(ds[split]["label"]))
        os.makedirs(data_dir, exist_ok=True)
        torch.save(data, cache_path)
    data = torch.load(cache_path)
    return data["train"], data["valid"]


def load_cifar100(data_dir):
    """CIFAR-100, our transfer dataset, resized from 32x32 to 64x64. Same format as load_tiny_imagenet."""
    cache_path = os.path.join(data_dir, "cifar100_64.pt")
    if not os.path.exists(cache_path):
        data = {}
        for split, is_train in (("train", True), ("test", False)):
            ds = CIFAR100(data_dir, train=is_train, download=True)
            images = torch.from_numpy(ds.data).permute(0, 3, 1, 2)  # [N, 32, 32, 3] -> [N, 3, 32, 32]
            # resize 5000 images at a time, so the float copy stays small
            resized = [
                F.interpolate(chunk.float(), size=64, mode="bilinear").round().to(torch.uint8)
                for chunk in images.split(5000)
            ]
            data[split] = (torch.cat(resized), torch.tensor(ds.targets))
        torch.save(data, cache_path)
    data = torch.load(cache_path)
    return data["train"], data["test"]


def split_train_val(labels):
    # 50 random images of each class go to validation, the rest to train
    rng = random.Random(42)  # fixed seed -> same split every run

    rows_per_class = {}
    for row, label in enumerate(labels):
        rows_per_class.setdefault(label, []).append(row)

    train_idx, val_idx = [], []
    for rows in rows_per_class.values():
        rng.shuffle(rows)
        val_idx += rows[:50]
        train_idx += rows[50:]
    return train_idx, val_idx


def label_subset(train_idx, labels, fraction):
    """Keep only a fraction of the labeled training images, the same share of every class.

    train_idx comes from split_train_val, so its order is fixed by the seed. We take the
    first images of each class. That gives every model the same subset, and the 1% subset
    is inside the 10% subset.
    """
    rows_per_class = {}
    for row in train_idx:
        rows_per_class.setdefault(labels[row], []).append(row)

    subset = []
    for rows in rows_per_class.values():
        subset += rows[:math.ceil(len(rows) * fraction)]  # 450 per class -> 45 (10%) or 5 (1%)
    return subset


class TensorImageDataset(Dataset):
    # some rows of an image tensor, each item is (image, label)
    def __init__(self, images, labels, rows, transform=None):
        self.images = images
        self.labels = labels
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        image = self.images[row]  # uint8 [3, 64, 64]
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[row]


class ImageDataModule(pl.LightningDataModule):
    """Tiny-ImageNet ("tiny") or CIFAR-100 ("cifar100"), both as 64x64 RGB.

    train: the official train split without the validation images. No labels are used in pre-training.
    val:   50 images per class held out of the official train split. All tuning uses it.
    test:  the official labeled split (Tiny-ImageNet "valid", CIFAR-100 "test"). Only for final numbers.

    label_fraction < 1 keeps only that share of the training images (class-balanced).
    It simulates having few labels. Val and test always stay complete.

    Speed: the datasets return raw uint8 images, and the transform runs on the GPU for
    a whole batch at once (on_after_batch_transfer). One image at a time on the CPU
    was about 25 times slower, and it was most of the epoch.
    """

    def __init__(self, data_dir, dataset_name, batch_size, num_workers, two_views=False, label_fraction=1.0):
        super().__init__()
        self.data_dir = data_dir
        self.dataset_name = dataset_name
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.two_views = two_views  # SimCLR: each item is (xi, xj) instead of one image
        self.label_fraction = label_fraction
        self.train_ds = None

    def _load(self):
        if self.dataset_name == "tiny":
            return load_tiny_imagenet(self.data_dir), (TINY_MEAN, TINY_STD)
        return load_cifar100(self.data_dir), (CIFAR_MEAN, CIFAR_STD)

    def prepare_data(self):
        self._load()  # the first call downloads the data and writes the cache file

    def setup(self, stage):
        if self.train_ds is not None:
            return  # Lightning calls setup again for validate and test. The data is already loaded.

        ((images, labels), (test_images, test_labels)), (mean, std) = self._load()
        train_idx, val_idx = split_train_val(labels.tolist())

        # These two run on the GPU, on a whole batch. See on_after_batch_transfer.
        self.train_transform, self.eval_transform = build_image_transforms(mean, std)

        # SimCLR is the exception: xi and xj are two draws of the SimCLR augmentation,
        # which is different for every image, so it runs per image inside the dataset.
        # Val and test use that same policy, so their loss is the contrastive loss too.
        per_image = ContrastiveTransformations(build_simclr_transform()) if self.two_views else None

        # The complete training set. k-NN uses it as the neighbors.
        self.train_eval_ds = TensorImageDataset(images, labels, train_idx)

        if self.label_fraction < 1:
            train_idx = label_subset(train_idx, labels.tolist(), self.label_fraction)

        # train and val read the same image tensor, with different rows
        self.train_ds = TensorImageDataset(images, labels, train_idx, per_image)
        self.val_ds = TensorImageDataset(images, labels, val_idx, per_image)
        self.test_ds = TensorImageDataset(test_images, test_labels, range(len(test_labels)), per_image)

    def on_after_batch_transfer(self, batch, dataloader_idx):
        # Lightning calls this after it moved the batch to the GPU.
        if self.two_views:
            return batch  # the dataset already transformed xi and xj
        x, y = batch  # x: uint8 [B, 3, 64, 64]
        # Training adds the random flip. It is drawn once for the whole batch, not per image.
        transform = self.train_transform if self.trainer.training else self.eval_transform
        return transform(x), y

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
            # The contrastive loss treats the rest of the batch as negatives.
            # A short last batch would be a different number of negatives.
            drop_last=self.two_views,
        )

    def train_eval_dataloader(self):
        return DataLoader(self.train_eval_ds, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False)

    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False)

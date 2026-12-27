"""Train DINO and the earlier course models, then compare linear probe and fine-tuning.

The notebook lec10/notebooks/10_dino_comparison.ipynb calls this script, or you can run:

    python compare_dino.py
"""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

import config
from augmentations import ContrastiveTransformations, build_simclr_transform
from model import (
    AutoEncoder,
    BYOL,
    DINO,
    MoCo,
    SimCLR,
    SimSiam,
    SupervisedEncoder,
    SwAV,
    TinyViT,
    cnn_encoder,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset"  # Fashion-MNIST is downloaded here on Colab and locally
RESULTS_DIR = ROOT / "results"
WEIGHTS_DIR = ROOT / "weights"
FIGURES_DIR = ROOT / "figures"

SEED = 42
DATASET = "FashionMNIST"
PRETRAIN_EPOCHS = 3
N_LABELS = 1000
PROBE_STEPS = 300
FINETUNE_EPOCHS = 20
BATCH_SIZE = 64
SIMCLR_BATCH = 256
NUM_WORKERS = 2 if torch.cuda.is_available() else 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ACCELERATOR = "gpu" if DEVICE == "cuda" else "cpu"

EVAL_TRANSFORM = v2.Compose(
    [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.1307,), (0.3081,)),  # same stats as the earlier lecture notebooks
    ]
)


def set_seed(seed=SEED):
    pl.seed_everything(seed, verbose=False)


def two_view_loader(batch_size):
    ds = datasets.FashionMNIST(
        str(DATA_DIR),
        train=True,
        download=True,
        transform=ContrastiveTransformations(build_simclr_transform()),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=NUM_WORKERS)


def plain_loader(train=True, shuffle=False, batch_size=512, indices=None, transform=None):
    ds = datasets.FashionMNIST(
        str(DATA_DIR),
        train=train,
        download=True,
        transform=EVAL_TRANSFORM if transform is None else transform,
    )
    if indices is not None:
        ds = Subset(ds, indices)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=NUM_WORKERS)


class EpochPrinter(pl.Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        self.start = time.time()

    def on_train_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        loss = metrics.get("train_loss_epoch", metrics.get("train_loss"))
        extra = ""
        entropy = metrics.get("train_teacher_entropy_epoch", metrics.get("train_teacher_entropy"))
        if entropy is not None:
            extra = f"  teacher_entropy {float(entropy):.3f}"
        loss_s = "n/a" if loss is None else f"{float(loss):.3f}"
        print(f"  epoch {trainer.current_epoch}: train_loss {loss_s}{extra} ({time.time() - self.start:.0f}s)", flush=True)


class _DummyExperiment:
    def add_image(self, *args, **kwargs):
        return None


class _DummyLogger:
    def __init__(self):
        self.experiment = _DummyExperiment()


class _DummyTrainer:
    """Enough of a Trainer for Lightning modules that read epoch counters."""

    def __init__(self, max_epochs):
        self.max_epochs = max_epochs
        self.current_epoch = 0
        self.global_step = 0
        self.sanity_checking = False
        self.logger = _DummyLogger()


def _to_device(batch):
    if torch.is_tensor(batch):
        return batch.to(DEVICE)
    if isinstance(batch, (list, tuple)):
        return type(batch)(_to_device(x) for x in batch)
    return batch


def fit(model, loader, name, epochs=PRETRAIN_EPOCHS):
    """Plain PyTorch loop on DEVICE. Lightning's MPS accelerator is unavailable here."""
    set_seed()
    print(f"{name}:", flush=True)
    model.log = lambda *args, **kwargs: None
    model.log_dict = lambda *args, **kwargs: None
    dummy = _DummyTrainer(epochs)
    model._trainer = dummy
    model._logger = dummy.logger
    model.to(DEVICE)
    optimizer = model.configure_optimizers()
    for epoch in range(epochs):
        dummy.current_epoch = epoch
        model.train()
        if hasattr(model, "on_train_epoch_start"):
            model.on_train_epoch_start()
        start = time.time()
        total, n = 0.0, 0
        for batch_idx, batch in enumerate(loader):
            batch = _to_device(batch)
            optimizer.zero_grad()
            out = model.training_step(batch, batch_idx)
            loss = out["loss"] if isinstance(out, dict) else out
            loss.backward()
            optimizer.step()
            dummy.global_step += 1
            total += float(loss.detach().cpu())
            n += 1
            if batch_idx > 0 and batch_idx % 200 == 0:
                print(f"    step {batch_idx}: loss {total / n:.3f}", flush=True)
        if hasattr(model, "on_train_epoch_end"):
            model.on_train_epoch_end()
        print(f"  epoch {epoch}: train_loss {total / max(n, 1):.3f} ({time.time() - start:.0f}s)", flush=True)
    return model.cpu()


@torch.no_grad()
def extract_features(encoder, loader):
    encoder = encoder.to(DEVICE).eval()
    feats, labels = [], []
    for x, y in loader:
        feats.append(encoder(x.to(DEVICE)).float().cpu())
        labels.append(y)
    encoder.cpu()
    return torch.cat(feats), torch.cat(labels)


def linear_probe(train_x, train_y, test_x, test_y, steps=PROBE_STEPS):
    """Logistic regression on frozen features. Same protocol as the MoCo notebook."""
    mean, std = train_x.mean(0), train_x.std(0) + 1e-6
    train_x, test_x = (train_x - mean) / std, (test_x - mean) / std
    torch.manual_seed(0)
    head = nn.Linear(train_x.shape[1], int(train_y.max()) + 1)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.01)
    for _ in range(steps):
        optimizer.zero_grad()
        F.cross_entropy(head(train_x), train_y).backward()
        optimizer.step()
    return (head(test_x).argmax(1) == test_y).float().mean().item()


def knn_accuracy(train_x, train_y, test_x, test_y, k=10):
    train_x, test_x = F.normalize(train_x, dim=1), F.normalize(test_x, dim=1)
    correct = 0
    for i in range(0, len(test_x), 500):
        nearest = (test_x[i : i + 500] @ train_x.T).topk(k, dim=1).indices
        pred = train_y[nearest].mode(dim=1).values
        correct += (pred == test_y[i : i + 500]).sum().item()
    return correct / len(test_x)


def feature_dim(encoder):
    encoder = encoder.eval()
    with torch.no_grad():
        z = encoder(torch.zeros(2, 1, 28, 28))
    return z.shape[1]


def finetune_accuracy(encoder, labeled_indices, freeze, epochs, lr, name):
    """Train a linear head, with the encoder frozen (linear probe) or free (fine-tune)."""
    set_seed()
    encoder = copy.deepcopy(encoder).to(DEVICE)
    head = nn.Linear(feature_dim(encoder), 10).to(DEVICE)
    if freeze:
        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad = False
        optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    else:
        # Head learns faster than the encoder, as in the lecture fine-tune setup.
        optimizer = torch.optim.Adam(
            [
                {"params": encoder.parameters(), "lr": lr},
                {"params": head.parameters(), "lr": config.LEARNING_RATE},
            ]
        )
    train_loader = plain_loader(train=True, shuffle=True, batch_size=BATCH_SIZE, indices=labeled_indices)
    test_loader = plain_loader(train=False, shuffle=False, batch_size=512)
    for epoch in range(epochs):
        if freeze:
            encoder.eval()
        else:
            encoder.train()
        head.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = head(encoder(x))
            F.cross_entropy(logits, y).backward()
            optimizer.step()
    encoder.eval()
    head.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            pred = head(encoder(x.to(DEVICE))).argmax(1).cpu()
            correct += (pred == y).sum().item()
            total += y.numel()
    acc = correct / total
    print(f"  {name}: {acc:.3f}")
    encoder.cpu()
    return acc


def evaluate_encoder(encoder, name, labeled_indices, results):
    train_x, train_y = extract_features(encoder, plain_loader(train=True, indices=labeled_indices))
    test_x, test_y = extract_features(encoder, plain_loader(train=False))
    probe = linear_probe(train_x, train_y, test_x, test_y)
    knn = knn_accuracy(train_x, train_y, test_x, test_y)
    print(f"{name:<22} linear probe {probe:.3f}   kNN {knn:.3f}")
    print(f"  fine-tuning {name} ...")
    finetune = finetune_accuracy(
        encoder,
        labeled_indices,
        freeze=False,
        epochs=FINETUNE_EPOCHS,
        lr=config.FINETUNE_LEARNING_RATE,
        name=f"{name} fine-tune",
    )
    results[name] = {
        "linear_probe": probe,
        "knn": knn,
        "finetune": finetune,
        "feature_dim": int(train_x.shape[1]),
    }
    torch.save(encoder.state_dict(), WEIGHTS_DIR / f"{name.replace(' ', '_').replace('/', '_')}.pt")
    return results[name]


def weight_path(name):
    return WEIGHTS_DIR / f"{name.replace(' ', '_').replace('/', '_')}.pt"


def load_encoder(name, vit=False):
    encoder = TinyViT(dim=config.LATENT_DIM) if vit else cnn_encoder(config.LATENT_DIM)
    encoder.load_state_dict(torch.load(weight_path(name), map_location="cpu"))
    return encoder.eval()


def make_simclr(encoder=None):
    return SimCLR(
        learning_rate=config.LEARNING_RATE,
        latent_dim=config.LATENT_DIM,
        projector_dim=config.PROJECTOR_DIM,
        temperature=config.TEMPERATURE,
        margin=config.TRIPLET_MARGIN,
        loss_name=config.CONTRASTIVE_LOSS,
        encoder=encoder,
    )


def make_dino(encoder=None, latent_dim=None):
    latent_dim = config.LATENT_DIM if latent_dim is None else latent_dim
    return DINO(
        learning_rate=config.DINO_LEARNING_RATE,
        latent_dim=latent_dim,
        hidden_dim=config.DINO_HIDDEN_DIM,
        bottleneck_dim=config.DINO_BOTTLENECK_DIM,
        n_prototypes=config.DINO_PROTOTYPES,
        student_temp=config.DINO_STUDENT_TEMP,
        teacher_temp=config.DINO_TEACHER_TEMP,
        teacher_temp_final=config.DINO_TEACHER_TEMP_FINAL,
        warmup_epochs=config.DINO_WARMUP_EPOCHS,
        momentum=config.DINO_M,
        center_momentum=config.DINO_CENTER_M,
        encoder=encoder,
    )


def denormalize(x):
    return (x[0] * 0.3081 + 0.1307).clamp(0, 1)


def sample_test_images(n=8, stride=17):
    ds = datasets.FashionMNIST(str(DATA_DIR), train=False, download=True, transform=EVAL_TRANSFORM)
    images, labels = [], []
    for i in range(n):
        x, y = ds[i * stride]
        images.append(x)
        labels.append(y)
    return torch.stack(images), torch.tensor(labels), ds.classes


def upsample_map(grid_map, size=28):
    if grid_map.ndim == 2:
        grid_map = grid_map[None, None]
    elif grid_map.ndim == 3:
        grid_map = grid_map[:, None]
    up = F.interpolate(grid_map.float(), size=(size, size), mode="bilinear", align_corners=False)
    return up[:, 0]


@torch.no_grad()
def vit_cls_attention(vit, images, mean_heads=True):
    """Last-layer [CLS] attention to the 7x7 patches, resized to 28x28."""
    vit = vit.to(DEVICE).eval()
    _ = vit(images.to(DEVICE))
    attn = vit.last_attn[:, :, 0, 1:]  # [B, heads, 49]
    if mean_heads:
        attn = attn.mean(1)
        maps = upsample_map(attn.reshape(-1, vit.grid, vit.grid).cpu())
    else:
        heads = attn.shape[1]
        maps = upsample_map(attn.reshape(-1, vit.grid, vit.grid).cpu()).reshape(images.size(0), heads, 28, 28)
    vit.cpu()
    return maps


@torch.no_grad()
def cnn_activation_map(encoder, images):
    """Mean of the last convolutional feature map, resized to 28x28.

    The CNN has no [CLS] token. This is the matching 'where the encoder looks' map
    for SimCLR and DINO on the course convolutional encoder.
    """
    encoder = encoder.to(DEVICE).eval()
    h = images.to(DEVICE)
    for i, layer in enumerate(encoder):
        h = layer(h)
        if i == 3:  # after the second ReLU: [B, 64, 7, 7]
            maps = upsample_map(h.mean(1).cpu())
            encoder.cpu()
            return maps
    raise RuntimeError("CNN encoder did not produce a 7x7 feature map")


def overlay_map(ax, image, heatmap, title=None):
    ax.imshow(image, cmap="gray")
    ax.imshow(heatmap, cmap="inferno", alpha=0.55)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=8)


def save_attention_figure(vit, path):
    images, labels, class_names = sample_test_images()
    maps = vit_cls_attention(vit, images)
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
    for i in range(8):
        raw = denormalize(images[i])
        axes[0, i].imshow(raw, cmap="gray")
        axes[0, i].set_title(class_names[int(labels[i])], fontsize=8)
        axes[0, i].axis("off")
        overlay_map(axes[1, i], raw, maps[i])
    fig.suptitle("DINO ViT: [CLS] attention over the patches")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_attention_comparison(vits, path, title="[CLS] attention: SimCLR ViT vs DINO ViT"):
    """vits is a list of (name, encoder) pairs. Same test images in every row."""
    images, labels, class_names = sample_test_images()
    n_rows = 1 + len(vits)
    fig, axes = plt.subplots(n_rows, 8, figsize=(12, 1.55 * n_rows))
    for i in range(8):
        raw = denormalize(images[i])
        axes[0, i].imshow(raw, cmap="gray")
        axes[0, i].set_title(class_names[int(labels[i])], fontsize=8)
        axes[0, i].axis("off")
    for row, (name, vit) in enumerate(vits, start=1):
        maps = vit_cls_attention(vit, images)
        for i in range(8):
            overlay_map(axes[row, i], denormalize(images[i]), maps[i])
        axes[row, 0].set_ylabel(name, fontsize=8)
        axes[row, 0].axis("on")
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_cnn_map_comparison(encoders, path, title="CNN last-layer maps: SimCLR vs DINO"):
    images, labels, class_names = sample_test_images()
    n_rows = 1 + len(encoders)
    fig, axes = plt.subplots(n_rows, 8, figsize=(12, 1.55 * n_rows))
    for i in range(8):
        raw = denormalize(images[i])
        axes[0, i].imshow(raw, cmap="gray")
        axes[0, i].set_title(class_names[int(labels[i])], fontsize=8)
        axes[0, i].axis("off")
    for row, (name, encoder) in enumerate(encoders, start=1):
        maps = cnn_activation_map(encoder, images)
        for i in range(8):
            overlay_map(axes[row, i], denormalize(images[i]), maps[i])
        axes[row, 0].set_ylabel(name, fontsize=8)
        axes[row, 0].axis("on")
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_head_attention(vit, path, title, image_index=0):
    images, labels, class_names = sample_test_images()
    x = images[image_index : image_index + 1]
    heads = vit_cls_attention(vit, x, mean_heads=False)[0]
    n_heads = heads.shape[0]
    fig, axes = plt.subplots(1, n_heads + 1, figsize=(2.1 * (n_heads + 1), 2.4))
    raw = denormalize(x[0])
    axes[0].imshow(raw, cmap="gray")
    axes[0].set_title(class_names[int(labels[image_index])], fontsize=8)
    axes[0].axis("off")
    for h in range(n_heads):
        overlay_map(axes[h + 1], raw, heads[h], title=f"head {h}")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_bar_figure(results, path):
    names = list(results)
    probe = [results[n]["linear_probe"] for n in names]
    finetune = [results[n]["finetune"] for n in names]
    x = np.arange(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(x - width / 2, probe, width, label="linear probe")
    ax.bar(x + width / 2, finetune, width, label="fine-tuning")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("Fashion-MNIST test accuracy")
    ax.set_ylim(0.4, 1.0)
    ax.legend()
    ax.set_title(f"Linear probe vs fine-tuning, {N_LABELS} labeled images")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    WEIGHTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    print(f"device {DEVICE}, data {DATA_DIR}, pretrain epochs {PRETRAIN_EPOCHS}, labels {N_LABELS}")

    labeled = torch.randperm(60_000, generator=torch.Generator().manual_seed(0))[:N_LABELS]
    results = {}

    # Untrained CNN, same architecture as the course encoder.
    set_seed()
    random_encoder = cnn_encoder(config.LATENT_DIM)
    evaluate_encoder(random_encoder, "random CNN", labeled, results)

    ae = fit(
        AutoEncoder(learning_rate=config.LEARNING_RATE, latent_dim=config.LATENT_DIM),
        plain_loader(train=True, shuffle=True, batch_size=BATCH_SIZE),
        "autoencoder",
    )
    evaluate_encoder(ae.encoder, "autoencoder", labeled, results)

    supervised = fit(
        SupervisedEncoder(learning_rate=config.LEARNING_RATE, num_classes=10, latent_dim=config.LATENT_DIM),
        plain_loader(train=True, shuffle=True, batch_size=BATCH_SIZE),
        "supervised",
    )
    evaluate_encoder(supervised.encoder, "supervised", labeled, results)

    simclr = fit(make_simclr(), two_view_loader(SIMCLR_BATCH), "SimCLR")
    evaluate_encoder(simclr.encoder, "SimCLR", labeled, results)

    simclr_vit = fit(
        make_simclr(encoder=TinyViT(dim=config.LATENT_DIM)),
        two_view_loader(SIMCLR_BATCH),
        "SimCLR ViT",
    )
    evaluate_encoder(simclr_vit.encoder, "SimCLR ViT", labeled, results)

    moco = fit(
        MoCo(
            learning_rate=config.LEARNING_RATE,
            latent_dim=config.LATENT_DIM,
            projector_dim=config.PROJECTOR_DIM,
            K=config.MOCO_K,
            m=config.MOCO_M,
            T=config.TEMPERATURE,
        ),
        two_view_loader(BATCH_SIZE),
        "MoCo",
    )
    evaluate_encoder(moco.encoder, "MoCo", labeled, results)

    byol = fit(
        BYOL(
            learning_rate=config.LEARNING_RATE,
            latent_dim=config.LATENT_DIM,
            projector_dim=config.PROJECTOR_DIM,
            m_base=config.BYOL_M,
        ),
        two_view_loader(BATCH_SIZE),
        "BYOL",
    )
    evaluate_encoder(byol.encoder, "BYOL", labeled, results)

    simsiam = fit(
        SimSiam(
            learning_rate=config.LEARNING_RATE,
            latent_dim=config.LATENT_DIM,
            projector_dim=config.PROJECTOR_DIM,
            predictor_dim=config.SIMSIAM_PREDICTOR_DIM,
        ),
        two_view_loader(BATCH_SIZE),
        "SimSiam",
    )
    evaluate_encoder(simsiam.encoder, "SimSiam", labeled, results)

    swav = fit(
        SwAV(
            learning_rate=config.LEARNING_RATE,
            latent_dim=config.LATENT_DIM,
            projector_dim=config.PROJECTOR_DIM,
            n_prototypes=config.SWAV_PROTOTYPES,
        ),
        two_view_loader(BATCH_SIZE),
        "SwAV",
    )
    evaluate_encoder(swav.encoder, "SwAV", labeled, results)

    dino = fit(make_dino(), two_view_loader(BATCH_SIZE), "DINO CNN")
    evaluate_encoder(dino.encoder, "DINO CNN", labeled, results)
    evaluate_encoder(dino.teacher_encoder, "DINO CNN teacher", labeled, results)

    dino_vit = fit(
        make_dino(encoder=TinyViT(dim=config.LATENT_DIM), latent_dim=config.LATENT_DIM),
        two_view_loader(BATCH_SIZE),
        "DINO ViT",
    )
    evaluate_encoder(dino_vit.encoder, "DINO ViT", labeled, results)
    save_attention_figure(dino_vit.encoder, FIGURES_DIR / "dino_vit_attention.png")
    save_attention_comparison(
        [("SimCLR ViT", simclr_vit.encoder), ("DINO ViT", dino_vit.encoder)],
        FIGURES_DIR / "attention_simclr_vs_dino.png",
    )
    save_head_attention(simclr_vit.encoder, FIGURES_DIR / "simclr_vit_heads.png", "SimCLR ViT: [CLS] attention per head")
    save_head_attention(dino_vit.encoder, FIGURES_DIR / "dino_vit_heads.png", "DINO ViT: [CLS] attention per head")
    save_cnn_map_comparison(
        [("SimCLR", simclr.encoder), ("DINO CNN", dino.encoder)],
        FIGURES_DIR / "cnn_maps_simclr_vs_dino.png",
    )

    # From-scratch classifier on the same 1000 labels: no pretraining.
    scratch = cnn_encoder(config.LATENT_DIM)
    print("scratch CNN on 1000 labels:")
    scratch_acc = finetune_accuracy(
        scratch, labeled, freeze=False, epochs=FINETUNE_EPOCHS, lr=config.LEARNING_RATE, name="scratch CNN"
    )
    results["scratch CNN"] = {
        "linear_probe": None,
        "knn": None,
        "finetune": scratch_acc,
        "feature_dim": config.LATENT_DIM,
    }

    save_bar_figure({k: v for k, v in results.items() if v["linear_probe"] is not None}, FIGURES_DIR / "probe_vs_finetune.png")

    out = {
        "dataset": DATASET,
        "pretrain_epochs": PRETRAIN_EPOCHS,
        "n_labels": N_LABELS,
        "finetune_epochs": FINETUNE_EPOCHS,
        "device": DEVICE,
        "results": results,
    }
    with open(RESULTS_DIR / "comparison.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\nencoder                 linear probe     kNN   fine-tune")
    for name, row in results.items():
        probe = "   n/a" if row["linear_probe"] is None else f"{row['linear_probe']:.3f}"
        knn = "   n/a" if row["knn"] is None else f"{row['knn']:.3f}"
        print(f"{name:<22} {probe:>12} {knn:>7} {row['finetune']:10.3f}")
    print("wrote", RESULTS_DIR / "comparison.json")


if __name__ == "__main__":
    main()

"""Make the Part A figures and one summary file from the saved results. Nothing is trained here.

Reads results/*.json and encoders/a3_dae.pt, writes figures/*.png and
results/part_a_results_summary.json.

Run it from the midterm folder, after run_tuning.py and run_final.py:  python make_figures.py
"""
import glob
import json
import os
import torch
import matplotlib.pyplot as plt

import config
from utils import load_config
from model import build_encoder
from datamodule import ImageDataModule
from knn import encode, knn_predict

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FRACTIONS = [0.01, 0.1, 1.0]
# the four models of A3: config name -> label in the figures
MODELS = {
    "a3_random_init": "Random init (frozen)",
    "a3_plain_ae": "Plain AE",
    "a3_dae": "DAE (ours)",
    "a3_supervised": "Supervised",
}


def load_results(name):
    with open(f"results/{name}.json") as f:
        return json.load(f)


def plot_recon_vs_knn():
    """A2: one point per tuning trial. Does a lower reconstruction error give a better k-NN accuracy?"""
    trials = [json.load(open(path)) for path in sorted(glob.glob("results/a2_*.json"))]
    markers = {32: "v", 64: "D", 128: "o", 256: "s", 512: "^"}  # marker = latent dim, color = noise std

    plt.figure(figsize=(7, 5))
    for trial in trials:
        points = plt.scatter(
            trial["pretrain tiny 1.0"]["val_loss"],
            100 * trial["knn tiny 1.0"]["knn_val_accuracy"],
            c=[trial["config"]["NOISE_STD"]], cmap="viridis", vmin=0, vmax=0.7,
            marker=markers[trial["config"]["LATENT_DIM"]], s=60, edgecolors="black",
        )
    plt.colorbar(points, label="noise std")
    for latent_dim, marker in markers.items():
        plt.scatter([], [], marker=marker, c="white", edgecolors="black", label=f"latent dim {latent_dim}")
    plt.legend()
    plt.xlabel("validation reconstruction error (MSE, clean images)")
    plt.ylabel("validation k-NN accuracy (%)")
    plt.title("A2: reconstruction error vs. k-NN accuracy, all tuning trials")
    plt.grid(alpha=0.3)
    plt.savefig("figures/val_recon_vs_knn.png", dpi=200, bbox_inches="tight")
    plt.close()
    return trials


def plot_label_efficiency():
    """A4: test accuracy against the share of labels. Fine-tuned DAE and plain AE vs. supervised from scratch."""
    lines = {
        "DAE (ours), fine-tuned": ("a3_dae", "finetune"),
        "Plain AE, fine-tuned": ("a3_plain_ae", "finetune"),
        "Supervised from scratch": ("a3_supervised", "pretrain_supervise_encoder"),
    }
    plt.figure(figsize=(6, 4.5))
    for label, (name, mode) in lines.items():
        results = load_results(name)
        accuracy = [100 * results[f"{mode} tiny {fraction}"]["test_accuracy"] for fraction in FRACTIONS]
        plt.plot([100 * fraction for fraction in FRACTIONS], accuracy, marker="o", label=label)
    plt.xscale("log")
    plt.xticks([1, 10, 100], ["1%", "10%", "100%"])
    plt.xlabel("share of labeled training images")
    plt.ylabel("test top-1 accuracy (%)")
    plt.title("A4: label efficiency on Tiny-ImageNet")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("figures/label_efficiency.png", dpi=200, bbox_inches="tight")
    plt.close()


def plot_corruption():
    """A4 bonus: k-NN test accuracy when the test images are corrupted more and more."""
    panels = (
        ("noise", config.ROBUSTNESS_NOISE_STDS, "gaussian noise std (seen by the DAE in training)"),
        ("mask", config.ROBUSTNESS_MASK_SIZES, "side of the hidden square, pixels (seen by no model)"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (corruption, levels, xlabel) in zip(axes, panels):
        for name, label in MODELS.items():
            results = load_results(name)["robustness tiny 1.0"]
            ax.plot(levels, [100 * results[f"{corruption}_{level}"] for level in levels], marker="o", label=label)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("test k-NN accuracy (%)")
        ax.set_xticks(levels)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("A4 bonus: k-NN accuracy on corrupted test images")
    fig.savefig("figures/bonus_corruption.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def show(image):
    # the datasets hold raw uint8 images. Move the channels last for matplotlib: [3, 64, 64] -> [64, 64, 3]
    return image.permute(1, 2, 0)


def analyze_dae():
    """A5: look inside the DAE representation with k-NN on the test split.

    Makes the nearest-neighbor grid, and returns the classes with the lowest
    accuracy and the pairs of classes that are confused most often.
    """
    load_config("configs/a3_dae.py")  # for LATENT_DIM and ENCODER_PATH
    encoder = build_encoder(config.LATENT_DIM)
    encoder.load_state_dict(torch.load(config.ENCODER_PATH, map_location="cpu", weights_only=True))
    encoder = encoder.to(DEVICE)

    dm = ImageDataModule(config.DATA_DIR, "tiny", config.BATCH_SIZE, config.NUM_WORKERS)
    dm.setup("fit")
    train_h, train_y = encode(encoder, dm.train_eval_dataloader(), dm.eval_transform, DEVICE)
    test_h, test_y = encode(encoder, dm.test_dataloader(), dm.eval_transform, DEVICE)

    # Nearest-neighbor grid: 6 test images (one per row) and their 6 most similar training images.
    queries = range(0, 6000, 1000)  # spread over the test split
    fig, axes = plt.subplots(len(queries), 7, figsize=(10.5, 9))
    for row, query in enumerate(queries):
        top_idx = (test_h[query] @ train_h.T).topk(6).indices.tolist()
        axes[row, 0].imshow(show(dm.test_ds[query][0]))
        axes[row, 0].set_title(f"query, class {test_y[query].item()}", fontsize=8)
        for col, neighbor in enumerate(top_idx):
            same = train_y[neighbor] == test_y[query]
            axes[row, col + 1].imshow(show(dm.train_eval_ds[neighbor][0]))
            axes[row, col + 1].set_title(
                f"class {train_y[neighbor].item()}", fontsize=8, color="green" if same else "red"
            )
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("A5: nearest neighbors in the DAE representation (green = same class as the query)")
    fig.savefig("figures/nn_retrieval_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Per-class accuracy and confusions, from the k-NN predictions.
    predictions = knn_predict(train_h, train_y, test_h, config.KNN_K, 200)
    confusion = torch.zeros(200, 200, dtype=torch.long)  # confusion[true, predicted]
    for true, predicted in zip(test_y.tolist(), predictions.tolist()):
        confusion[true, predicted] += 1
    class_accuracy = confusion.diag() / confusion.sum(dim=1)

    order = class_accuracy.argsort()
    worst = [{"class": c, "accuracy": class_accuracy[c].item()} for c in order[:10].tolist()]
    best = [{"class": c, "accuracy": class_accuracy[c].item()} for c in order[-10:].tolist()[::-1]]

    confusion.fill_diagonal_(0)  # keep only the mistakes
    pairs = []
    for flat in confusion.flatten().argsort(descending=True)[:10].tolist():
        true, predicted = divmod(flat, 200)
        pairs.append({"true": true, "predicted": predicted, "count": confusion[true, predicted].item()})
    return {"worst_classes": worst, "best_classes": best, "most_confused_pairs": pairs}


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    summary = {}

    trials = plot_recon_vs_knn()
    summary["a2_tuning_trials"] = [
        {
            **trial["config"],
            "val_reconstruction_mse": trial["pretrain tiny 1.0"]["val_loss"],
            "knn_val_accuracy": trial["knn tiny 1.0"]["knn_val_accuracy"],
        }
        for trial in trials
    ]
    summary["a2_tuning_trials"].sort(key=lambda trial: -trial["knn_val_accuracy"])  # best first

    plot_label_efficiency()
    plot_corruption()
    summary["a3_final_models"] = {label: load_results(name) for name, label in MODELS.items()}
    summary["a5_dae_knn_analysis"] = analyze_dae()

    with open("results/part_a_results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("wrote figures/ and results/part_a_results_summary.json")

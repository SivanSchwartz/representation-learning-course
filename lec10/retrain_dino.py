"""Retrain only the DINO encoders and update the saved comparison."""

import json

import torch

import config
from compare_dino import (
    FIGURES_DIR,
    N_LABELS,
    RESULTS_DIR,
    evaluate_encoder,
    fit,
    make_dino,
    save_attention_figure,
    save_bar_figure,
    two_view_loader,
    BATCH_SIZE,
)
from model import TinyViT


def main():
    labeled = torch.randperm(60_000, generator=torch.Generator().manual_seed(0))[:N_LABELS]
    with open(RESULTS_DIR / "comparison.json") as f:
        payload = json.load(f)
    results = payload["results"]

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
    save_bar_figure(
        {k: v for k, v in results.items() if v["linear_probe"] is not None},
        FIGURES_DIR / "probe_vs_finetune.png",
    )

    payload["results"] = results
    payload["dino_learning_rate"] = config.DINO_LEARNING_RATE
    with open(RESULTS_DIR / "comparison.json", "w") as f:
        json.dump(payload, f, indent=2)

    print("\nencoder                 linear probe     kNN   fine-tune")
    for name, row in results.items():
        probe = "   n/a" if row["linear_probe"] is None else f"{row['linear_probe']:.3f}"
        knn = "   n/a" if row["knn"] is None else f"{row['knn']:.3f}"
        print(f"{name:<22} {probe:>12} {knn:>7} {row['finetune']:10.3f}")


if __name__ == "__main__":
    main()

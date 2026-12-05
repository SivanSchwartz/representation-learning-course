import argparse
import json
import os
import runpy

import config
from model import NN, AutoEncoder, EncoderClassifier, SupervisedEncoder, SimCLR

# pretrain: AutoEncoder (denoising).
# pretrain_supervise_encoder: SupervisedEncoder.
# pretrain_simclr: SimCLR. The loss is config.CONTRASTIVE_LOSS, a function in losses.py.
# random_init, knn, robustness: no model is trained. See train.py.
# linear_probe and finetune: EncoderClassifier, which loads a saved encoder.
# end_to_end: ResNet-18 NN.
MODES = (
    "pretrain",
    "pretrain_supervise_encoder",
    "pretrain_simclr",
    "random_init",
    "knn",
    "robustness",
    "linear_probe",
    "finetune",
    "end_to_end",
)


def load_config(path):
    """Read a run's config file and put its values into config.

    The file is plain Python, like config.py, but it holds only the values that
    this run changes. The file name becomes the run name.
    """
    values = runpy.run_path(path)
    for name, value in values.items():
        if name.isupper():
            setattr(config, name, value)

    config.RUN_NAME = os.path.splitext(os.path.basename(path))[0]  # configs/a3_dae.py -> a3_dae
    if "ENCODER_PATH" not in values:
        config.ENCODER_PATH = f"encoders/{config.RUN_NAME}.pt"


def parse_args():
    parser = argparse.ArgumentParser(description="Train one of the midterm models.")
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=MODES,
        default=config.MODES,
        help=(
            "Which run to train. "
            "pretrain: denoising autoencoder. "
            "pretrain_supervise_encoder: small encoder plus a head, from scratch. "
            "pretrain_simclr: contrastive pretraining. "
            "random_init: save an untrained encoder. "
            "knn: k-NN accuracy of the saved encoder, no training. "
            "robustness: k-NN accuracy on corrupted test images, no training. "
            "linear_probe: frozen encoder plus a new head. "
            "finetune: encoder plus a new head, all weights. "
            "end_to_end: ResNet from scratch. "
            "Pass several names to run them in order. Default: config.MODES."
        ),
    )
    parser.add_argument(
        "--config",
        default=None,
        help="A file from configs/. Its values replace the defaults in config.py, and its name is the run name.",
    )
    parser.add_argument(
        "--dataset",
        choices=("tiny", "cifar100"),
        default="tiny",
        help="tiny: Tiny-ImageNet. cifar100: the transfer dataset, for knn, linear_probe and finetune.",
    )
    parser.add_argument(
        "--label-fraction",
        type=float,
        default=1.0,
        help="Share of the labeled training images a classifier may use: 1, 0.1 or 0.01.",
    )
    args = parser.parse_args()

    if args.config is not None:
        load_config(args.config)
    config.DATASET = args.dataset
    config.NUM_CLASSES = 200 if args.dataset == "tiny" else 100
    config.LABEL_FRACTION = args.label_fraction
    return args


def save_results(name, metrics):
    """Add the numbers of one experiment to results/<RUN_NAME>.json.

    The file collects everything a run produced, so the figures can be made later
    without training again. The hyperparameters are saved next to the numbers.
    """
    os.makedirs("results", exist_ok=True)
    path = f"results/{config.RUN_NAME}.json"

    results = {}
    if os.path.exists(path):
        with open(path) as f:
            results = json.load(f)

    results["config"] = {
        "NOISE_STD": config.NOISE_STD,
        "LATENT_DIM": config.LATENT_DIM,
        "LEARNING_RATE": config.LEARNING_RATE,
        "BATCH_SIZE": config.BATCH_SIZE,
        "NUM_EPOCHS": config.NUM_EPOCHS,
    }
    results[name] = metrics
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


def build_model(mode):
    if mode == "pretrain":
        return AutoEncoder(
            learning_rate=config.LEARNING_RATE,
            latent_dim=config.LATENT_DIM,
            noise_std=config.NOISE_STD,
        )

    if mode == "pretrain_simclr":
        return SimCLR(
            learning_rate=config.LEARNING_RATE,
            latent_dim=config.LATENT_DIM,
            projector_dim=config.PROJECTOR_DIM,
            temperature=config.TEMPERATURE,
            margin=config.TRIPLET_MARGIN,
            loss_name=config.CONTRASTIVE_LOSS,
        )

    if mode == "pretrain_supervise_encoder":
        return SupervisedEncoder(
            learning_rate=config.LEARNING_RATE,
            num_classes=config.NUM_CLASSES,
            latent_dim=config.LATENT_DIM,
        )

    if mode in ("linear_probe", "finetune"):
        return EncoderClassifier(
            learning_rate=config.FINETUNE_LEARNING_RATE if mode == "finetune" else config.LEARNING_RATE,
            num_classes=config.NUM_CLASSES,
            latent_dim=config.LATENT_DIM,
            encoder_path=config.ENCODER_PATH,
            freeze_encoder=(mode == "linear_probe"),
        )

    return NN(learning_rate=config.LEARNING_RATE, num_classes=config.NUM_CLASSES)

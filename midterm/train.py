import os
import torch
import pytorch_lightning as pl
from datamodule import ImageDataModule
import config
from callbacks import MyPrintingCallback, EarlyStopping, ColabProgressBar, EpochMetricsCallback
from pytorch_lightning.loggers import TensorBoardLogger
from utils import parse_args, build_model, save_results
from model import build_encoder
from knn import encode, knn_accuracy
from augmentations import add_gaussian_noise, mask_square
torch.set_float32_matmul_precision("medium")  # to make lightning happy

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_encoder():
    encoder = build_encoder(config.LATENT_DIM)
    encoder.load_state_dict(torch.load(config.ENCODER_PATH, map_location="cpu", weights_only=True))
    return encoder.to(DEVICE)


def run_knn(dm):
    """k-NN accuracy of the saved encoder. Nothing is trained here.

    The training images are the neighbors. We report val (for tuning) and test.
    """
    encoder = load_encoder()
    train_h, train_y = encode(encoder, dm.train_eval_dataloader(), dm.eval_transform, DEVICE)

    metrics = {}
    for split, loader in (("val", dm.val_dataloader()), ("test", dm.test_dataloader())):
        h, y = encode(encoder, loader, dm.eval_transform, DEVICE)
        metrics[f"knn_{split}_accuracy"] = knn_accuracy(train_h, train_y, h, y, config.KNN_K, config.NUM_CLASSES)
    return metrics


def run_robustness(dm):
    """k-NN accuracy when the test images are corrupted. Nothing is trained here.

    The neighbors are the clean training images. Only the test images are damaged,
    a little more at every level. A robust encoder keeps h close to the clean h.
    """
    encoder = load_encoder()
    train_h, train_y = encode(encoder, dm.train_eval_dataloader(), dm.eval_transform, DEVICE)

    tests = (
        ("noise", add_gaussian_noise, config.ROBUSTNESS_NOISE_STDS),
        ("mask", mask_square, config.ROBUSTNESS_MASK_SIZES),
    )
    metrics = {}
    for name, corruption, levels in tests:
        for level in levels:
            torch.manual_seed(42)  # every encoder gets exactly the same corrupted images
            h, y = encode(
                encoder, dm.test_dataloader(), dm.eval_transform, DEVICE, corrupt=lambda x: corruption(x, level)
            )
            metrics[f"{name}_{level}"] = knn_accuracy(train_h, train_y, h, y, config.KNN_K, config.NUM_CLASSES)
    return metrics


def run(mode):
    """Train and evaluate one experiment. mode: see config.py. Returns its numbers as a dict."""
    pl.seed_everything(42)  # same initialization and data order -> fair comparison

    if mode == "random_init":
        # A baseline: the encoder exactly as it starts, before any training.
        os.makedirs(os.path.dirname(config.ENCODER_PATH), exist_ok=True)
        torch.save(build_encoder(config.LATENT_DIM).state_dict(), config.ENCODER_PATH)
        return {}

    # SimCLR compares each image with the rest of its batch, so it has its own batch size
    # and asks the dataset for two augmented views. Every other mode is unchanged.
    if mode == "pretrain_simclr":
        batch_size, two_views = config.SIMCLR_BATCH_SIZE, True
    else:
        batch_size, two_views = config.BATCH_SIZE, False

    # Self-supervised pretraining and the k-NN neighbors use every training image.
    # Only the modes that train with labels see a smaller labeled set.
    trains_with_labels = mode in ("pretrain_supervise_encoder", "linear_probe", "finetune", "end_to_end")
    label_fraction = config.LABEL_FRACTION if trains_with_labels else 1.0

    dm = ImageDataModule(
        data_dir=config.DATA_DIR,
        dataset_name=config.DATASET,
        batch_size=batch_size,
        num_workers=config.NUM_WORKERS,
        two_views=two_views,
        label_fraction=label_fraction,
    )

    if mode in ("knn", "robustness"):
        dm.prepare_data()
        dm.setup("fit")
        return run_knn(dm) if mode == "knn" else run_robustness(dm)

    model = build_model(mode)

    callbacks = [MyPrintingCallback(), ColabProgressBar(refresh_rate=20), EpochMetricsCallback()]
    if mode in config.SELF_SUPERVISED_MODES:
        num_epochs = config.NUM_EPOCHS  # a fixed length, so tuning trials can be compared
    else:
        num_epochs = config.CLASSIFIER_NUM_EPOCHS
        callbacks.append(EarlyStopping(monitor="val_loss", patience=config.EARLY_STOPPING_PATIENCE))

    logger = TensorBoardLogger(
        "tb_logs",
        name=config.RUN_NAME,
        version=f"{mode}_{config.DATASET}_{label_fraction}",
        default_hp_metric=False,
    )
    trainer = pl.Trainer(
        logger=logger,
        accelerator=config.ACCELERATOR,
        devices=config.DEVICES,
        min_epochs=1,
        max_epochs=num_epochs,
        precision=config.PRECISION,
        log_every_n_steps=10,  # default is 50: short runs would get no step points
        enable_checkpointing=False,  # we save the encoder ourselves, below
        callbacks=callbacks,
    )
    print(model)
    details = (
        f"Run {config.RUN_NAME}, mode {mode}, on {config.DATASET} for up to {num_epochs} epochs, "
        f"batch size {batch_size}, label fraction {label_fraction}"
    )
    if mode == "pretrain":
        details += f", noise std {config.NOISE_STD}"
    if mode == "pretrain_simclr":
        details += f", loss {config.CONTRASTIVE_LOSS}"
    print(details)
    trainer.fit(model, dm)
    val_metrics = trainer.validate(model, dm)[0]
    test_metrics = trainer.test(model, dm)[0]

    # Keep the encoder. The decoder, the projector, or the classification head is not saved.
    # A supervised run with only part of the labels does not replace the full one.
    if mode in config.SAVE_ENCODER_MODES and label_fraction == 1.0:
        os.makedirs(os.path.dirname(config.ENCODER_PATH), exist_ok=True)
        torch.save(model.encoder.state_dict(), config.ENCODER_PATH)

    return {**val_metrics, **test_metrics, "epochs": trainer.current_epoch}


if __name__ == "__main__":
    args = parse_args()
    for mode in args.mode:
        metrics = run(mode)
        if mode == "random_init":
            continue  # nothing was measured

        # One entry per experiment, for example "finetune tiny 0.1"
        name = f"{mode} {config.DATASET} {config.LABEL_FRACTION}"
        save_results(name, metrics)
        print(f"\nResults of {config.RUN_NAME}, {name}:")
        for metric, value in metrics.items():
            print(f"  {metric:<24} {value:.4f}")
